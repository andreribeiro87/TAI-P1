//! Compression pipeline: input bytes → modeling → arithmetic coding.
//!
//! # Pipeline
//!
//! 1. **Model selection** – the caller supplies a [`ModelKind`] that determines
//!    which probability model is used.
//! 2. **Header** – a compact [`Header`] (model kind, original size, and — only
//!    for `Order0` — the frequency table) is prepended to the output.
//! 3. **Encode** – [`arithmetic_coding::Encoder`] maps each byte to a
//!    range-coded bit stream using the model's probability distribution.
//!
//! Credit for the arithmetic-coding implementation:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::io;

use arithmetic_coding::Encoder;
use bitstream_io::{BigEndian, BitWrite, BitWriter};
use rayon::prelude::*;

use crate::header::{HEADER_MIN_SIZE, HEADER_ORDER0_SIZE, Header, MAGIC_PARALLEL};

use crate::model::{DynModel, ModelKind};

/// Compresses `data` with the selected probability model and returns the
/// compressed bytes.
///
/// The result is a self-contained byte string that can be decompressed
/// losslessly with [`crate::decompress::decompress`] — no external
/// configuration is required, as all necessary model information is embedded
/// in the compressed-file header.
///
/// # Model selection
///
/// | `model_kind`       | Memory overhead | Typical use case           |
/// |--------------------|-----------------|----------------------------|
/// | `ModelKind::Order0`| ≈ 0 (static)    | Near-random / generic data |
/// | `ModelKind::Order1`| ≈ 130 KB        | General-purpose (default)  |
/// | `ModelKind::Order2`| ≈ 33 MB         | Text, source code          |
/// | `ModelKind::Order3`| ≤ 1 GB (lazy)   | Long-range structured data |
///
/// # Errors
///
/// Returns an [`io::Error`] if header serialization fails (only possible on
/// out-of-memory conditions, as all I/O is in-memory).
pub fn compress(data: &[u8], model_kind: ModelKind) -> io::Result<Vec<u8>> {
    let (opt_transformed, extra_data) = DynModel::preprocess(model_kind, data);
    let encode_data: &[u8] = opt_transformed.as_deref().unwrap_or(data);

    let (model, opt_freq) = DynModel::for_compress(model_kind, encode_data);

    let mut header = match opt_freq {
        Some(freq) => Header::new_with_freq(model_kind, data.len() as u64, freq),
        None => Header::new_adaptive(model_kind, data.len() as u64),
    };
    header.extra_data = extra_data;

    let header_reserve = if model_kind.has_freq_table() {
        HEADER_ORDER0_SIZE
    } else {
        HEADER_MIN_SIZE
    } + model_kind.extra_data_size();

    let mut bitwriter = BitWriter::endian(Vec::new(), BigEndian);
    {
        let mut encoder = Encoder::new(model, &mut bitwriter);
        encoder
            .encode_all(encode_data.iter().copied())
            .expect("in-memory arithmetic encode should never fail");
    }
    bitwriter
        .byte_align()
        .expect("in-memory byte-align should never fail");
    let payload = bitwriter.into_writer();

    let mut output = Vec::with_capacity(header_reserve + payload.len());
    header.write_to(&mut output)?;
    output.extend_from_slice(&payload);
    Ok(output)
}

/// Compresses `data` using parallel block-based compression.
///
/// The input is split into blocks of `block_size` bytes (the last block may
/// be smaller).  Each block is compressed independently using its own model
/// instance via rayon's thread pool.
///
/// The output uses the `TAI2` parallel format:
///
/// | Field             | Size   | Description                         |
/// |-------------------|--------|-------------------------------------|
/// | magic             | 4      | ASCII `TAI2`                        |
/// | num_blocks        | 4      | Number of blocks (LE u32)           |
/// | block_compressed  | varies | Per-block: `[len: u32][TAI1 data]`  |
///
/// # Errors
///
/// Propagates any [`io::Error`] from individual block compression.
pub fn compress_parallel(
    data: &[u8],
    model_kind: ModelKind,
    block_size: usize,
) -> io::Result<Vec<u8>> {
    let blocks: Vec<&[u8]> = data.chunks(block_size).collect();
    let num_blocks = blocks.len() as u32;

    let compressed_blocks: Result<Vec<Vec<u8>>, io::Error> =
        blocks.par_iter().map(|block| compress(block, model_kind)).collect();
    let compressed_blocks = compressed_blocks?;

    let total_payload: usize = compressed_blocks
        .iter()
        .map(|b| 4 + b.len())
        .sum::<usize>();
    let mut output = Vec::with_capacity(4 + 4 + total_payload);

    output.extend_from_slice(MAGIC_PARALLEL);
    output.extend_from_slice(&num_blocks.to_le_bytes());

    for block in &compressed_blocks {
        output.extend_from_slice(&(block.len() as u32).to_le_bytes());
        output.extend_from_slice(block);
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompress::decompress;

    fn round_trip(data: &[u8], kind: ModelKind) {
        let compressed = compress(data, kind).unwrap();
        let recovered = decompress(&compressed).unwrap();
        assert_eq!(recovered, data, "round-trip failed for model {:?}", kind);
    }

    #[test]
    fn order0_produces_valid_magic() {
        let compressed = compress(b"hello world", ModelKind::Order0).unwrap();
        assert_eq!(&compressed[..4], b"TAI1");
        assert_eq!(compressed[4], ModelKind::Order0 as u8);
    }

    #[test]
    fn order1_produces_valid_magic() {
        let compressed = compress(b"hello world", ModelKind::Order1).unwrap();
        assert_eq!(&compressed[..4], b"TAI1");
        assert_eq!(compressed[4], ModelKind::Order1 as u8);
    }

    #[test]
    fn order0_round_trip() {
        round_trip(
            b"the quick brown fox jumps over the lazy dog",
            ModelKind::Order0,
        );
    }

    #[test]
    fn order1_round_trip() {
        round_trip(
            b"the quick brown fox jumps over the lazy dog",
            ModelKind::Order1,
        );
    }

    #[test]
    fn order2_round_trip() {
        round_trip(
            b"the quick brown fox jumps over the lazy dog",
            ModelKind::Order2,
        );
    }

    #[test]
    fn order3_round_trip() {
        round_trip(
            b"the quick brown fox jumps over the lazy dog",
            ModelKind::Order3,
        );
    }

    #[test]
    fn all_byte_values_round_trip_order0() {
        let data: Vec<u8> = (0u8..=255).collect();
        round_trip(&data, ModelKind::Order0);
    }

    #[test]
    fn all_byte_values_round_trip_order1() {
        let data: Vec<u8> = (0u8..=255).collect();
        round_trip(&data, ModelKind::Order1);
    }

    #[test]
    fn all_byte_values_round_trip_order2() {
        let data: Vec<u8> = (0u8..=255).collect();
        round_trip(&data, ModelKind::Order2);
    }

    #[test]
    fn empty_input_round_trip_order1() {
        round_trip(&[], ModelKind::Order1);
    }

    #[test]
    fn empty_input_round_trip_order0() {
        round_trip(&[], ModelKind::Order0);
    }

    #[test]
    fn repetitive_data_round_trip_order1() {
        let data: Vec<u8> = b"aaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbbbbb".to_vec();
        round_trip(&data, ModelKind::Order1);
    }
}

//! Compression pipeline: input bytes → modeling → arithmetic coding.
//!
//! # Pipeline
//!
//! 1. **Model selection** – the caller supplies a [`ModelKind`] that determines
//!    which probability model is used.
//! 2. **Header** – a compact [`Header`] (model id, original size, transformation
//!    chain metadata, and optional model metadata such as frequency tables) is
//!    prepended to the output.
//! 3. **Encode** – [`arithmetic_coding::Encoder`] maps each byte to a
//!    range-coded bit stream using the model's probability distribution.
//!
//! Credit for the arithmetic-coding implementation:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::io;

use arithmetic_coding::Encoder;
use bitstream_io::{BigEndian, BitWrite, BitWriter};
use rayon::prelude::*;

use crate::header::{Header, MAGIC_PARALLEL};

use crate::model::{DynModel, ModelKind};
use crate::transformation::{Transformation, apply_forward_chain};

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
///
/// `transformations` runs left-to-right: the first transform sees the original
/// file bytes, each later transform sees the previous stage’s output (or the same
/// bytes again when a stage returns `None`).
#[inline]
pub fn compress(
    data: &[u8],
    model_kind: ModelKind,
    transformations: &[&dyn Transformation],
) -> io::Result<Vec<u8>> {
    let original_size = u32::try_from(data.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "input length does not fit in header original_size (u32)",
        )
    })?;

    let (encode_cow, transformation_records) = apply_forward_chain(data, transformations);
    let encode_data = encode_cow.as_ref();

    let (model, opt_freq) = DynModel::for_compress(model_kind, encode_data);

    let header = match opt_freq {
        Some(freq) => Header::new_with_freq(model_kind, original_size, freq, transformation_records),
        None => Header::new_adaptive(model_kind, original_size, transformation_records),
    };

    let mut bitwriter = BitWriter::endian(Vec::new(), BigEndian);
    {
        let encoder = Encoder::new(model, &mut bitwriter);
        encoder
            .encode_all(encode_data.iter().copied())
            .expect("in-memory arithmetic encode should never fail");
    }
    bitwriter
        .byte_align()
        .expect("in-memory byte-align should never fail");
    let payload = bitwriter.into_writer();

    let mut output = Vec::with_capacity(header.write_len() + payload.len());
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
#[inline]
pub fn compress_parallel(
    data: &[u8],
    model_kind: ModelKind,
    block_size: usize,
    transformations: &[&dyn Transformation],
) -> io::Result<Vec<u8>> {
    let blocks: Vec<&[u8]> = data.chunks(block_size).collect();
    let num_blocks = blocks.len() as u32;

    let compressed_blocks: Result<Vec<Vec<u8>>, io::Error> = blocks
        .par_iter()
        .map(|block| compress(block, model_kind, transformations))
        .collect();
    let compressed_blocks = compressed_blocks?;

    let total_payload: usize = compressed_blocks.iter().map(|b| 4 + b.len()).sum::<usize>();
    let mut output = Vec::with_capacity(4 + 4 + total_payload);

    output.extend_from_slice(MAGIC_PARALLEL);
    output.extend_from_slice(&num_blocks.to_le_bytes());

    for block in &compressed_blocks {
        output.extend_from_slice(&(block.len() as u32).to_le_bytes());
        output.extend_from_slice(block);
    }

    Ok(output)
}

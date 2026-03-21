//! Decompression pipeline: compressed bytes → arithmetic decoding → output bytes.
//!
//! # Pipeline
//!
//! 1. **Header** – [`Header::read_from`] parses the magic bytes, model kind,
//!    original length, transformation records, and optional model metadata.
//! 2. **Model** – [`DynModel::from_header`] reconstructs the exact same
//!    probability model that was used during compression.  For adaptive models
//!    this is deterministic from the model kind alone; no frequency table is
//!    needed in the header.
//! 3. **Decode** – [`arithmetic_coding::Decoder`] recovers symbols one by one
//!    from the arithmetic-coded bit stream until it encounters the EOF sentinel.
//!    Preprocessing inverses from the header are then applied **last to first**,
//!    matching the forward order used by [`crate::compress::compress`].
//!
//! Because both encoder and decoder call [`arithmetic_coding::Model::update`]
//! after every symbol in the same order, their model states stay identical
//! throughout, ensuring perfect reconstruction.
//!
//! Credit for the arithmetic-coding implementation:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::io::{self, Cursor, Read};

use arithmetic_coding::Decoder;
use bitstream_io::{BigEndian, BitReader};
use rayon::prelude::*;

use crate::{
    header::{Header, MAGIC_PARALLEL},
    model::DynModel,
    transformation::inverse_by_kind,
};

/// Decompresses any TAI format (sequential `TAI1` or parallel `TAI2`).
///
/// Auto-detects the format from the 4-byte magic header and delegates to the
/// appropriate implementation.
///
/// # Errors
///
/// Returns an [`io::Error`] if:
/// - the magic bytes are invalid or the model-kind byte is unrecognised,
/// - the bit stream is truncated or corrupt,
/// - the number of decoded bytes does not match the header's `original_size`.
#[inline]
pub fn decompress(data: &[u8]) -> io::Result<Vec<u8>> {
    if data.len() < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "input too short to contain a TAI header",
        ));
    }
    match &data[..4] {
        b"TAI2" => decompress_parallel(data),
        _ => decompress_sequential(data),
    }
}

/// Decompresses a sequential `TAI1` compressed file.
fn decompress_sequential(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut cursor = Cursor::new(data);
    let header = Header::read_from(&mut cursor)?;

    let freq_opt = if header.model_kind.has_freq_table() {
        Some(header.frequency_table()?)
    } else {
        None
    };
    let model = DynModel::from_header(header.model_kind, freq_opt.as_ref());

    let bitreader = BitReader::endian(cursor, BigEndian);
    let mut decoder =
        Decoder::new(model, bitreader).unwrap_or_else(|_| panic!("failed to create decoder"));

    let mut decoded: Vec<u8> = decoder
        .decode_all()
        .map(|result| result.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string())))
        .collect::<io::Result<Vec<u8>>>()?;

    for (kind, meta) in header.transformations.iter().rev() {
        decoded = inverse_by_kind(*kind, decoded, meta)?;
    }

    let output = decoded;

    if output.len() != header.original_size as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "decompressed {} bytes but header says {}",
                output.len(),
                header.original_size
            ),
        ));
    }

    Ok(output)
}

/// Decompresses a parallel `TAI2` block-compressed file.
///
/// Reads the block table, decompresses each block in parallel using rayon,
/// and concatenates the results in order.
#[inline]
fn decompress_parallel(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut cursor = Cursor::new(data);

    let mut magic = [0u8; 4];
    cursor.read_exact(&mut magic)?;
    if &magic != MAGIC_PARALLEL {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a TAI2 parallel file",
        ));
    }

    let mut num_blocks_buf = [0u8; 4];
    cursor.read_exact(&mut num_blocks_buf)?;
    let num_blocks = u32::from_le_bytes(num_blocks_buf) as usize;

    let pos = cursor.position() as usize;
    let remaining = &data[pos..];

    let mut block_slices = Vec::with_capacity(num_blocks);
    let mut offset = 0;
    for _ in 0..num_blocks {
        if offset + 4 > remaining.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated parallel block table",
            ));
        }
        let len = u32::from_le_bytes([
            remaining[offset],
            remaining[offset + 1],
            remaining[offset + 2],
            remaining[offset + 3],
        ]) as usize;
        offset += 4;
        if offset + len > remaining.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated parallel block data",
            ));
        }
        block_slices.push(&remaining[offset..offset + len]);
        offset += len;
    }

    let decompressed_blocks: Result<Vec<Vec<u8>>, io::Error> = block_slices
        .par_iter()
        .map(|block| decompress_sequential(block))
        .collect();
    let decompressed_blocks = decompressed_blocks?;

    let total_len: usize = decompressed_blocks.iter().map(|b| b.len()).sum();
    let mut output = Vec::with_capacity(total_len);
    for block in decompressed_blocks {
        output.extend_from_slice(&block);
    }

    Ok(output)
}

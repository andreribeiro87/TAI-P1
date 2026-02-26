//! Decompression pipeline: compressed bytes → arithmetic decoding → output bytes.
//!
//! # Pipeline
//!
//! 1. **Header** – [`Header::read_from`] parses the magic bytes, original file
//!    length, and the frequency table from the start of the input.
//! 2. **Model** – [`Order0Model::new`] reconstructs the exact same static
//!    probability distribution used during compression from the stored
//!    frequency table.
//! 3. **Decode** – [`arithmetic_coding::Decoder`] recovers symbols one by one
//!    from the arithmetic-coded bit stream until it encounters the EOF sentinel.
//!
//! The decompressor mirrors the compressor state exactly because both sides
//! use the same static [`Order0Model`] built from the header's frequency table.
//!
//! Credit for the arithmetic-coding implementation:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::io::{self, Cursor};

use arithmetic_coding::Decoder;
use bitstream_io::{BigEndian, BitReader};

use crate::header::Header;
use crate::model::order0::r#static::Order0Model;

/// Decompresses the output of [`crate::compress::compress`] and returns the
/// original bytes.
///
/// # Errors
///
/// Returns an [`io::Error`] if:
/// - the magic bytes are invalid,
/// - the bit stream is truncated or corrupt,
/// - the number of decoded bytes does not match the header's `original_size`.
pub fn decompress(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut cursor = Cursor::new(data);
    let header = Header::read_from(&mut cursor)?;

    let model = Order0Model::new(&header.frequencies);
    let bitreader = BitReader::endian(cursor, BigEndian);
    let mut decoder = Decoder::new(model, bitreader);

    let output: Vec<u8> = decoder
        .decode_all()
        .map(|result| result.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string())))
        .collect::<io::Result<Vec<u8>>>()?;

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

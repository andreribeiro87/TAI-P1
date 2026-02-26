//! Decompression pipeline: compressed bytes → arithmetic decoding → output bytes.
//!
//! # Pipeline
//!
//! 1. **Header** – [`Header::read_from`] parses the magic bytes, model kind,
//!    original file length, and (for `Order0`) the frequency table.
//! 2. **Model** – [`DynModel::from_header`] reconstructs the exact same
//!    probability model that was used during compression.  For adaptive models
//!    this is deterministic from the model kind alone; no frequency table is
//!    needed in the header.
//! 3. **Decode** – [`arithmetic_coding::Decoder`] recovers symbols one by one
//!    from the arithmetic-coded bit stream until it encounters the EOF sentinel.
//!
//! Because both encoder and decoder call [`arithmetic_coding::Model::update`]
//! after every symbol in the same order, their model states stay identical
//! throughout, ensuring perfect reconstruction.
//!
//! Credit for the arithmetic-coding implementation:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::io::{self, Cursor};

use arithmetic_coding::Decoder;
use bitstream_io::{BigEndian, BitReader};

use crate::header::Header;
use crate::model::order0::r#static::DynModel;

/// Decompresses the output of [`crate::compress::compress`] and returns the
/// original bytes.
///
/// The model is reconstructed automatically from the compressed-file header;
/// no external configuration is required.
///
/// # Errors
///
/// Returns an [`io::Error`] if:
/// - the magic bytes are invalid or the model-kind byte is unrecognised,
/// - the bit stream is truncated or corrupt,
/// - the number of decoded bytes does not match the header's `original_size`.
pub fn decompress(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut cursor = Cursor::new(data);
    let header = Header::read_from(&mut cursor)?;

    let model = DynModel::from_header(header.model_kind, header.frequencies.as_ref());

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

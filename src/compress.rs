//! Compression pipeline: input bytes → Order-0 modeling → arithmetic coding.
//!
//! # Pipeline
//!
//! 1. **Model** – [`Order0Model::build_frequencies`] counts byte frequencies
//!    over the entire input (two-pass, static model).
//! 2. **Header** – the scaled frequency table and original file length are
//!    serialized into a [`Header`] and prepended to the output.
//! 3. **Encode** – [`arithmetic_coding::Encoder`] maps each byte to a
//!    range-coded bit string using the fixed symbol probabilities.
//!
//! Credit for the arithmetic-coding implementation:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::io;

use arithmetic_coding::Encoder;
use bitstream_io::{BigEndian, BitWrite, BitWriter};

use crate::header::{HEADER_SIZE, Header};
use crate::model::Order0Model;

/// Compresses `data` and returns the compressed bytes.
///
/// The result can be decompressed losslessly with [`crate::decompress::decompress`].
///
/// # Errors
///
/// Returns an [`io::Error`] if header serialization fails (only possible on
/// out-of-memory conditions, as all I/O is in-memory).
pub fn compress(data: &[u8]) -> io::Result<Vec<u8>> {
    let frequencies = Order0Model::build_frequencies(data);
    // print the frequency table for debugging:
    // Map to the original representation of the byte
    // Debugging
    for (i, &f) in frequencies.iter().enumerate() {
        let byte = i as u8;
        if f > 1 {
            //parse byte as char if it's printable, otherwise show hex
            let byte_repr = if byte.is_ascii_graphic() || byte.is_ascii_whitespace() {
                format!("'{}'", byte as char)
            } else {
                format!("0x{:02x}", byte)
            };
            println!("{}: {} ({})", i, f, byte_repr);
        } else {
            println!("{}: {}", i, f);
        }
    }
    //Debugging end
    let header = Header::new(data.len() as u64, frequencies);

    let model = Order0Model::new(&frequencies);
    let mut bitwriter = BitWriter::endian(Vec::new(), BigEndian);
    {
        let mut encoder = Encoder::new(model, &mut bitwriter);
        encoder
            .encode_all(data.iter().copied())
            .expect("in-memory arithmetic encode should never fail");
    }
    bitwriter
        .byte_align()
        .expect("in-memory byte-align should never fail");
    let payload = bitwriter.into_writer();

    let mut output = Vec::with_capacity(HEADER_SIZE + payload.len());
    header.write_to(&mut output)?;
    output.extend_from_slice(&payload);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompress::decompress;

    #[test]
    fn compress_produces_valid_header() {
        let data = b"hello world";
        let compressed = compress(data).unwrap();
        assert!(compressed.len() >= HEADER_SIZE);
        assert_eq!(&compressed[..4], b"TAI1");
    }

    #[test]
    fn compress_decompress_round_trip() {
        let data = b"the quick brown fox jumps over the lazy dog";
        let compressed = compress(data).unwrap();
        let recovered = decompress(&compressed).unwrap();
        assert_eq!(recovered, data);
    }

    #[test]
    fn compress_decompress_all_byte_values() {
        let data: Vec<u8> = (0u8..=255).collect();
        let compressed = compress(&data).unwrap();
        let recovered = decompress(&compressed).unwrap();
        assert_eq!(recovered, data);
    }

    #[test]
    fn compress_empty_input() {
        let data: &[u8] = &[];
        let compressed = compress(data).unwrap();
        let recovered = decompress(&compressed).unwrap();
        assert_eq!(recovered, data);
    }
}

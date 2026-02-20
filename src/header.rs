//! Compressed-file header serialization and deserialization.
//!
//! The header is written at the beginning of every `.tai` compressed file and
//! contains the information required by the decompressor to reconstruct the
//! exact same [`Order0Model`] that was used during compression.
//!
//! ## Binary layout (1036 bytes total)
//!
//! | Offset | Size | Field          | Description                            |
//! |--------|------|----------------|----------------------------------------|
//! | 0      | 4    | magic          | ASCII `TAI1`                           |
//! | 4      | 8    | original_size  | Original file length in bytes (LE u64) |
//! | 12     | 1024 | frequencies    | 256 × u32 LE scaled symbol counts      |
//!
//! [`Order0Model`]: crate::model::Order0Model

use std::io::{self, Read, Write};

/// Magic bytes that identify a TAI compressed file.
pub const MAGIC: &[u8; 4] = b"TAI1";

/// Total serialized size of the header in bytes.
pub const HEADER_SIZE: usize = 4 + 8 + 256 * 4;

/// Metadata prepended to every compressed file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// Number of bytes in the original (uncompressed) file.
    pub original_size: u64,
    /// Scaled per-symbol frequency counts used to reconstruct the model.
    pub frequencies: [u32; 256],
}

impl Header {
    /// Creates a new header.
    pub fn new(original_size: u64, frequencies: [u32; 256]) -> Self {
        Self {
            original_size,
            frequencies,
        }
    }

    /// Serializes the header into `writer`.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if the underlying write fails.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        writer.write_all(MAGIC)?;
        writer.write_all(&self.original_size.to_le_bytes())?;
        for &f in &self.frequencies {
            writer.write_all(&f.to_le_bytes())?;
        }
        Ok(())
    }

    /// Deserializes a header from `reader`.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if the underlying read fails or the magic
    /// bytes do not match [`MAGIC`].
    pub fn read_from<R: Read>(reader: &mut R) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a TAI compressed file (bad magic bytes)",
            ));
        }

        let mut size_buf = [0u8; 8];
        reader.read_exact(&mut size_buf)?;
        let original_size = u64::from_le_bytes(size_buf);

        let mut frequencies = [0u32; 256];
        for f in frequencies.iter_mut() {
            let mut buf = [0u8; 4];
            reader.read_exact(&mut buf)?;
            *f = u32::from_le_bytes(buf);
        }

        Ok(Self {
            original_size,
            frequencies,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_serialization() {
        let mut freq = [1u32; 256];
        freq[65] = 100;
        freq[66] = 200;
        let original = Header::new(123_456_789, freq);

        let mut buf: Vec<u8> = Vec::new();
        original.write_to(&mut buf).unwrap();
        assert_eq!(buf.len(), HEADER_SIZE);

        let mut cursor = std::io::Cursor::new(&buf);
        let decoded = Header::read_from(&mut cursor).unwrap();
        assert_eq!(original, decoded);
    }

    #[test]
    fn bad_magic_returns_error() {
        let bad = b"XXXX\x00\x00\x00\x00\x00\x00\x00\x00";
        let mut cursor = std::io::Cursor::new(bad);
        assert!(Header::read_from(&mut cursor).is_err());
    }
}

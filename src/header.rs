//! Compressed-file header serialization and deserialization.
//!
//! The header is written at the beginning of every `.tai` compressed file and
//! contains enough information for the decompressor to reconstruct the exact
//! model and output-length expected by the encoder.
//!
//! ## Binary layout
//!
//! | Offset | Size      | Field          | Description                                              |
//! |--------|-----------|----------------|----------------------------------------------------------|
//! | 0      | 4         | magic          | ASCII `TAI1`                                             |
//! | 4      | 1         | model_kind     | Model selector byte (see [`ModelKind`])                  |
//! | 5      | 8         | original_size  | Original file length in bytes (LE u64)                   |
//! | 13     | 1024      | frequencies    | 256 × u32 LE — **only present for `Order0`-family**     |
//! | 13+    | varies    | extra_data     | Model-specific bytes (e.g., BWT primary index as u32 LE) |
//!
//! The `extra_data` section is only written when
//! [`ModelKind::extra_data_size`] returns a value greater than zero.
//!
//! Total header size:
//! - **13 bytes** for most adaptive models (Order1 / Order2 / Order3 …).
//! - **1037 bytes** for the static Order0 model.
//! - **17 bytes** for the BwtM03 model (13 + 4 bytes primary index).

use std::io::{self, Read, Write};

use crate::model::{ALPHABET_SIZE, ModelKind};

/// Magic bytes that identify a TAI compressed file (sequential format).
pub const MAGIC: &[u8; 4] = b"TAI1";

/// Magic bytes that identify a TAI parallel-block compressed file.
pub const MAGIC_PARALLEL: &[u8; 4] = b"TAI2";

/// Minimum header size in bytes (magic + model_kind + original_size).
///
/// Adaptive models (Order1, Order2, Order3) produce headers of exactly this
/// size.  The static Order0 model appends an additional 1024-byte frequency
/// table, for a total of [`HEADER_ORDER0_SIZE`].
pub const HEADER_MIN_SIZE: usize = 4 + 1 + 8;

/// Header size in bytes for the static [`ModelKind::Order0`] model.
pub const HEADER_ORDER0_SIZE: usize = HEADER_MIN_SIZE + ALPHABET_SIZE * 4;

/// Metadata prepended to every compressed file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// Which probability model was used during compression.
    pub model_kind: ModelKind,
    /// Number of bytes in the original (uncompressed) file.
    pub original_size: u64,
    /// Scaled per-symbol frequency counts — `Some` only for [`ModelKind::Order0`].
    pub frequencies: Option<[u32; ALPHABET_SIZE]>,
    /// Model-specific extra bytes appended after the frequency table.
    ///
    /// For most models this is empty.  For [`ModelKind::BwtM03`] it holds
    /// the 4-byte LE primary index required to invert the BWT.
    pub extra_data: Vec<u8>,
}

impl Header {
    /// Creates a header for an adaptive model (no frequency table).
    pub fn new_adaptive(model_kind: ModelKind, original_size: u64) -> Self {
        debug_assert!(
            !model_kind.has_freq_table(),
            "use Header::new_with_freq for models with frequency tables"
        );
        Self {
            model_kind,
            original_size,
            frequencies: None,
            extra_data: Vec::new(),
        }
    }

    /// Creates a header for the static Order0 model with its frequency table.
    pub fn new_order0(original_size: u64, frequencies: [u32; ALPHABET_SIZE]) -> Self {
        Self {
            model_kind: ModelKind::Order0,
            original_size,
            frequencies: Some(frequencies),
            extra_data: Vec::new(),
        }
    }

    /// Creates a header for any model that stores a frequency / alphabet table.
    pub fn new_with_freq(
        model_kind: ModelKind,
        original_size: u64,
        frequencies: [u32; ALPHABET_SIZE],
    ) -> Self {
        Self {
            model_kind,
            original_size,
            frequencies: Some(frequencies),
            extra_data: Vec::new(),
        }
    }

    /// Serializes the header into `writer`.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if the underlying write fails.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        writer.write_all(MAGIC)?;
        writer.write_all(&[self.model_kind as u8])?;
        writer.write_all(&self.original_size.to_le_bytes())?;
        if let Some(freq) = &self.frequencies {
            for &f in freq {
                writer.write_all(&f.to_le_bytes())?;
            }
        }
        if !self.extra_data.is_empty() {
            writer.write_all(&self.extra_data)?;
        }
        Ok(())
    }

    /// Deserializes a header from `reader`.
    ///
    /// # Errors
    ///
    /// Returns an [`io::Error`] if:
    /// - the magic bytes do not match [`MAGIC`],
    /// - the model-kind byte is unrecognised,
    /// - or the underlying read fails.
    pub fn read_from<R: Read>(reader: &mut R) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a TAI compressed file (bad magic bytes)",
            ));
        }

        let mut kind_buf = [0u8; 1];
        reader.read_exact(&mut kind_buf)?;
        let model_kind = ModelKind::try_from(kind_buf[0])?;

        let mut size_buf = [0u8; 8];
        reader.read_exact(&mut size_buf)?;
        let original_size = u64::from_le_bytes(size_buf);

        let frequencies = if model_kind.has_freq_table() {
            let mut freq = [0u32; ALPHABET_SIZE];
            for f in freq.iter_mut() {
                let mut buf = [0u8; 4];
                reader.read_exact(&mut buf)?;
                *f = u32::from_le_bytes(buf);
            }
            Some(freq)
        } else {
            None
        };

        let extra_size = model_kind.extra_data_size();
        let extra_data = if extra_size > 0 {
            let mut buf = vec![0u8; extra_size];
            reader.read_exact(&mut buf)?;
            buf
        } else {
            Vec::new()
        };

        Ok(Self {
            model_kind,
            original_size,
            frequencies,
            extra_data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order0_round_trip_serialization() {
        let mut freq = [1u32; ALPHABET_SIZE];
        freq[65] = 100;
        freq[66] = 200;
        let original = Header::new_order0(123_456_789, freq);

        let mut buf: Vec<u8> = Vec::new();
        original.write_to(&mut buf).unwrap();
        assert_eq!(buf.len(), HEADER_ORDER0_SIZE);
        assert_eq!(&buf[..4], b"TAI1");

        let mut cursor = std::io::Cursor::new(&buf);
        let decoded = Header::read_from(&mut cursor).unwrap();
        assert_eq!(original, decoded);
    }

    #[test]
    fn adaptive_round_trip_serialization() {
        for kind in [ModelKind::Order1, ModelKind::Order2, ModelKind::Order3] {
            let original = Header::new_adaptive(kind, 42_000);
            let mut buf: Vec<u8> = Vec::new();
            original.write_to(&mut buf).unwrap();
            assert_eq!(buf.len(), HEADER_MIN_SIZE);
            assert_eq!(&buf[..4], b"TAI1");

            let mut cursor = std::io::Cursor::new(&buf);
            let decoded = Header::read_from(&mut cursor).unwrap();
            assert_eq!(original, decoded);
        }
    }

    #[test]
    fn bad_magic_returns_error() {
        let bad = b"XXXX\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        let mut cursor = std::io::Cursor::new(bad);
        assert!(Header::read_from(&mut cursor).is_err());
    }

    #[test]
    fn unknown_model_kind_returns_error() {
        // TAI1 + 0xFF (bad kind) + 8 zero bytes for size
        let mut bad = b"TAI1".to_vec();
        bad.push(0xFF);
        bad.extend_from_slice(&[0u8; 8]);
        let mut cursor = std::io::Cursor::new(bad);
        assert!(Header::read_from(&mut cursor).is_err());
    }
}

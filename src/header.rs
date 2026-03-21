//! Compressed-file header serialization and deserialization.
//!
//! The header is written at the beginning of every `.tai` compressed file and
//! records the model id, original payload length, optional transformation
//! chain metadata, and optional model metadata (for example static or PPM
//! alphabet frequency tables).
//!
//! ## Binary layout (little-endian)
//!
//! | Field | Type | Description |
//! |-------|------|-------------|
//! | `magic` | `[u8; 4]` | ASCII `TAI1` |
//! | `model_kind` | `u8` | [`ModelKind`] discriminant |
//! | `original_size` | `u32` | Original uncompressed length in bytes |
//! | `num_transformations` | `u8` | Count of transformation records |
//! | *per transformation* | | |
//! | `transformation_id` | `u8` | [`TransformationKind`] discriminant |
//! | `transformation_metadata_len` | `u8` | Length of the following blob |
//! | `transformation_metadata` | `[u8; len]` | Opaque data for the inverse transform |
//! | `model_metadata_len` | `u16` | Length of model metadata (see note) |
//! | `model_metadata` | `[u8; len]` | Opaque model payload (e.g. 256×`u32` LE frequencies) |
//!
//! Transformation metadata lengths are stored as `u8` (maximum 255 bytes per
//! transformation). Model metadata can be up to 1024 bytes for a full
//! frequency table, so its length field is `u16` rather than `u8`.

use std::io::{self, Read, Write};

use crate::{
    model::{ALPHABET_SIZE, ModelKind},
    transformation::TransformationKind,
};

/// Magic bytes that identify a TAI compressed file (sequential format).
pub const MAGIC: &[u8; 4] = b"TAI1";

/// Magic bytes that identify a TAI parallel-block compressed file.
pub const MAGIC_PARALLEL: &[u8; 4] = b"TAI2";

/// Smallest on-disk header size: fixed prefix through the model-metadata length field,
/// with zero transformation records and zero model-metadata bytes.
pub const HEADER_MIN_SIZE: usize = 4 + 1 + 4 + 1 + 2;

/// One transformation applied during compression, in application order.
pub type TransformationRecord = (TransformationKind, Vec<u8>);

/// Metadata prepended to every compressed file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub model_kind: ModelKind,
    pub original_size: u32,
    pub transformations: Vec<TransformationRecord>,
    pub model_metadata: Vec<u8>,
}

impl Header {
    pub fn new_adaptive(
        model_kind: ModelKind,
        original_size: u32,
        transformations: Vec<TransformationRecord>,
    ) -> Self {
        debug_assert!(
            !model_kind.has_freq_table(),
            "use Header::new_with_freq for models with frequency tables"
        );
        Self {
            model_kind,
            original_size,
            transformations,
            model_metadata: Vec::new(),
        }
    }

    pub fn new_with_freq(
        model_kind: ModelKind,
        original_size: u32,
        frequencies: [u32; ALPHABET_SIZE],
        transformations: Vec<TransformationRecord>,
    ) -> Self {
        Self {
            model_kind,
            original_size,
            transformations,
            model_metadata: encode_frequency_table(&frequencies),
        }
    }

    pub fn write_len(&self) -> usize {
        let mut n = HEADER_MIN_SIZE;
        for (_, meta) in &self.transformations {
            n += 1 + 1 + meta.len();
        }
        n += self.model_metadata.len();
        n
    }

    pub fn write_to<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        if self.transformations.len() > usize::from(u8::MAX) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "too many transformations for header (max 255)",
            ));
        }
        for (_, meta) in &self.transformations {
            if meta.len() > usize::from(u8::MAX) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "transformation metadata exceeds 255 bytes",
                ));
            }
        }
        let model_len = u16::try_from(self.model_metadata.len()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "model metadata exceeds u16::MAX bytes",
            )
        })?;

        writer.write_all(MAGIC)?;
        writer.write_all(&[self.model_kind as u8])?;
        writer.write_all(&self.original_size.to_le_bytes())?;
        writer.write_all(&[self.transformations.len() as u8])?;
        for (kind, meta) in &self.transformations {
            writer.write_all(&[*kind as u8])?;
            writer.write_all(&[meta.len() as u8])?;
            writer.write_all(meta)?;
        }
        writer.write_all(&model_len.to_le_bytes())?;
        writer.write_all(&self.model_metadata)?;
        Ok(())
    }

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

        let mut size_buf = [0u8; 4];
        reader.read_exact(&mut size_buf)?;
        let original_size = u32::from_le_bytes(size_buf);

        let mut num_t = [0u8; 1];
        reader.read_exact(&mut num_t)?;
        let num_transformations = num_t[0] as usize;

        let mut transformations = Vec::with_capacity(num_transformations);
        for _ in 0..num_transformations {
            let mut id_buf = [0u8; 1];
            reader.read_exact(&mut id_buf)?;
            let tid = TransformationKind::from_u8(id_buf[0]).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown transformation id {:#04x}", id_buf[0]),
                )
            })?;

            let mut len_buf = [0u8; 1];
            reader.read_exact(&mut len_buf)?;
            let mlen = len_buf[0] as usize;
            let mut meta = vec![0u8; mlen];
            if mlen > 0 {
                reader.read_exact(&mut meta)?;
            }
            transformations.push((tid, meta));
        }

        let mut model_len_buf = [0u8; 2];
        reader.read_exact(&mut model_len_buf)?;
        let model_len = u16::from_le_bytes(model_len_buf) as usize;
        let mut model_metadata = vec![0u8; model_len];
        if model_len > 0 {
            reader.read_exact(&mut model_metadata)?;
        }

        if model_kind.has_freq_table() {
            decode_frequency_table(&model_metadata)?;
        } else if !model_metadata.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected model metadata for this model kind",
            ));
        }

        Ok(Self {
            model_kind,
            original_size,
            transformations,
            model_metadata,
        })
    }

    pub fn frequency_table(&self) -> io::Result<[u32; ALPHABET_SIZE]> {
        decode_frequency_table(&self.model_metadata)
    }
}

pub fn encode_frequency_table(freq: &[u32; ALPHABET_SIZE]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ALPHABET_SIZE * 4);
    for &f in freq {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

pub fn decode_frequency_table(data: &[u8]) -> io::Result<[u32; ALPHABET_SIZE]> {
    let expected = ALPHABET_SIZE * 4;
    if data.len() != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "frequency table must be {} bytes, got {}",
                expected,
                data.len()
            ),
        ));
    }
    let mut out = [0u32; ALPHABET_SIZE];
    for (i, chunk) in data.chunks_exact(4).enumerate() {
        out[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(out)
}

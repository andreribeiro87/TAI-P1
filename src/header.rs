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
//! | `transformation_metadata_len` | `u16` | Length of the following blob (LE) |
//! | `transformation_metadata` | `[u8; len]` | Opaque data for the inverse transform |
//! | `model_metadata_len` | `u16` | Length of model metadata (see note) |
//! | `model_metadata` | `[u8; len]` | Opaque model payload (e.g. 256×`u32` LE frequencies) |
//!
//! Transformation metadata lengths use `u16` so BPE merge lists and Re-Pair
//! grammar tables can exceed 255 bytes while staying in the on-disk header.

use std::io::{self, Read, Write};

use crate::{
    model::ModelKind,
    transformation::TransformationKind,
};

pub const MAGIC: &[u8; 4] = b"TAI1";
pub const MAGIC_PARALLEL: &[u8; 4] = b"TAI2";

pub type TransformationRecord = (TransformationKind, Vec<u8>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub model_kind: ModelKind,
    pub original_size: u32,
    pub transformations: Vec<TransformationRecord>,
    pub alphabet: Vec<u8>,
    pub model_metadata: Vec<u8>,
}

impl Header {
    pub fn new(
        model_kind: ModelKind,
        original_size: u32,
        transformations: Vec<TransformationRecord>,
        alphabet: Vec<u8>,
        model_metadata: Vec<u8>,
    ) -> Self {
        Self {
            model_kind,
            original_size,
            transformations,
            alphabet,
            model_metadata,
        }
    }

    pub fn write_len(&self) -> usize {
        let mut n = 4 + 1 + 4 + 1; // magic + model_kind + original_size + num_transformations
        for (_, meta) in &self.transformations {
            n += 1 + 4 + meta.len();
        }
        n += 2 + self.alphabet.len(); // alphabet_len + alphabet
        n += 2 + self.model_metadata.len(); // model_metadata_len + model_metadata
        n
    }

    pub fn write_to<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        if self.transformations.len() > usize::from(u8::MAX) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "too many transformations for header (max 255)",
            ));
        }
        let alphabet_len = u16::try_from(self.alphabet.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "alphabet exceeds u16::MAX bytes")
        })?;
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
            writer.write_all(&(meta.len() as u32).to_le_bytes())?;
            writer.write_all(meta)?;
        }
        writer.write_all(&alphabet_len.to_le_bytes())?;
        writer.write_all(&self.alphabet)?;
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

            let mut len_buf = [0u8; 4];
            reader.read_exact(&mut len_buf)?;
            let mlen = u32::from_le_bytes(len_buf) as usize;
            let mut meta = vec![0u8; mlen];
            if mlen > 0 {
                reader.read_exact(&mut meta)?;
            }
            transformations.push((tid, meta));
        }

        let mut alphabet_len_buf = [0u8; 2];
        reader.read_exact(&mut alphabet_len_buf)?;
        let alphabet_len = u16::from_le_bytes(alphabet_len_buf) as usize;
        let mut alphabet = vec![0u8; alphabet_len];
        if alphabet_len > 0 {
            reader.read_exact(&mut alphabet)?;
        }

        let mut model_len_buf = [0u8; 2];
        reader.read_exact(&mut model_len_buf)?;
        let model_len = u16::from_le_bytes(model_len_buf) as usize;
        let mut model_metadata = vec![0u8; model_len];
        if model_len > 0 {
            reader.read_exact(&mut model_metadata)?;
        }

        Ok(Self {
            model_kind,
            original_size,
            transformations,
            alphabet,
            model_metadata,
        })
    }
}

//! Decompression pipeline: compressed bytes → arithmetic decoding → output bytes.
//!
//! Credit for the arithmetic-coding implementation:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::io::{self, Cursor, Read};

use arithmetic_coding::Decoder;
use bitstream_io::{BigEndian, BitReader};
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;

use crate::{
    header::{Header, MAGIC_PARALLEL},
    model::DynModel,
    transformation::inverse_by_kind,
};

fn make_progress(len: u64, label: &str, show_progress: bool) -> ProgressBar {
    if !show_progress {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new(len);
    pb.set_style(
        ProgressStyle::with_template(
            "  {prefix:.bold} [{bar:40.green/blue}] {pos}/{len} bytes ({per_sec}) {msg}",
        )
        .unwrap()
        .progress_chars("█▓░"),
    );
    pb.set_prefix(label.to_string());
    pb
}

fn make_spinner(label: &str, show_progress: bool) -> ProgressBar {
    if !show_progress {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::with_template("  {prefix:.bold} {spinner:.cyan} {msg}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]),
    );
    pb.set_prefix(label.to_string());
    pb
}

pub fn decompress(data: &[u8]) -> io::Result<Vec<u8>> {
    decompress_impl(data, true)
}

pub fn decompress_silent(data: &[u8]) -> io::Result<Vec<u8>> {
    decompress_impl(data, false)
}

fn decompress_impl(data: &[u8], show_progress: bool) -> io::Result<Vec<u8>> {
    if data.len() < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "input too short to contain a TAI header",
        ));
    }
    match &data[..4] {
        b"TAI2" => decompress_parallel(data, show_progress),
        _ => decompress_sequential(data, show_progress),
    }
}

fn decompress_sequential(data: &[u8], show_progress: bool) -> io::Result<Vec<u8>> {
    let mut cursor = Cursor::new(data);
    let header = Header::read_from(&mut cursor)?;

    let model = DynModel::from_header(
        header.model_kind,
        &header.alphabet,
        std::collections::HashMap::new(),
        &header.model_metadata,
    );

    let expected = header.original_size as u64;
    let pb = make_progress(expected, "decoding", show_progress);

    let bitreader = BitReader::endian(cursor, BigEndian);
    let mut decoder = Decoder::new(crate::model::Indexed::new(model), bitreader)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut decoded = Vec::with_capacity(header.original_size as usize);
    let update_every = (header.original_size as usize / 200).max(1);
    let mut count = 0usize;

    for result in decoder.decode_sequence().take(header.original_size as usize) {
        let byte = result.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        decoded.push(byte);
        count += 1;
        if count % update_every == 0 {
            pb.set_position(count as u64);
        }
    }
    pb.set_position(expected);
    pb.finish_with_message("done");

    for (kind, meta) in header.transformations.iter().rev() {
        let sp = make_spinner("inverse", show_progress);
        sp.set_message(format!("{kind:?}..."));
        sp.enable_steady_tick(std::time::Duration::from_millis(80));
        decoded = inverse_by_kind(*kind, decoded, meta)?;
        sp.finish_with_message(format!("{} bytes", decoded.len()));
    }

    if decoded.len() != header.original_size as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "decompressed {} bytes but header says {}",
                decoded.len(),
                header.original_size
            ),
        ));
    }

    Ok(decoded)
}

fn decompress_parallel(data: &[u8], show_progress: bool) -> io::Result<Vec<u8>> {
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

    let pb = make_progress(num_blocks as u64, "parallel", show_progress);
    let decompressed_blocks: Result<Vec<Vec<u8>>, io::Error> = block_slices
        .par_iter()
        .enumerate()
        .map(|(i, block)| {
            let result = decompress_sequential(block, false);
            pb.set_position((i + 1) as u64);
            result
        })
        .collect();
    let decompressed_blocks = decompressed_blocks?;
    pb.finish_with_message("done");

    let total_len: usize = decompressed_blocks.iter().map(|b| b.len()).sum();
    let mut output = Vec::with_capacity(total_len);
    for block in decompressed_blocks {
        output.extend_from_slice(&block);
    }

    Ok(output)
}

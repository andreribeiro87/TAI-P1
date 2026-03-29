//! Compression pipeline: input bytes → modeling → arithmetic coding.
//!
//! Credit for the arithmetic-coding implementation:
//! Jordan – <https://crates.io/crates/arithmetic-coding>

use std::io;

use arithmetic_coding::Encoder;
use bitstream_io::{BigEndian, BitWrite, BitWriter};
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;

use crate::header::{Header, MAGIC_PARALLEL};

use crate::model::{DynModel, ModelKind};
use crate::transformation::{apply_forward_chain, Transformation};

fn make_progress(len: u64, label: &str) -> ProgressBar {
    let pb = ProgressBar::new(len);
    pb.set_style(
        ProgressStyle::with_template(
            "  {prefix:.bold} [{bar:40.cyan/blue}] {pos}/{len} bytes ({per_sec}) {msg}",
        )
        .unwrap()
        .progress_chars("█▓░"),
    );
    pb.set_prefix(label.to_string());
    pb
}

fn make_spinner(label: &str) -> ProgressBar {
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::with_template("  {prefix:.bold} {spinner:.cyan} {msg}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]),
    );
    pb.set_prefix(label.to_string());
    pb
}

fn finish_info(pb: &ProgressBar, msg: impl Into<std::borrow::Cow<'static, str>>) {
    pb.finish_with_message(msg);
    pb.println(format!("  {}", pb.message()));
}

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

    // ── Transforms ────────────────────────────────────────────────────────
    let sp = make_spinner("transforms");
    sp.set_message("applying pipeline...");
    sp.enable_steady_tick(std::time::Duration::from_millis(80));
    let (encode_cow, transformation_records) = apply_forward_chain(data, transformations);
    let encode_data = encode_cow.as_ref();
    finish_info(
        &sp,
        format!("done ({} bytes → {} bytes)", data.len(), encode_data.len()),
    );

    // ── Model init ────────────────────────────────────────────────────────
    let sp2 = make_spinner("model");
    sp2.set_message(format!("initializing {model_kind:?}..."));
    sp2.enable_steady_tick(std::time::Duration::from_millis(80));
    let (model, opt_freq) = DynModel::for_compress(model_kind, encode_data);
    finish_info(&sp2, "ready");

    let header = match opt_freq {
        Some(freq) => {
            Header::new_with_freq(model_kind, original_size, freq, transformation_records)
        }
        None => Header::new_adaptive(model_kind, original_size, transformation_records),
    };

    // ── Encode with progress bar ──────────────────────────────────────────
    let pb = make_progress(encode_data.len() as u64, "encoding");
    let mut bitwriter = BitWriter::endian(Vec::new(), BigEndian);
    let mut encoder = Encoder::new(model, &mut bitwriter);
    let update_every = (encode_data.len() / 200).max(1);
    for (i, &byte) in encode_data.iter().enumerate() {
        encoder
            .encode(Some(&byte))
            .expect("in-memory arithmetic encode should never fail");
        if i % update_every == 0 {
            pb.set_position(i as u64 + 1);
        }
    }
    // EOF sentinel — without this the decoder loops forever
    encoder
        .encode(None)
        .expect("in-memory arithmetic encode should never fail");
    pb.set_position(encode_data.len() as u64);
    pb.finish_with_message("done");
    encoder
        .flush()
        .expect("in-memory encoder flush should never fail");
    let mut bitwriter = bitwriter;
    bitwriter
        .byte_align()
        .expect("in-memory byte-align should never fail");
    let payload = bitwriter.into_writer();

    let mut output = Vec::with_capacity(header.write_len() + payload.len());
    header.write_to(&mut output)?;
    output.extend_from_slice(&payload);
    Ok(output)
}

pub fn compress_parallel(
    data: &[u8],
    model_kind: ModelKind,
    block_size: usize,
    transformations: &[&dyn Transformation],
) -> io::Result<Vec<u8>> {
    let blocks: Vec<&[u8]> = data.chunks(block_size).collect();
    let num_blocks = blocks.len() as u32;

    let pb = make_progress(data.len() as u64, "parallel");
    let compressed_blocks: Result<Vec<Vec<u8>>, io::Error> = blocks
        .par_iter()
        .enumerate()
        .map(|(i, block)| {
            let result = compress(block, model_kind, transformations);
            let done = blocks[..=i].iter().map(|b| b.len()).sum::<usize>();
            pb.set_position(done as u64);
            result
        })
        .collect();
    let compressed_blocks = compressed_blocks?;
    pb.finish_with_message("done");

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

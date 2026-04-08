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
use crate::transformation::{
    Transformation, TransformationKind, apply_forward_chain, inverse_by_kind,
};

fn archive_output_size(
    original_input_len: usize,
    encoded_data: &[u8],
    transformation_records: &[(TransformationKind, Vec<u8>)],
) -> io::Result<u32> {
    let final_len = if transformation_records
        .iter()
        .any(|(kind, _)| *kind == TransformationKind::ImageNativeStill)
    {
        let mut reconstructed = encoded_data.to_vec();
        for (kind, metadata) in transformation_records.iter().rev() {
            reconstructed = inverse_by_kind(*kind, reconstructed, metadata)?;
        }
        reconstructed.len()
    } else {
        original_input_len
    };

    u32::try_from(final_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "output length does not fit in header original_size (u32)",
        )
    })
}

fn make_progress(len: u64, label: &str, show_progress: bool) -> ProgressBar {
    if !show_progress {
        return ProgressBar::hidden();
    }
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

fn finish_info(
    pb: &ProgressBar,
    show_progress: bool,
    msg: impl Into<std::borrow::Cow<'static, str>>,
) {
    if !show_progress {
        return;
    }
    pb.finish_with_message(msg);
    pb.println(format!("  {}", pb.message()));
}

fn compress_impl(
    data: &[u8],
    model_kind: ModelKind,
    transformations: &[&dyn Transformation],
    show_progress: bool,
) -> io::Result<Vec<u8>> {
    let sp = make_spinner("transforms", show_progress);
    sp.set_message("applying pipeline...");
    sp.enable_steady_tick(std::time::Duration::from_millis(80));
    let (encode_cow, transformation_records) = apply_forward_chain(data, transformations);
    let encode_data = encode_cow.as_ref();
    let original_size = archive_output_size(data.len(), encode_data, &transformation_records)?;
    finish_info(
        &sp,
        show_progress,
        format!("done ({} bytes → {} bytes)", data.len(), encode_data.len()),
    );

    let sp2 = make_spinner("model", show_progress);
    sp2.set_message(format!("initializing {model_kind:?}..."));
    sp2.enable_steady_tick(std::time::Duration::from_millis(80));
    let (model, opt_freq) = DynModel::for_compress(model_kind, encode_data);
    finish_info(&sp2, show_progress, "ready");

    let header = match opt_freq {
        Some(freq) => {
            Header::new_with_freq(model_kind, original_size, freq, transformation_records)
        }
        None => Header::new_adaptive(model_kind, original_size, transformation_records),
    };

    let pb = make_progress(encode_data.len() as u64, "encoding", show_progress);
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

pub fn compress(
    data: &[u8],
    model_kind: ModelKind,
    transformations: &[&dyn Transformation],
) -> io::Result<Vec<u8>> {
    compress_impl(data, model_kind, transformations, true)
}

pub fn compress_silent(
    data: &[u8],
    model_kind: ModelKind,
    transformations: &[&dyn Transformation],
) -> io::Result<Vec<u8>> {
    compress_impl(data, model_kind, transformations, false)
}

pub fn compress_parallel(
    data: &[u8],
    model_kind: ModelKind,
    block_size: usize,
    transformations: &[&dyn Transformation],
) -> io::Result<Vec<u8>> {
    let blocks: Vec<&[u8]> = data.chunks(block_size).collect();
    let num_blocks = blocks.len() as u32;

    let pb = make_progress(data.len() as u64, "parallel", true);
    let compressed_blocks: Result<Vec<Vec<u8>>, io::Error> = blocks
        .par_iter()
        .enumerate()
        .map(|(i, block)| {
            let result = compress_impl(block, model_kind, transformations, false);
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

use arithmetic_coding::{Decoder, Encoder};
use bitstream_io::{BigEndian, BitReader, BitWrite, BitWriter};
use rayon::prelude::*;
use std::{
    env, fs, io,
    io::{Cursor, Read},
    path::{Path, PathBuf},
    process,
};

use crate::transformation::learned_reorder::{TransformAction, TransformPolicy};
use crate::{
    header::{Header, MAGIC_PARALLEL},
    mmap::mmap_read,
    model::{CompressModel, ModelKind, alphabet_from_data},
    transformation::{Transformation, apply_forward_chain, inverse_by_kind},
};

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub fn parse_paths() -> (PathBuf, PathBuf) {
    let mut args = env::args_os();
    let program = args.next().unwrap_or_default();
    let input = match args.next() {
        Some(path) => PathBuf::from(path),
        None => usage(program),
    };
    let output = match args.next() {
        Some(path) => PathBuf::from(path),
        None => usage(program),
    };
    if args.next().is_some() {
        usage(program);
    }
    (input, output)
}

fn usage(program: impl Into<std::ffi::OsString>) -> ! {
    let program = program.into();
    let program = Path::new(&program)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("generated-bin");
    eprintln!("usage: {program} <input> <output>");
    process::exit(2);
}

pub fn exit_with_error(error: io::Error) -> ! {
    eprintln!("error: {error}");
    process::exit(1);
}

pub fn unsupported_model_error(kind: ModelKind) -> io::Error {
    invalid_data(format!(
        "archive model {} is not supported by this binary",
        kind.label()
    ))
}

pub fn read_input(path: &Path) -> io::Result<Vec<u8>> {
    mmap_read(path)
        .map(|bytes| bytes.to_vec())
        .map_err(|error| invalid_input(format!("cannot read {}: {error}", path.display())))
}

pub fn write_output(path: &Path, data: &[u8]) -> io::Result<()> {
    fs::write(path, data)
        .map_err(|error| invalid_input(format!("cannot write {}: {error}", path.display())))
}

pub fn read_header(data: &[u8]) -> io::Result<(Header, Cursor<&[u8]>)> {
    if data.starts_with(MAGIC_PARALLEL) {
        return Err(invalid_data(
            "parallel TAI2 archives cannot be decoded via read_header; \
             use decompress_with_dispatch instead",
        ));
    }
    let mut cursor = Cursor::new(data);
    let header = Header::read_from(&mut cursor)?;
    Ok((header, cursor))
}

// ── Generic single-model compress (no DynModel) ─────────────────────────

pub fn compress_bytes<M: CompressModel>(
    data: &[u8],
    model_kind: ModelKind,
    transform_actions: Vec<TransformAction>,
) -> io::Result<Vec<u8>> {
    let original_size = u32::try_from(data.len())
        .map_err(|_| invalid_input("input length does not fit in header original_size (u32)"))?;

    let owned_transforms = TransformPolicy::new(transform_actions).to_transformations();
    let transformations: Vec<&dyn Transformation> =
        owned_transforms.iter().map(|t| t.as_ref()).collect();

    let (encode_cow, transformation_records) = apply_forward_chain(data, &transformations);
    let encode_data = encode_cow.as_ref();
    let alphabet = alphabet_from_data(encode_data);
    let (model, model_metadata) = M::build_for_compress(encode_data, &alphabet);
    let header = Header::new(
        model_kind,
        original_size,
        transformation_records,
        alphabet,
        model_metadata,
    );

    let mut bitwriter = BitWriter::endian(Vec::new(), BigEndian);
    let mut encoder = Encoder::new(crate::model::Indexed::new(model), &mut bitwriter)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    for &byte in encode_data {
        encoder
            .encode(Some(&byte))
            .expect("in-memory arithmetic encode should never fail");
    }
    encoder
        .finish()
        .expect("in-memory encoder flush should never fail");
    bitwriter
        .byte_align()
        .expect("in-memory byte-align should never fail");

    let payload = bitwriter.into_writer();
    let mut output = Vec::with_capacity(header.write_len() + payload.len());
    header.write_to(&mut output)?;
    output.extend_from_slice(&payload);
    Ok(output)
}

// ── Generic single-model decompress (no DynModel) ───────────────────────

pub fn decompress_from_header<M: CompressModel>(
    header: Header,
    cursor: Cursor<&[u8]>,
) -> io::Result<Vec<u8>> {
    let model = M::build_from_header(
        &header.alphabet,
        std::collections::HashMap::new(),
        &header.model_metadata,
    );
    let bitreader = BitReader::endian(cursor, BigEndian);
    let mut decoder = Decoder::new(crate::model::Indexed::new(model), bitreader)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut decoded = Vec::with_capacity(header.original_size as usize);
    for result in decoder.decode_sequence().take(header.original_size as usize) {
        let byte = result.map_err(|error| invalid_data(error.to_string()))?;
        decoded.push(byte);
    }

    for (kind, meta) in header.transformations.iter().rev() {
        decoded = inverse_by_kind(*kind, decoded, meta)?;
    }

    if decoded.len() != header.original_size as usize {
        return Err(invalid_data(format!(
            "decompressed {} bytes but header says {}",
            decoded.len(),
            header.original_size
        )));
    }

    Ok(decoded)
}

// ── Heuristic compress: parallel or sequential ──────────────────────────

pub fn heuristic_compress<M: CompressModel>(
    data: &[u8],
    model_kind: ModelKind,
    transform_actions: Vec<TransformAction>,
    parallel_block_size: Option<usize>,
) -> io::Result<Vec<u8>> {
    match parallel_block_size {
        Some(block_size) => {
            compress_parallel_mono::<M>(data, model_kind, transform_actions, block_size)
        }
        None => compress_bytes::<M>(data, model_kind, transform_actions),
    }
}

fn compress_parallel_mono<M: CompressModel>(
    data: &[u8],
    model_kind: ModelKind,
    transform_actions: Vec<TransformAction>,
    block_size: usize,
) -> io::Result<Vec<u8>> {
    let blocks: Vec<&[u8]> = data.chunks(block_size).collect();
    let num_blocks = blocks.len() as u32;

    let compressed_blocks: Result<Vec<Vec<u8>>, io::Error> = blocks
        .par_iter()
        .map(|block| compress_bytes::<M>(block, model_kind, transform_actions.clone()))
        .collect();
    let compressed_blocks = compressed_blocks?;

    let total_payload: usize = compressed_blocks.iter().map(|b| 4 + b.len()).sum();
    let mut output = Vec::with_capacity(4 + 4 + total_payload);

    output.extend_from_slice(MAGIC_PARALLEL);
    output.extend_from_slice(&num_blocks.to_le_bytes());

    for block in &compressed_blocks {
        output.extend_from_slice(&(block.len() as u32).to_le_bytes());
        output.extend_from_slice(block);
    }

    Ok(output)
}

// ── Generic decompress dispatch: handles both TAI1 and TAI2 ─────────────

pub fn decompress_with_dispatch<F>(data: &[u8], dispatch: F) -> io::Result<Vec<u8>>
where
    F: Fn(Header, Cursor<&[u8]>) -> io::Result<Vec<u8>> + Sync,
{
    if data.len() < 4 {
        return Err(invalid_data("input too short to contain a TAI header"));
    }
    if data.starts_with(MAGIC_PARALLEL) {
        decompress_parallel_dispatch(data, &dispatch)
    } else {
        let (header, cursor) = read_header(data)?;
        dispatch(header, cursor)
    }
}

fn decompress_parallel_dispatch<F>(data: &[u8], dispatch: &F) -> io::Result<Vec<u8>>
where
    F: Fn(Header, Cursor<&[u8]>) -> io::Result<Vec<u8>> + Sync,
{
    let mut cursor = Cursor::new(data);
    let mut magic = [0u8; 4];
    cursor.read_exact(&mut magic)?;
    if &magic != MAGIC_PARALLEL {
        return Err(invalid_data("not a TAI2 parallel file"));
    }

    let mut num_blocks_buf = [0u8; 4];
    cursor.read_exact(&mut num_blocks_buf)?;
    let num_blocks = u32::from_le_bytes(num_blocks_buf) as usize;

    let pos = cursor.position() as usize;
    let remaining = &data[pos..];

    let mut block_slices = Vec::with_capacity(num_blocks);
    let mut offset = 0usize;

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

    let decompressed_blocks: Result<Vec<Vec<u8>>, io::Error> = block_slices
        .par_iter()
        .map(|block| {
            let (header, block_cursor) = read_header(block)?;
            dispatch(header, block_cursor)
        })
        .collect();
    let decompressed_blocks = decompressed_blocks?;

    let total_len: usize = decompressed_blocks.iter().map(|b| b.len()).sum();
    let mut output = Vec::with_capacity(total_len);
    for block in decompressed_blocks {
        output.extend_from_slice(&block);
    }
    Ok(output)
}

// ── Legacy single-model entry points ────────────────────────────────────

pub fn named_model_compress_main<M: CompressModel>(model_kind: ModelKind) {
    let (input, output) = parse_paths();
    let data = read_input(&input).unwrap_or_else(|e| exit_with_error(e));
    let compressed =
        compress_bytes::<M>(&data, model_kind, Vec::new()).unwrap_or_else(|e| exit_with_error(e));
    write_output(&output, &compressed).unwrap_or_else(|e| exit_with_error(e));

    let ratio = if compressed.is_empty() {
        0.0
    } else {
        data.len() as f64 / compressed.len() as f64
    };
    println!("model: {}", model_kind.label());
    println!(
        "compressed {} -> {} ({:.3} MB -> {:.3} MB, ratio {ratio:.3})",
        input.display(),
        output.display(),
        data.len() as f64 / 1_048_576.0,
        compressed.len() as f64 / 1_048_576.0,
    );
}

pub fn named_model_decompress_main<M: CompressModel>(expected_kind: ModelKind) {
    let (input, output) = parse_paths();
    let data = read_input(&input).unwrap_or_else(|e| exit_with_error(e));
    let (header, cursor) = read_header(&data).unwrap_or_else(|e| exit_with_error(e));
    if header.model_kind != expected_kind {
        exit_with_error(invalid_data(format!(
            "archive model {} does not match expected {}",
            header.model_kind.label(),
            expected_kind.label()
        )));
    }
    let decompressed =
        decompress_from_header::<M>(header, cursor).unwrap_or_else(|e| exit_with_error(e));
    write_output(&output, &decompressed).unwrap_or_else(|e| exit_with_error(e));
    println!(
        "decompressed {} -> {} ({:.3} MB)",
        input.display(),
        output.display(),
        decompressed.len() as f64 / 1_048_576.0,
    );
}

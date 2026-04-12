use arithmetic_coding::{Decoder, Encoder};
use bitstream_io::{BigEndian, BitReader, BitWrite, BitWriter};
use log::debug;
use std::{
    env, fs, io,
    io::{Cursor, Read},
    path::{Path, PathBuf},
    process,
};

use crate::{
    compress::compress_parallel,
    decompress::decompress_silent,
    header::{Header, MAGIC_PARALLEL},
    heuristic::{HeuristicMode, infer_compression_plan},
    mmap::mmap_read,
    model::{CompressModel, ModelKind, alphabet_from_data},
    transformation::{Transformation, apply_forward_chain, inverse_by_kind},
};

use crate::model::{
    fenwick::{FenwickOrder0Model, FenwickOrder1Model, FenwickOrder2Model},
    glibc_rand::GlibcRandByteModel,
    order0::r#static::Order0Model,
    ppm::{PpmModel, PpmdModel, PpmzModel},
};
use crate::transformation::bwt::BwtM03Transformation;

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn parse_paths() -> (PathBuf, PathBuf) {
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
    debug!("usage: {program} <input> <output>");
    process::exit(2);
}

fn exit_with_error(error: io::Error) -> ! {
    debug!("error: {error}");
    process::exit(1);
}

fn read_input(path: &Path) -> io::Result<Vec<u8>> {
    mmap_read(path)
        .map(|bytes| bytes.to_vec())
        .map_err(|error| invalid_input(format!("cannot read {}: {error}", path.display())))
}

fn write_output(path: &Path, data: &[u8]) -> io::Result<()> {
    fs::write(path, data)
        .map_err(|error| invalid_input(format!("cannot write {}: {error}", path.display())))
}

fn compress_bytes<M: CompressModel>(data: &[u8], model_kind: ModelKind) -> io::Result<Vec<u8>> {
    let original_size = u32::try_from(data.len())
        .map_err(|_| invalid_input("input length does not fit in header original_size (u32)"))?;

    let bwt = BwtM03Transformation {};
    let mut transformations: Vec<&dyn Transformation> = Vec::new();
    if !model_kind.prefers_identity_transform() {
        transformations.push(&bwt);
    }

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
    let mut encoder = Encoder::new(model, &mut bitwriter);
    for (i, &byte) in encode_data.iter().enumerate() {
        encoder
            .encode(Some(&byte), i as u32)
            .expect("in-memory arithmetic encode should never fail");
    }
    encoder
        .flush()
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

fn read_header(data: &[u8]) -> io::Result<(Header, Cursor<&[u8]>)> {
    if data.starts_with(MAGIC_PARALLEL) {
        return Err(invalid_data(
            "parallel TAI2 archives are not supported by generated model-specific binaries",
        ));
    }

    let mut cursor = Cursor::new(data);
    let header = Header::read_from(&mut cursor)?;
    Ok((header, cursor))
}

fn default_transformations_for_kind(model_kind: ModelKind) -> Vec<Box<dyn Transformation>> {
    if model_kind.prefers_identity_transform() {
        Vec::new()
    } else {
        vec![Box::new(BwtM03Transformation {})]
    }
}

fn heuristic_mode_supports_model(mode: HeuristicMode, model_kind: ModelKind) -> bool {
    matches!(
        (mode, model_kind),
        (HeuristicMode::Fast, ModelKind::GlibcRandByte)
            | (HeuristicMode::NormalFast, ModelKind::GlibcRandByte)
            | (HeuristicMode::NormalAccurate, ModelKind::GlibcRandByte)
            | (HeuristicMode::Accurate, ModelKind::GlibcRandByte)
            | (HeuristicMode::Fast, ModelKind::Order0)
            | (HeuristicMode::NormalFast, ModelKind::FenwickOrder0)
            | (HeuristicMode::Fast, ModelKind::FenwickOrder1)
            | (HeuristicMode::NormalFast, ModelKind::FenwickOrder1)
            | (HeuristicMode::NormalAccurate, ModelKind::FenwickOrder1)
            | (HeuristicMode::Accurate, ModelKind::FenwickOrder1)
            | (HeuristicMode::NormalFast, ModelKind::FenwickOrder2)
            | (HeuristicMode::NormalAccurate, ModelKind::FenwickOrder2)
            | (HeuristicMode::Accurate, ModelKind::FenwickOrder2)
            | (HeuristicMode::NormalAccurate, ModelKind::PpmLite)
            | (HeuristicMode::Accurate, ModelKind::PpmLite)
            | (HeuristicMode::NormalAccurate, ModelKind::PpmZ)
            | (HeuristicMode::Accurate, ModelKind::PpmZ)
            | (HeuristicMode::Accurate, ModelKind::PpmD)
    )
}

fn validate_parallel_heuristic_archive(mode: HeuristicMode, data: &[u8]) -> io::Result<()> {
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
    let mut offset = 0usize;

    for block_index in 0..num_blocks {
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

        let block = &remaining[offset..offset + len];
        let (header, _) = read_header(block)?;
        if !heuristic_mode_supports_model(mode, header.model_kind) {
            return Err(invalid_data(format!(
                "parallel block {} uses unsupported model {} for this generated heuristic decompressor",
                block_index,
                header.model_kind.label()
            )));
        }

        offset += len;
    }

    Ok(())
}

fn decompress_from_header<M: CompressModel>(
    header: Header,
    cursor: Cursor<&[u8]>,
) -> io::Result<Vec<u8>> {
    let model = M::build_from_header(
        &header.alphabet,
        std::collections::HashMap::new(),
        &header.model_metadata,
    );
    let bitreader = BitReader::endian(cursor, BigEndian);
    let mut decoder = Decoder::new(model, bitreader)
        .map_err(|error| invalid_data(format!("failed to create decoder: {error}")))?;

    let mut decoded = Vec::with_capacity(header.original_size as usize);
    for result in decoder.decode_all().take(header.original_size as usize) {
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

fn run_model_compress<M: CompressModel>(
    model_kind: ModelKind,
    input: &Path,
    output: &Path,
) -> io::Result<()> {
    let data = read_input(input)?;
    let compressed = compress_bytes::<M>(&data, model_kind)?;
    write_output(output, &compressed)?;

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
    Ok(())
}

fn run_model_decompress<M: CompressModel>(
    expected_kind: ModelKind,
    input: &Path,
    output: &Path,
) -> io::Result<()> {
    let data = read_input(input)?;
    let (header, cursor) = read_header(&data)?;
    if header.model_kind != expected_kind {
        return Err(invalid_data(format!(
            "archive model {} is not supported by this generated decompressor",
            header.model_kind.label()
        )));
    }

    let decompressed = decompress_from_header::<M>(header, cursor)?;
    write_output(output, &decompressed)?;

    println!(
        "decompressed {} -> {} ({:.3} MB)",
        input.display(),
        output.display(),
        decompressed.len() as f64 / 1_048_576.0,
    );
    Ok(())
}

fn run_heuristic_compress(mode: HeuristicMode, input: &Path, output: &Path) -> io::Result<()> {
    let input_string = input.to_string_lossy();
    let plan = infer_compression_plan(&input_string, mode);
    let resolved = plan.model;

    if let Some(block_size) = plan.parallel_block_size {
        let data = read_input(input)?;
        let transforms = default_transformations_for_kind(resolved);
        let transform_refs: Vec<&dyn Transformation> =
            transforms.iter().map(|item| item.as_ref()).collect();
        let compressed = compress_parallel(&data, resolved, block_size, &transform_refs)?;
        write_output(output, &compressed)?;

        let ratio = if compressed.is_empty() {
            0.0
        } else {
            data.len() as f64 / compressed.len() as f64
        };

        println!("model: {}", resolved.label());
        println!("parallel block size: {block_size}");
        println!(
            "compressed {} -> {} ({:.3} MB -> {:.3} MB, ratio {ratio:.3})",
            input.display(),
            output.display(),
            data.len() as f64 / 1_048_576.0,
            compressed.len() as f64 / 1_048_576.0,
        );
        return Ok(());
    }

    match resolved {
        ModelKind::GlibcRandByte => {
            run_model_compress::<GlibcRandByteModel>(ModelKind::GlibcRandByte, input, output)
        }
        ModelKind::Order0 => run_model_compress::<Order0Model>(ModelKind::Order0, input, output),
        ModelKind::FenwickOrder0 => {
            run_model_compress::<FenwickOrder0Model>(ModelKind::FenwickOrder0, input, output)
        }
        ModelKind::FenwickOrder1 => {
            run_model_compress::<FenwickOrder1Model>(ModelKind::FenwickOrder1, input, output)
        }
        ModelKind::FenwickOrder2 => {
            run_model_compress::<FenwickOrder2Model>(ModelKind::FenwickOrder2, input, output)
        }
        ModelKind::PpmLite => run_model_compress::<PpmModel>(ModelKind::PpmLite, input, output),
        ModelKind::PpmZ => run_model_compress::<PpmzModel>(ModelKind::PpmZ, input, output),
        ModelKind::PpmD => run_model_compress::<PpmdModel>(ModelKind::PpmD, input, output),
        unsupported => Err(invalid_data(format!(
            "heuristic mode selected unsupported generated-bin model {}",
            unsupported.label()
        ))),
    }
}

fn run_heuristic_decompress(mode: HeuristicMode, input: &Path, output: &Path) -> io::Result<()> {
    let data = read_input(input)?;

    if data.starts_with(MAGIC_PARALLEL) {
        validate_parallel_heuristic_archive(mode, &data)?;
        let decompressed = decompress_silent(&data)?;
        write_output(output, &decompressed)?;
        println!(
            "decompressed {} -> {} ({:.3} MB)",
            input.display(),
            output.display(),
            decompressed.len() as f64 / 1_048_576.0,
        );
        return Ok(());
    }

    let (header, cursor) = read_header(&data)?;

    let decompressed = match header.model_kind {
        ModelKind::GlibcRandByte if heuristic_mode_supports_model(mode, header.model_kind) => {
            decompress_from_header::<GlibcRandByteModel>(header, cursor)?
        }
        ModelKind::Order0 if heuristic_mode_supports_model(mode, header.model_kind) => {
            decompress_from_header::<Order0Model>(header, cursor)?
        }
        ModelKind::FenwickOrder0 if heuristic_mode_supports_model(mode, header.model_kind) => {
            decompress_from_header::<FenwickOrder0Model>(header, cursor)?
        }
        ModelKind::FenwickOrder1 if heuristic_mode_supports_model(mode, header.model_kind) => {
            decompress_from_header::<FenwickOrder1Model>(header, cursor)?
        }
        ModelKind::FenwickOrder2 if heuristic_mode_supports_model(mode, header.model_kind) => {
            decompress_from_header::<FenwickOrder2Model>(header, cursor)?
        }
        ModelKind::PpmLite if heuristic_mode_supports_model(mode, header.model_kind) => {
            decompress_from_header::<PpmModel>(header, cursor)?
        }
        ModelKind::PpmZ if heuristic_mode_supports_model(mode, header.model_kind) => {
            decompress_from_header::<PpmzModel>(header, cursor)?
        }
        ModelKind::PpmD if heuristic_mode_supports_model(mode, header.model_kind) => {
            decompress_from_header::<PpmdModel>(header, cursor)?
        }
        unsupported => {
            return Err(invalid_data(format!(
                "archive model {} is not supported by this generated heuristic decompressor",
                unsupported.label()
            )));
        }
    };

    write_output(output, &decompressed)?;
    println!(
        "decompressed {} -> {} ({:.3} MB)",
        input.display(),
        output.display(),
        decompressed.len() as f64 / 1_048_576.0,
    );
    Ok(())
}

pub fn named_model_compress_main<M: CompressModel>(model_kind: ModelKind) {
    let (input, output) = parse_paths();
    if let Err(error) = run_model_compress::<M>(model_kind, &input, &output) {
        exit_with_error(error);
    }
}

pub fn named_model_decompress_main<M: CompressModel>(expected_kind: ModelKind) {
    let (input, output) = parse_paths();
    if let Err(error) = run_model_decompress::<M>(expected_kind, &input, &output) {
        exit_with_error(error);
    }
}

pub fn named_heuristic_compress_main(mode: HeuristicMode) {
    let (input, output) = parse_paths();
    if let Err(error) = run_heuristic_compress(mode, &input, &output) {
        exit_with_error(error);
    }
}

pub fn named_heuristic_decompress_main(mode: HeuristicMode) {
    let (input, output) = parse_paths();
    if let Err(error) = run_heuristic_decompress(mode, &input, &output) {
        exit_with_error(error);
    }
}

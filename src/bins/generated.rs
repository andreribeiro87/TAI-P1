use std::{
    env, fs, io,
    io::Cursor,
    path::{Path, PathBuf},
    process,
};

use arithmetic_coding::{Decoder, Encoder};
use bitstream_io::{BigEndian, BitReader, BitWrite, BitWriter};

use crate::{
    header::{Header, MAGIC_PARALLEL},
    heuristic::{HeuristicMode, infer_model_by_file},
    mmap::mmap_read,
    model::{CompressModel, ModelKind},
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
    eprintln!("usage: {program} <input> <output>");
    process::exit(2);
}

fn exit_with_error(error: io::Error) -> ! {
    eprintln!("error: {error}");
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
    let (model, freq_opt) = M::build_for_compress(encode_data);
    let header = match freq_opt {
        Some(freq) => {
            Header::new_with_freq(model_kind, original_size, freq, transformation_records)
        }
        None => Header::new_adaptive(model_kind, original_size, transformation_records),
    };

    let mut bitwriter = BitWriter::endian(Vec::new(), BigEndian);
    let mut encoder = Encoder::new(model, &mut bitwriter);
    for &byte in encode_data {
        encoder
            .encode(Some(&byte))
            .expect("in-memory arithmetic encode should never fail");
    }
    encoder
        .encode(None)
        .expect("in-memory arithmetic encode should never fail");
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

fn decompress_from_header<M: CompressModel>(
    header: Header,
    cursor: Cursor<&[u8]>,
) -> io::Result<Vec<u8>> {
    let freq_opt = if header.model_kind.has_freq_table() {
        Some(header.frequency_table()?)
    } else {
        None
    };
    let model = M::build_from_header(freq_opt.as_ref());
    let bitreader = BitReader::endian(cursor, BigEndian);
    let mut decoder = Decoder::new(model, bitreader)
        .map_err(|error| invalid_data(format!("failed to create decoder: {error}")))?;

    let mut decoded = Vec::with_capacity(header.original_size as usize);
    for result in decoder.decode_all() {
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
    let resolved = infer_model_by_file(&input_string, mode);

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
    let (header, cursor) = read_header(&data)?;

    let decompressed = match (mode, header.model_kind) {
        (HeuristicMode::Fast, ModelKind::GlibcRandByte)
        | (HeuristicMode::NormalFast, ModelKind::GlibcRandByte)
        | (HeuristicMode::NormalAccurate, ModelKind::GlibcRandByte)
        | (HeuristicMode::Accurate, ModelKind::GlibcRandByte) => {
            decompress_from_header::<GlibcRandByteModel>(header, cursor)?
        }
        (HeuristicMode::Fast, ModelKind::Order0) => {
            decompress_from_header::<Order0Model>(header, cursor)?
        }
        (HeuristicMode::NormalFast, ModelKind::FenwickOrder0) => {
            decompress_from_header::<FenwickOrder0Model>(header, cursor)?
        }
        (HeuristicMode::Fast, ModelKind::FenwickOrder1)
        | (HeuristicMode::NormalFast, ModelKind::FenwickOrder1)
        | (HeuristicMode::NormalAccurate, ModelKind::FenwickOrder1)
        | (HeuristicMode::Accurate, ModelKind::FenwickOrder1) => {
            decompress_from_header::<FenwickOrder1Model>(header, cursor)?
        }
        (HeuristicMode::NormalFast, ModelKind::FenwickOrder2)
        | (HeuristicMode::NormalAccurate, ModelKind::FenwickOrder2)
        | (HeuristicMode::Accurate, ModelKind::FenwickOrder2) => {
            decompress_from_header::<FenwickOrder2Model>(header, cursor)?
        }
        (HeuristicMode::NormalAccurate, ModelKind::PpmLite)
        | (HeuristicMode::Accurate, ModelKind::PpmLite) => {
            decompress_from_header::<PpmModel>(header, cursor)?
        }
        (HeuristicMode::NormalAccurate, ModelKind::PpmZ)
        | (HeuristicMode::Accurate, ModelKind::PpmZ) => {
            decompress_from_header::<PpmzModel>(header, cursor)?
        }
        (HeuristicMode::Accurate, ModelKind::PpmD) => {
            decompress_from_header::<PpmdModel>(header, cursor)?
        }
        (_, unsupported) => {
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

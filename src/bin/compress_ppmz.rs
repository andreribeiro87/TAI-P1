//! Compress a file using the **PPMZ** model (PPM C with SEE).
//!
//! Usage: `compress_ppmz <in_file> <out_file>`

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "compress_ppmz",
    about = "Compress a file using the PPMZ (PPM C with SEE) model."
)]
struct Args {
    /// Path to the input file to compress.
    input: PathBuf,
    /// Path to write the compressed output.
    output: PathBuf,
}

fn main() {
    let args = Args::parse();
    tai_p1::bins::run_compress(tai_p1::model::ModelKind::PpmZ, args.input, args.output);
}

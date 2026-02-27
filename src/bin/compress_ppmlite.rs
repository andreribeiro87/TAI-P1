//! Compress a file using the **PPM-lite** model (blended orders 0–4).
//!
//! Usage: `compress_ppmlite <in_file> <out_file>`

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "compress_ppmlite",
    about = "Compress a file using the PPM-lite (blended orders 0-4) model."
)]
struct Args {
    /// Path to the input file to compress.
    input: PathBuf,
    /// Path to write the compressed output.
    output: PathBuf,
}

fn main() {
    let args = Args::parse();
    tai_p1::bins::run_compress(tai_p1::model::ModelKind::PpmLite, args.input, args.output);
}

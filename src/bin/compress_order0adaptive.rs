//! Compress a file using the **order-0 adaptive** model (uniform prior).
//!
//! Usage: `compress_order0adaptive <in_file> <out_file>`

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "compress_order0adaptive",
    about = "Compress a file using the order-0 adaptive (uniform prior) model."
)]
struct Args {
    /// Path to the input file to compress.
    input: PathBuf,
    /// Path to write the compressed output.
    output: PathBuf,
}

fn main() {
    let args = Args::parse();
    tai_p1::bins::run_compress(
        tai_p1::model::ModelKind::Order0Adaptive,
        args.input,
        args.output,
    );
}

//! Compress a file using the **order-3 adaptive Markov (lazy)** model.
//!
//! Usage: `compress_order3 <in_file> <out_file>`

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "compress_order3",
    about = "Compress a file using the order-3 (adaptive Markov, lazy) model."
)]
struct Args {
    /// Path to the input file to compress.
    input: PathBuf,
    /// Path to write the compressed output.
    output: PathBuf,
}

fn main() {
    let args = Args::parse();
    tai_p1::bins::run_compress(tai_p1::model::ModelKind::Order3, args.input, args.output);
}

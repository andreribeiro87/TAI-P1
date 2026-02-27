//! Compress a file using the **order-2 adaptive Markov** model.
//!
//! Usage: `compress_order2 <in_file> <out_file>`

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "compress_order2",
    about = "Compress a file using the order-2 (adaptive Markov) model."
)]
struct Args {
    /// Path to the input file to compress.
    input: PathBuf,
    /// Path to write the compressed output.
    output: PathBuf,
}

fn main() {
    let args = Args::parse();
    tai_p1::bins::run_compress(tai_p1::model::ModelKind::Order2, args.input, args.output);
}

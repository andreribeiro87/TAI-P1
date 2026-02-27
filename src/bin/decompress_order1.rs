//! Decompress a file that was compressed with the **order-1** model.
//!
//! The model is embedded in the compressed-file header and is reconstructed
//! automatically; no `--model` flag is required.
//!
//! Usage: `decompress_order1 <in_file> <out_file>`

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "decompress_order1",
    about = "Decompress a file produced by compress_order1."
)]
struct Args {
    /// Path to the compressed input file.
    input: PathBuf,
    /// Path to write the decompressed output.
    output: PathBuf,
}

fn main() {
    let args = Args::parse();
    tai_p1::bins::run_decompress(args.input, args.output);
}

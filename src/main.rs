use std::{fs, path::PathBuf, time::Instant};

use clap::{Parser, Subcommand};

use tai_p1::{compress::compress, decompress::decompress};

#[derive(Parser)]
#[command(
    name = "tai-p1",
    version,
    about = "Lossless arithmetic compressor (order-0 model)"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
// Os comentarios fazem a CLI por isso nao remover
#[derive(Subcommand)]
enum Command {
    /// Compress a file using the order-0 arithmetic coder.
    Compress {
        /// Path to the input file.
        #[arg(short, long)]
        input: PathBuf,
        /// Path to write the compressed output.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Decompress a file produced by the `compress` subcommand.
    Decompress {
        /// Path to the compressed input file.
        #[arg(short, long)]
        input: PathBuf,
        /// Path to write the decompressed output.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Run benchmarks on all files in the `data/` directory.
    Benchmark,
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Command::Compress { input, output } => {
            let data = fs::read(&input).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", input.display());
                std::process::exit(1);
            });

            let t0 = Instant::now();
            let compressed = compress(&data).unwrap_or_else(|e| {
                eprintln!("error: compression failed: {e}");
                std::process::exit(1);
            });
            let elapsed = t0.elapsed();

            fs::write(&output, &compressed).unwrap_or_else(|e| {
                eprintln!("error: cannot write {}: {e}", output.display());
                std::process::exit(1);
            });

            let ratio = data.len() as f64 / compressed.len() as f64;
            println!(
                "compressed  {} → {}  ({:.3} MB → {:.3} MB, ratio {ratio:.3}, {elapsed:.3?})",
                input.display(),
                output.display(),
                data.len() as f64 / 1_048_576.0,
                compressed.len() as f64 / 1_048_576.0,
            );
        }

        Command::Decompress { input, output } => {
            let data = fs::read(&input).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", input.display());
                std::process::exit(1);
            });

            let t0 = Instant::now();
            let decompressed = decompress(&data).unwrap_or_else(|e| {
                eprintln!("error: decompression failed: {e}");
                std::process::exit(1);
            });
            let elapsed = t0.elapsed();

            fs::write(&output, &decompressed).unwrap_or_else(|e| {
                eprintln!("error: cannot write {}: {e}", output.display());
                std::process::exit(1);
            });

            println!(
                "decompressed {} → {}  ({:.3} MB, {elapsed:.3?})",
                input.display(),
                output.display(),
                decompressed.len() as f64 / 1_048_576.0,
            );
        }

        Command::Benchmark => {
            use tai_p1::benchmark::benchmark::{generate_plots, run_benchmarks, write_csv};
            println!("=== Arithmetic-Coding Benchmark ===\n");
            let results = run_benchmarks();
            write_csv(&results, "results.csv");
            generate_plots(&results, "plots");
            println!("\nDone.");
        }
    }
}

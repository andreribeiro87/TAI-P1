use std::{fs, path::PathBuf, time::Instant};

use clap::{Parser, Subcommand, ValueEnum};

use tai_p1::{compress::compress, decompress::decompress, model::ModelKind};

/// CLI representation of the available probability models.
///
/// This thin enum mirrors [`ModelKind`] but derives [`ValueEnum`] so that
/// `clap` can parse it from `--model order1` style arguments.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliModel {
    /// Static order-0 histogram (two-pass, ≈ 0 extra RAM).
    Order0,
    /// Adaptive order-0 with uniform prior (single-pass, ≈ 2 KB RAM).
    Order0Adaptive,
    /// Adaptive order-1 Markov / bigram context (≈ 130 KB RAM).
    Order1,
    /// Adaptive order-2 Markov / trigram context (≈ 33 MB RAM).
    Order2,
    /// Adaptive order-3 Markov / 4-gram context (≤ 1 GB RAM, lazy table).
    Order3,
    /// PPM-lite with blended orders 0–4 (≤ 1 GB RAM, lazy tables).
    PpmLite,
    /// PPMZ: PPM C with full exclusion and SEE (≤ 1 GB RAM, lazy tables).
    PpmZ,
}

impl From<CliModel> for ModelKind {
    fn from(m: CliModel) -> Self {
        match m {
            CliModel::Order0 => ModelKind::Order0,
            CliModel::Order0Adaptive => ModelKind::Order0Adaptive,
            CliModel::Order1 => ModelKind::Order1,
            CliModel::Order2 => ModelKind::Order2,
            CliModel::Order3 => ModelKind::Order3,
            CliModel::PpmLite => ModelKind::PpmLite,
            CliModel::PpmZ => ModelKind::PpmZ,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "tai-p1",
    version,
    about = "Lossless arithmetic compressor/decompressor with selectable model"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

// Os comentarios fazem a CLI por isso nao remover
#[derive(Subcommand)]
enum Command {
    /// Compress a file using the arithmetic coder with the selected model.
    Compress {
        /// Path to the input file.
        #[arg(short, long)]
        input: PathBuf,
        /// Path to write the compressed output.
        #[arg(short, long)]
        output: PathBuf,
        /// Probability model to use for compression.
        ///
        /// The model is recorded in the compressed-file header; no `--model`
        /// flag is needed when decompressing.
        #[arg(short, long, default_value = "order1")]
        model: CliModel,
    },
    /// Decompress a file produced by the `compress` subcommand.
    ///
    /// The model is read from the compressed-file header automatically.
    Decompress {
        /// Path to the compressed input file.
        #[arg(short, long)]
        input: PathBuf,
        /// Path to write the decompressed output.
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Run every available model against a set of data files, save the metrics
    /// to a CSV file, and generate grouped-bar PNG charts.
    ///
    /// By default all four models (order-0 … order-3) are benchmarked against
    /// the files `A`–`H` found in `data/`.  All defaults can be overridden
    /// with the flags below.
    Benchmark {
        /// Directory that contains the data files to benchmark against.
        #[arg(long, default_value = "data")]
        data_dir: String,

        /// Path for the output CSV file with all metrics.
        #[arg(long, default_value = "results.csv")]
        output: String,

        /// Directory where the PNG plots are written.
        #[arg(long, default_value = "plots")]
        plots_dir: String,

        /// Models to include.  Repeat the flag to select multiple models.
        /// Omit entirely to run all four models.
        ///
        /// Example: `--model order1 --model order2`
        #[arg(long = "model", value_name = "MODEL")]
        models: Vec<CliModel>,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Command::Compress {
            input,
            output,
            model,
        } => {
            let data = fs::read(&input).unwrap_or_else(|e| {
                eprintln!("error: cannot read {}: {e}", input.display());
                std::process::exit(1);
            });

            let kind = ModelKind::from(model);
            println!("model: {}", kind.label());

            let t0 = Instant::now();
            let compressed = compress(&data, kind).unwrap_or_else(|e| {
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

        Command::Benchmark {
            data_dir,
            output,
            plots_dir,
            models,
        } => {
            use tai_p1::benchmark::benchmark::{generate_plots, run_benchmarks, write_csv};

            println!("=== Arithmetic-Coding Benchmark ===\n");

            let model_kinds: Vec<ModelKind> = models.into_iter().map(ModelKind::from).collect();

            let results = run_benchmarks(&data_dir, &model_kinds, &[]);
            write_csv(&results, &output);
            generate_plots(&results, &plots_dir);
            println!("\nDone.");
        }
    }
}

mod execute;
mod pipeline;
mod plan;
mod types;

use clap::Parser;

pub use types::{Cli, Command};

pub fn run() {
    let cli = Cli::parse();

    match cli.command {
        Command::Compress {
            input,
            output,
            model,
            block_size,
            transforms,
            image_native,
            image_native_guard,
        } => execute::execute_compress(
            input, output, model, block_size, transforms, image_native, image_native_guard,
        ),

        Command::Decompress { input, output } => execute::execute_decompress(input, output),

        Command::Benchmark {
            data_dir,
            output,
            plots_dir,
            models,
            from_csv,
            external,
            smart,
        } => execute::execute_benchmark(
            data_dir, output, plots_dir, models, from_csv, external, smart,
        ),

        Command::Lcg { lcg } => execute::execute_lcg(lcg),
    }
}

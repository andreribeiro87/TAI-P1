//! Benchmark harness: run every model against every data file, record
//! compression metrics, persist them to CSV, and render PNG charts.
//!
//! ## Entry points
//!
//! | Function                      | Purpose                                                  |
//! |-------------------------------|----------------------------------------------------------|
//! | [`run_benchmarks`]            | Compress + decompress every (model × file) pair          |
//! | [`run_external_benchmarks`]   | Benchmark system tools (gzip, zstd, xz, lzma, bzip2)    |
//! | [`write_csv`]                 | Serialise results to a CSV file (overwrites)             |
//! | [`append_csv`]                | Append results to an existing CSV file (or create it)    |
//! | [`read_csv`]                  | Load previously written results from a CSV file          |
//! | [`generate_plots`]            | Render combined bar+line PNGs and aggregate-stats PNG    |
//! | [`compute_aggregate_stats`]   | Compute per-model statistics (median, mean, σ, …)        |
//! | [`print_aggregate_stats`]     | Print a formatted aggregate-stats table to stdout        |
//! | [`write_aggregate_stats_csv`] | Save aggregate stats to a CSV file                       |

mod constants;
mod csv;
mod external;
mod helpers;
mod plot_scatter;
mod plots;
mod run;
mod stats;
mod types;

pub use constants::{ALL_MODELS, DEFAULT_FILES, PALETTE};
pub use csv::{append_csv, read_csv, write_csv};
pub use external::run_external_benchmarks;
pub use plots::generate_plots;
pub use run::run_benchmarks;
pub use stats::{compute_aggregate_stats, print_aggregate_stats, write_aggregate_stats_csv};
pub use types::{BenchmarkResult, ModelStats};

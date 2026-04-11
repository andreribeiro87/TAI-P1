use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

use tai_p1::model::ModelKind;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum CliModelKind {
    Order0,
    Order1,
    Order2,
    Order3,
    Order0Adaptive,
    PpmLite,
    PpmZ,
    FenwickOrder0,
    FenwickOrder1,
    FenwickOrder2,
    PpmD,
    PpmStar,
    Lz77,
    Lz78,
    Depleting,
    CMix,
    FxCmix,
    HyperMega,
    Lookahead,
    GlibcRandByte,
    HeuristicFast,
    HeuristicNormalFast,
    HeuristicNormalAccurate,
    HeuristicAccurate,
}

impl From<CliModelKind> for ModelKind {
    fn from(value: CliModelKind) -> Self {
        match value {
            CliModelKind::Order0 => ModelKind::Order0,
            CliModelKind::Order1 => ModelKind::Order1,
            CliModelKind::Order2 => ModelKind::Order2,
            CliModelKind::Order3 => ModelKind::Order3,
            CliModelKind::Order0Adaptive => ModelKind::Order0Adaptive,
            CliModelKind::PpmLite => ModelKind::PpmLite,
            CliModelKind::PpmZ => ModelKind::PpmZ,
            CliModelKind::FenwickOrder0 => ModelKind::FenwickOrder0,
            CliModelKind::FenwickOrder1 => ModelKind::FenwickOrder1,
            CliModelKind::FenwickOrder2 => ModelKind::FenwickOrder2,
            CliModelKind::PpmD => ModelKind::PpmD,
            CliModelKind::PpmStar => ModelKind::PpmStar,
            CliModelKind::Lz77 => ModelKind::Lz77,
            CliModelKind::Lz78 => ModelKind::Lz78,
            CliModelKind::Depleting => ModelKind::Depleting,
            CliModelKind::CMix => ModelKind::CMix,
            CliModelKind::FxCmix => ModelKind::FxCmix,
            CliModelKind::HyperMega => ModelKind::HyperMega,
            CliModelKind::Lookahead => ModelKind::Lookahead,
            CliModelKind::GlibcRandByte => ModelKind::GlibcRandByte,
            CliModelKind::HeuristicFast => ModelKind::HeuristicFast,
            CliModelKind::HeuristicNormalFast => ModelKind::HeuristicNormalFast,
            CliModelKind::HeuristicNormalAccurate => ModelKind::HeuristicNormalAccurate,
            CliModelKind::HeuristicAccurate => ModelKind::HeuristicAccurate,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "tai-p1",
    version,
    about = "Lossless arithmetic compressor/decompressor with selectable model"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum CliTransform {
    /// Let the trained reorder model select transforms automatically.
    Auto,
    BcjX86,
    BwtM03,
    Mtf,
    Wfc,
    Rle,
    Delta1,
    Delta2,
    DeltaXor,
    Repair,
    ColorYcocg,
    ImageNativeStill,
    RowPredictor,
    BytePlane,
    StereoMidSide,
    Wavelet53,
    Identity,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum ImageNativeGuard {
    /// Warn and fall back to the normal byte-exact compressor when image-native loses.
    Warn,
    /// Abort instead of producing an archive when image-native loses to byte-exact compression.
    Refuse,
}

pub struct PlannedCompression {
    pub model: ModelKind,
    pub shortlist_label: Option<(&'static str, Vec<ModelKind>)>,
    pub chain: Vec<Box<dyn tai_p1::transformation::Transformation>>,
    pub transform_names: Vec<String>,
    pub estimated_archive_len: Option<usize>,
}

// Os comentarios fazem a CLI por isso nao remover
#[derive(Subcommand)]
pub enum Command {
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
        #[arg(short, long)]
        model: Option<CliModelKind>,
        /// Block size in bytes for parallel block-based compression.
        ///
        /// When specified, the input is split into blocks of this size and
        /// each block is compressed independently using rayon.  Improves
        /// wall-clock time on multi-core systems at a small cost to
        /// compression ratio (each block starts with a fresh model).
        #[arg(long, value_name = "BYTES")]
        block_size: Option<usize>,
        /// Preprocessing pipeline applied before arithmetic coding, in order.
        /// Repeat the flag to chain stages (e.g. `--transform bwt-m03 --transform bwt-m03`).
        /// When omitted, defaults to a single `bwt-m03` step.
        #[arg(long = "transform", value_enum, action = clap::ArgAction::Append)]
        transforms: Vec<CliTransform>,
        /// Decode supported still-image files to raw pixels before transform selection.
        /// The archive decompresses to a canonical PNG with the same decoded pixels,
        /// not necessarily the original container bytes.
        #[arg(long, default_value_t = false)]
        image_native: bool,
        /// What to do if the best image-native candidate is still worse than byte-exact compression.
        /// `warn` falls back to normal byte-exact compression, while `refuse` exits with an error.
        #[arg(long, value_enum, default_value_t = ImageNativeGuard::Warn)]
        image_native_guard: ImageNativeGuard,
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
    /// to a CSV file, and generate grouped-bar+line PNG charts.
    ///
    /// By default all models are benchmarked against the files `A`–`H` found
    /// in `data/`.  All defaults can be overridden with the flags below.
    Benchmark {
        /// Directory that contains the data files to benchmark against.
        #[arg(long, default_value = "data")]
        data_dir: String,
        /// Path for the output CSV file with all metrics.
        #[arg(long, default_value = "results/latest/results.csv")]
        output: String,
        /// Directory where the PNG plots are written.
        #[arg(long, default_value = "results/latest")]
        plots_dir: String,
        /// Models to include.  Repeat the flag to select multiple models.
        /// Omit entirely to run all built-in models.
        #[arg(long = "model", value_name = "MODEL")]
        models: Vec<CliModelKind>,
        /// Skip running built-in benchmarks and instead read results directly
        /// from the given CSV file.  The CSV must have been produced by a
        /// previous benchmark run.  Plots and aggregate stats are generated
        /// from the loaded data.
        #[arg(long, value_name = "CSV")]
        from_csv: Option<String>,
        /// After built-in benchmarks (or CSV load), also run external
        /// compressors (gzip -1/-9, bzip2 -1/-9, xz -1/-6/-9,
        /// zstd -1/-9/-19, lzma -1/-9) against the same data files.
        #[arg(long, default_value_t = false)]
        external: bool,
        /// Smart incremental mode: read the existing output CSV, detect which
        /// models have already been benchmarked, run only the missing ones,
        /// append the new rows, and regenerate the plots.
        #[arg(long, default_value_t = false)]
        smart: bool,
    },
    /// Two-bit LCG `x <- ((a*x+b) % m) % 4` and brute-force parameter recovery.
    Lcg {
        #[command(subcommand)]
        lcg: LcgCommand,
    },
}

#[derive(Subcommand)]
pub enum LcgCommand {
    /// Write `count` outputs (each in `0..=3`) packed two bits per byte (four values per byte, little-endian within each byte).
    Gen {
        #[arg(long)]
        seed: u32,
        #[arg(long)]
        idx: u8,
        #[arg(short = 'n', long, default_value_t = 16)]
        count: usize,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Analyze a raw byte stream for the glibc-style lagged-byte recurrence.
    Break {
        /// Raw byte stream to analyze.
        #[arg(short, long)]
        input: PathBuf,
    },
}

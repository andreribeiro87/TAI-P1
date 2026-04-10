/// One row of benchmark output: metrics for a single (model, file) pair.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    /// Human-readable model name (e.g. `"order-1"`).
    pub model: String,
    /// Name of the data file (e.g. `"A"`).
    pub file: String,
    /// Original file size in bytes.
    pub original_bytes: u64,
    /// Compressed size in bytes.
    pub compressed_bytes: u64,
    /// Compression ratio: `original / compressed`.  Higher is better.
    pub ratio: f64,
    /// Compressed bits per original byte.  Lower is better.
    pub bits_per_byte: f64,
    /// Wall-clock compression time in seconds.
    pub compress_secs: f64,
    /// Wall-clock decompression time in seconds.
    pub decompress_secs: f64,
    /// `true` iff the decompressed output equals the original.
    pub lossless: bool,
    /// Transforms selected by the learned reorder model.
    pub transforms: String,
}

/// Per-model aggregate statistics computed across all benchmark files.
#[derive(Debug, Clone)]
pub struct ModelStats {
    /// Model name.
    pub model: String,
    /// Number of files benchmarked.
    pub count: usize,
    /// Median compression ratio.
    pub median_ratio: f64,
    /// Arithmetic mean compression ratio.
    pub mean_ratio: f64,
    /// File-size-weighted mean compression ratio.
    pub weighted_mean_ratio: f64,
    /// Standard deviation of compression ratio.
    pub std_ratio: f64,
    /// Median bits per byte.
    pub median_bpb: f64,
    /// Arithmetic mean bits per byte.
    pub mean_bpb: f64,
    /// File-size-weighted mean bits per byte.
    pub weighted_mean_bpb: f64,
    /// Standard deviation of bits per byte.
    pub std_bpb: f64,
    /// Median compression time (seconds).
    pub median_comp_secs: f64,
    /// Mean compression time (seconds).
    pub mean_comp_secs: f64,
    /// Median decompression time (seconds).
    pub median_decomp_secs: f64,
    /// Mean decompression time (seconds).
    pub mean_decomp_secs: f64,
    /// Median total time (comp + decomp).
    pub median_total_secs: f64,
    /// Mean total time (comp + decomp).
    pub mean_total_secs: f64,
    /// Fraction of files for which lossless=true.
    pub lossless_rate: f64,
}

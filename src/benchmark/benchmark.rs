//! Benchmark harness: run every model against every data file, record
//! compression metrics, persist them to CSV, and render PNG charts.
//!
//! ## Entry points
//!
//! | Function                    | Purpose                                                  |
//! |-----------------------------|----------------------------------------------------------|
//! | [`run_benchmarks`]          | Compress + decompress every (model × file) pair          |
//! | [`run_external_benchmarks`] | Benchmark system tools (gzip, zstd, xz, lzma, bzip2)    |
//! | [`write_csv`]               | Serialise results to a CSV file (overwrites)             |
//! | [`append_csv`]              | Append results to an existing CSV file (or create it)    |
//! | [`read_csv`]                | Load previously written results from a CSV file          |
//! | [`generate_plots`]          | Render combined bar+line PNGs and aggregate-stats PNG    |
//! | [`compute_aggregate_stats`] | Compute per-model statistics (median, mean, σ, …)        |
//! | [`print_aggregate_stats`]   | Print a formatted aggregate-stats table to stdout        |
//! | [`write_aggregate_stats_csv`] | Save aggregate stats to a CSV file                     |
//!
//! ## Metrics recorded
//!
//! | Field            | Description                                        |
//! |------------------|----------------------------------------------------|
//! | `ratio`          | original / compressed (higher = better)            |
//! | `bits_per_byte`  | compressed bits per original byte (lower = better) |
//! | `compress_secs`  | wall-clock compression time in seconds             |
//! | `decompress_secs`| wall-clock decompression time in seconds           |
//! | `lossless`       | whether recovered bytes equal the original         |

use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};
use rayon::prelude::*;

use crate::{
    compress::compress,
    decompress::decompress,
    heuristic::{HeuristicMode, InferredCompressionPlan, infer_compression_plan},
    mmap::mmap_read,
    model::ModelKind,
    transformation::learned_reorder::{TransformPolicy, select_transformations},
};

// ── Constants ─────────────────────────────────────────────────────────────────

/// All models that the benchmark exercises.
pub const ALL_MODELS: &[(ModelKind, &str)] = &[
    (ModelKind::HeuristicFast, "heuristic-fast"),
    (ModelKind::HeuristicNormalFast, "heuristic-normal-fast"),
    (
        ModelKind::HeuristicNormalAccurate,
        "heuristic-normal-accurate",
    ),
    (ModelKind::HeuristicAccurate, "heuristic-accurate"),
    (ModelKind::GlibcRandByte, "glibc-rand-byte"),
    (ModelKind::Order0, "order-0"),
    (ModelKind::Order0Adaptive, "order-0-adaptive"),
    (ModelKind::Order1, "order-1"),
    (ModelKind::Order2, "order-2"),
    (ModelKind::Order3, "order-3"),
    (ModelKind::PpmLite, "ppm-lite"),
    (ModelKind::PpmZ, "ppm-z"),
    (ModelKind::FenwickOrder0, "fenwick-order-0"),
    (ModelKind::FenwickOrder1, "fenwick-order-1"),
    (ModelKind::FenwickOrder2, "fenwick-order-2"),
    (ModelKind::PpmD, "ppm-d"),
    (ModelKind::PpmStar, "ppm-star"),
    (ModelKind::Lz77, "lz77"),
    (ModelKind::Lz78, "lz78"),
    // (ModelKind::Lstm, "lstm"),
    (ModelKind::CMix, "cmix"),
    (ModelKind::FxCmix, "fxcmix"),
];

/// File names (relative to `data_dir`) that the benchmark targets.
const DEFAULT_FILES: &[&str] = &["A", "B", "C", "D", "E", "F", "G", "H"];

/// Colour palette — one entry per model, in the same order as [`ALL_MODELS`].
const PALETTE: &[RGBColor] = &[
    RGBColor(70, 130, 180),  // steel-blue   – order-0
    RGBColor(255, 165, 0),   // orange       – order-0-adaptive
    RGBColor(60, 179, 113),  // sea-green    – order-1
    RGBColor(220, 20, 60),   // crimson      – order-2
    RGBColor(148, 103, 189), // purple       – order-3
    RGBColor(23, 190, 207),  // teal         – ppm-lite
    RGBColor(214, 39, 40),   // red          – ppm-z
    RGBColor(128, 0, 128),   // purple       – fenwick-order-0
    RGBColor(255, 0, 255),   // magenta      – fenwick-order-1
    RGBColor(255, 105, 180), // hot-pink      – fenwick-order-2
    RGBColor(128, 128, 0),   // olive        – ppm-d
    RGBColor(0, 128, 128),   // teal         – ppm-star
    RGBColor(34, 139, 34),   // forest-green – lz77
    RGBColor(255, 69, 0),    // orange-red   – lz78
    RGBColor(100, 149, 237), // cornflower   – lstm
    RGBColor(0, 200, 100),   // spring-green – cmix
    RGBColor(255, 215, 0),   // gold         – fxcmix
];

// ── Public data type ──────────────────────────────────────────────────────────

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
    /// Transforms selected by the learned reorder model (e.g. `"Bwt → Mtf → Rle"`).
    pub transforms: String,
}

// ── run_benchmarks ────────────────────────────────────────────────────────────

/// Runs all enabled models against every file in `data_dir` and returns the
/// collected metrics.
///
/// * If `models` is empty, all four built-in models are used ([`ALL_MODELS`]).
/// * If `files` is empty, [`DEFAULT_FILES`] (`A`–`H`) is used.
/// * Files missing from `data_dir` emit a warning and are skipped.
///
/// # Example
///
/// ```no_run
/// use tai_p1::benchmark::benchmark::run_benchmarks;
/// let results = run_benchmarks("data", &[], &[]);
/// ```
pub fn run_benchmarks(
    data_dir: &str,
    models: &[ModelKind],
    files: &[&str],
) -> Vec<BenchmarkResult> {
    let model_list: Vec<(ModelKind, &'static str)> = if models.is_empty() {
        ALL_MODELS.to_vec()
    } else {
        models
            .iter()
            .filter_map(|&k| ALL_MODELS.iter().find(|&&(mk, _)| mk == k).copied())
            .collect()
    };

    // try to get the file list of the data-dir if not provided, but fall back to the default if we can't read it

    let dir_files = match fs::read_dir(data_dir) {
        Ok(entries) => entries
            .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
            .collect::<Vec<String>>(),
        Err(e) => {
            eprintln!("warning: cannot read data directory '{}': {e}", data_dir);
            Vec::new()
        }
    };

    let file_list: Vec<&str> = if files.is_empty() {
        if !dir_files.is_empty() {
            dir_files.iter().map(|s| s.as_str()).collect()
        } else {
            DEFAULT_FILES.to_vec()
        }
    } else {
        files.to_vec()
    };

    let base = Path::new(data_dir);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();

    let results = pool.install(|| {
        let results_iter = model_list.par_iter().map(|(kind, model_name)| {
            let mut results = Vec::new();
            for &file_name in &file_list {
                let path: PathBuf = base.join(file_name);

                if !path.exists() {
                    eprintln!("warning: '{}' not found, skipping", path.display());
                    continue;
                }

                let plan = match model_name {
                    &"heuristic-fast"
                    | &"heuristic-normal-fast"
                    | &"heuristic-normal-accurate"
                    | &"heuristic-accurate" => infer_compression_plan(
                        path.to_str().unwrap(),
                        HeuristicMode::from_str(model_name),
                    ),
                    _ => InferredCompressionPlan {
                        model: *kind,
                        transform_actions: None,
                        shortlist: vec![*kind],
                        used_empirical_selector: false,
                    },
                };
                let kind2 = plan.model;

                print!("  {model_name:8} × {file_name} … ");

                let data = match mmap_read(&path) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("cannot read: {e}");
                        continue;
                    }
                };

                let original_bytes = data.len() as u64;

                let t0 = Instant::now();
                let (chain, transforms_str) = if let Some(actions) = &plan.transform_actions {
                    let transforms_str = if actions.is_empty() {
                        "Identity".to_string()
                    } else {
                        actions
                            .iter()
                            .map(|action| format!("{action:?}"))
                            .collect::<Vec<_>>()
                            .join(" → ")
                    };
                    (
                        TransformPolicy::new(actions.clone()).to_transformations(),
                        transforms_str,
                    )
                } else if kind2.prefers_identity_transform() {
                    (
                        Vec::<Box<dyn crate::transformation::Transformation>>::new(),
                        "Identity".to_string(),
                    )
                } else {
                    let actions = select_transformations(&data);
                    let policy = TransformPolicy::new(actions);
                    let transforms_str = policy
                        .actions
                        .iter()
                        .map(|a| format!("{a:?}"))
                        .collect::<Vec<_>>()
                        .join(" → ");
                    (policy.to_transformations(), transforms_str)
                };
                let transform_refs: Vec<&dyn crate::transformation::Transformation> =
                    chain.iter().map(|b| b.as_ref()).collect();
                let compressed = match compress(&data, kind2, &transform_refs) {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("compression error: {e}");
                        continue;
                    }
                };
                let compress_secs = t0.elapsed().as_secs_f64();

                let compressed_bytes = compressed.len() as u64;
                let ratio = original_bytes as f64 / compressed_bytes as f64;
                let bits_per_byte = (compressed_bytes as f64 * 8.0) / original_bytes as f64;

                let t0 = Instant::now();
                let recovered = match decompress(&compressed) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("decompression error: {e}");
                        continue;
                    }
                };
                let decompress_secs = t0.elapsed().as_secs_f64();

                let lossless = recovered[..] == data[..];
                if !lossless {
                    eprintln!("ERROR: lossless check FAILED for {model_name} × {file_name}!");
                }

                println!(
                    "ratio={ratio:.3}  bpb={bits_per_byte:.3}  \
                 c={compress_secs:.3}s  d={decompress_secs:.3}s  lossless={lossless}  \
                 transforms=[{transforms_str}]"
                );

                results.push(BenchmarkResult {
                    model: model_name.to_string(),
                    file: file_name.to_string(),
                    original_bytes,
                    compressed_bytes,
                    ratio,
                    bits_per_byte,
                    compress_secs,
                    decompress_secs,
                    lossless,
                    transforms: transforms_str,
                });
            }
            results
        });
        results_iter.flatten().collect()
    });
    results
}

// ── write_csv ─────────────────────────────────────────────────────────────────

/// Serialises benchmark results to a CSV file at `path`.
///
/// Columns: `Model, File, Original (MB), Compressed (MB), Ratio, bits/byte,
/// t_comp (s), t_decomp (s), t_total (s), Lossless`
pub fn write_csv(results: &[BenchmarkResult], path: &str) {
    let mut out = String::from(
        "Model,File,Original (MB),Compressed (MB),Ratio,bits/byte,\
         t_comp (s),t_decomp (s),t_total (s),Lossless,Transforms\n",
    );
    for r in results {
        out.push_str(&format!(
            "{},{},{:.4},{:.4},{:.4},{:.4},{:.6},{:.6},{:.6},{},\"{}\"\n",
            r.model,
            r.file,
            r.original_bytes as f64 / 1_048_576.0,
            r.compressed_bytes as f64 / 1_048_576.0,
            r.ratio,
            r.bits_per_byte,
            r.compress_secs,
            r.decompress_secs,
            r.compress_secs + r.decompress_secs,
            r.lossless,
            r.transforms,
        ));
    }
    fs::write(path, &out)
        .unwrap_or_else(|e| eprintln!("warning: cannot write CSV to '{path}': {e}"));
    println!("Results saved → {path}");
}

// ── append_csv ────────────────────────────────────────────────────────────────

/// Appends rows to an existing CSV file (or creates it if absent).
///
/// The header is written only when the file does not yet exist or is empty.
pub fn append_csv(results: &[BenchmarkResult], path: &str) {
    let needs_header =
        !Path::new(path).exists() || fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);

    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap_or_else(|e| panic!("cannot open '{path}' for appending: {e}"));

    if needs_header {
        writeln!(
            file,
            "Model,File,Original (MB),Compressed (MB),Ratio,bits/byte,\
             t_comp (s),t_decomp (s),t_total (s),Lossless,Transforms"
        )
        .ok();
    }

    for r in results {
        writeln!(
            file,
            "{},{},{:.4},{:.4},{:.4},{:.4},{:.6},{:.6},{:.6},{},\"{}\"",
            r.model,
            r.file,
            r.original_bytes as f64 / 1_048_576.0,
            r.compressed_bytes as f64 / 1_048_576.0,
            r.ratio,
            r.bits_per_byte,
            r.compress_secs,
            r.decompress_secs,
            r.compress_secs + r.decompress_secs,
            r.lossless,
            r.transforms,
        )
        .ok();
    }

    println!("Appended {} rows → {path}", results.len());
}

// ── read_csv ─────────────────────────────────────────────────────────────────

/// Reads a CSV file previously produced by [`write_csv`] / [`append_csv`] and
/// reconstructs a [`Vec<BenchmarkResult>`].
///
/// Lines that cannot be parsed are silently skipped.
pub fn read_csv(path: &str) -> Vec<BenchmarkResult> {
    let content =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read CSV '{path}': {e}"));

    let mut results = Vec::new();

    for line in content.lines().skip(1) {
        let cols: Vec<&str> = line.splitn(11, ',').collect();
        if cols.len() < 10 {
            continue;
        }
        let model = cols[0].to_string();
        let file = cols[1].to_string();
        let original_mb: f64 = cols[2].trim().parse().unwrap_or(0.0);
        let compressed_mb: f64 = cols[3].trim().parse().unwrap_or(0.0);
        let ratio: f64 = cols[4].trim().parse().unwrap_or(0.0);
        let bits_per_byte: f64 = cols[5].trim().parse().unwrap_or(0.0);
        let compress_secs: f64 = cols[6].trim().parse().unwrap_or(0.0);
        let decompress_secs: f64 = cols[7].trim().parse().unwrap_or(0.0);
        let lossless: bool = cols[9].trim().parse().unwrap_or(false);
        let transforms = if cols.len() >= 11 {
            cols[10].trim().trim_matches('"').to_string()
        } else {
            String::new()
        };

        results.push(BenchmarkResult {
            model,
            file,
            original_bytes: (original_mb * 1_048_576.0) as u64,
            compressed_bytes: (compressed_mb * 1_048_576.0) as u64,
            ratio,
            bits_per_byte,
            compress_secs,
            decompress_secs,
            lossless,
            transforms,
        });
    }

    println!("Loaded {} rows from {path}", results.len());
    results
}

// ── run_external_benchmarks ───────────────────────────────────────────────────

/// Describes one variant of an external compression tool.
struct ExternalVariant {
    /// Model label used in the CSV / plots (e.g. `"zstd-19"`).
    name: &'static str,
    /// Executable name (looked up via `PATH`).
    compress_bin: &'static str,
    /// Arguments passed to `compress_bin` **before** the input-file path.
    compress_args: &'static [&'static str],
    /// Executable used for decompression.
    decompress_bin: &'static str,
    /// Arguments passed to `decompress_bin` **before** the compressed-file path.
    decompress_args: &'static [&'static str],
}

/// All external tool variants that the benchmark exercises.
static EXTERNAL_VARIANTS: &[ExternalVariant] = &[
    ExternalVariant {
        name: "gzip-1",
        compress_bin: "gzip",
        compress_args: &["-c", "-1"],
        decompress_bin: "gzip",
        decompress_args: &["-d", "-c"],
    },
    ExternalVariant {
        name: "gzip-9",
        compress_bin: "gzip",
        compress_args: &["-c", "-9"],
        decompress_bin: "gzip",
        decompress_args: &["-d", "-c"],
    },
    ExternalVariant {
        name: "bzip2-1",
        compress_bin: "bzip2",
        compress_args: &["-c", "-1"],
        decompress_bin: "bzip2",
        decompress_args: &["-d", "-c"],
    },
    ExternalVariant {
        name: "bzip2-9",
        compress_bin: "bzip2",
        compress_args: &["-c", "-9"],
        decompress_bin: "bzip2",
        decompress_args: &["-d", "-c"],
    },
    ExternalVariant {
        name: "xz-1",
        compress_bin: "xz",
        compress_args: &["-c", "-1"],
        decompress_bin: "xz",
        decompress_args: &["-d", "-c"],
    },
    ExternalVariant {
        name: "xz-6",
        compress_bin: "xz",
        compress_args: &["-c", "-6"],
        decompress_bin: "xz",
        decompress_args: &["-d", "-c"],
    },
    ExternalVariant {
        name: "xz-9",
        compress_bin: "xz",
        compress_args: &["-c", "-9"],
        decompress_bin: "xz",
        decompress_args: &["-d", "-c"],
    },
    ExternalVariant {
        name: "zstd-1",
        compress_bin: "zstd",
        compress_args: &["-c", "-1"],
        decompress_bin: "zstd",
        decompress_args: &["-c", "-d"],
    },
    ExternalVariant {
        name: "zstd-9",
        compress_bin: "zstd",
        compress_args: &["-c", "-9"],
        decompress_bin: "zstd",
        decompress_args: &["-c", "-d"],
    },
    ExternalVariant {
        name: "zstd-19",
        compress_bin: "zstd",
        compress_args: &["-c", "-19"],
        decompress_bin: "zstd",
        decompress_args: &["-c", "-d"],
    },
    ExternalVariant {
        name: "lzma-1",
        compress_bin: "xz",
        compress_args: &["-c", "-1", "--format=lzma"],
        decompress_bin: "xz",
        decompress_args: &["-d", "-c", "--format=lzma"],
    },
    ExternalVariant {
        name: "lzma-9",
        compress_bin: "xz",
        compress_args: &["-c", "-9", "--format=lzma"],
        decompress_bin: "xz",
        decompress_args: &["-d", "-c", "--format=lzma"],
    },
];

/// Checks whether `bin` is reachable on `PATH`.
fn tool_available(bin: &str) -> bool {
    Command::new("which")
        .arg(bin)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Runs every [`EXTERNAL_VARIANTS`] against every file in `data_dir` and
/// returns [`BenchmarkResult`] rows ready to be appended to the CSV.
///
/// Tools that are not found on `PATH` are silently skipped.
pub fn run_external_benchmarks(data_dir: &str, files: &[&str]) -> Vec<BenchmarkResult> {
    let dir_files: Vec<String> = if files.is_empty() {
        match fs::read_dir(data_dir) {
            Ok(entries) => entries
                .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
                .collect(),
            Err(_) => DEFAULT_FILES.iter().map(|s| s.to_string()).collect(),
        }
    } else {
        files.iter().map(|s| s.to_string()).collect()
    };

    let tmp_dir = std::env::temp_dir().join(format!("bench_ext_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir).ok();

    let mut results = Vec::new();
    let base = Path::new(data_dir);

    for variant in EXTERNAL_VARIANTS {
        if !tool_available(variant.compress_bin) || !tool_available(variant.decompress_bin) {
            eprintln!(
                "  skipping {}: '{}' not found on PATH",
                variant.name, variant.compress_bin
            );
            continue;
        }

        for file_name in &dir_files {
            let src = base.join(file_name);
            if !src.exists() {
                continue;
            }

            let compressed_path = tmp_dir.join(format!("{file_name}.{}.comp", variant.name));
            let decompressed_path = tmp_dir.join(format!("{file_name}.{}.decomp", variant.name));

            print!("  {} × {} … ", variant.name, file_name);
            std::io::stdout().flush().ok();

            let original_bytes = fs::metadata(&src).map(|m| m.len()).unwrap_or(0);

            // ── compression ──────────────────────────────────────────────────
            let t_comp = Instant::now();
            let comp_status = Command::new(variant.compress_bin)
                .args(variant.compress_args)
                .arg(&src)
                .stdout(std::process::Stdio::from(
                    fs::File::create(&compressed_path)
                        .unwrap_or_else(|e| panic!("cannot create tmp file: {e}")),
                ))
                .stderr(std::process::Stdio::null())
                .status();

            if !comp_status.map(|s| s.success()).unwrap_or(false) {
                eprintln!("compression failed");
                continue;
            }
            let compress_secs = t_comp.elapsed().as_secs_f64();

            let compressed_bytes = fs::metadata(&compressed_path).map(|m| m.len()).unwrap_or(0);

            // ── decompression ─────────────────────────────────────────────────
            let t_decomp = Instant::now();
            let decomp_status = Command::new(variant.decompress_bin)
                .args(variant.decompress_args)
                .arg(&compressed_path)
                .stdout(std::process::Stdio::from(
                    fs::File::create(&decompressed_path)
                        .unwrap_or_else(|e| panic!("cannot create tmp file: {e}")),
                ))
                .stderr(std::process::Stdio::null())
                .status();

            if !decomp_status.map(|s| s.success()).unwrap_or(false) {
                eprintln!("decompression failed");
                fs::remove_file(&compressed_path).ok();
                continue;
            }
            let decompress_secs = t_decomp.elapsed().as_secs_f64();

            // ── lossless check ────────────────────────────────────────────────
            let orig_bytes = fs::read(&src).unwrap_or_default();
            let decomp_bytes = fs::read(&decompressed_path).unwrap_or_default();
            let lossless = orig_bytes == decomp_bytes;
            if !lossless {
                eprintln!(
                    "WARNING: lossless check FAILED for {} × {file_name}!",
                    variant.name
                );
            }

            let ratio = original_bytes as f64 / compressed_bytes as f64;
            let bits_per_byte = (compressed_bytes as f64 * 8.0) / original_bytes as f64;

            println!(
                "ratio={ratio:.3}  bpb={bits_per_byte:.3}  \
                 c={compress_secs:.3}s  d={decompress_secs:.3}s  lossless={lossless}"
            );

            results.push(BenchmarkResult {
                model: variant.name.to_string(),
                file: file_name.clone(),
                original_bytes,
                compressed_bytes,
                ratio,
                bits_per_byte,
                compress_secs,
                decompress_secs,
                lossless,
                transforms: String::new(),
            });

            fs::remove_file(&compressed_path).ok();
            fs::remove_file(&decompressed_path).ok();
        }
    }

    fs::remove_dir_all(&tmp_dir).ok();
    results
}

// ── aggregate statistics ──────────────────────────────────────────────────────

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

fn median(values: &mut Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

fn std_dev(values: &[f64], m: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let var = values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    var.sqrt()
}

/// Computes per-model aggregate statistics from a slice of benchmark results.
///
/// Returns one [`ModelStats`] per unique model, sorted by `median_bpb` ascending
/// (best compression first).
pub fn compute_aggregate_stats(results: &[BenchmarkResult]) -> Vec<ModelStats> {
    let models = unique_ordered(results.iter().map(|r| r.model.as_str()));
    let mut stats_vec = Vec::new();

    for model in models {
        let rows: Vec<&BenchmarkResult> = results.iter().filter(|r| r.model == model).collect();

        if rows.is_empty() {
            continue;
        }

        let total_orig_bytes: u64 = rows.iter().map(|r| r.original_bytes).sum();

        let mut ratios: Vec<f64> = rows.iter().map(|r| r.ratio).collect();
        let mean_ratio = mean(&ratios);
        let std_ratio = std_dev(&ratios, mean_ratio);
        let median_ratio = median(&mut ratios);
        let weighted_mean_ratio = rows
            .iter()
            .map(|r| r.ratio * r.original_bytes as f64)
            .sum::<f64>()
            / total_orig_bytes as f64;

        let mut bpbs: Vec<f64> = rows.iter().map(|r| r.bits_per_byte).collect();
        let mean_bpb = mean(&bpbs);
        let std_bpb = std_dev(&bpbs, mean_bpb);
        let median_bpb = median(&mut bpbs);
        let weighted_mean_bpb = rows
            .iter()
            .map(|r| r.bits_per_byte * r.original_bytes as f64)
            .sum::<f64>()
            / total_orig_bytes as f64;

        let mut comp_times: Vec<f64> = rows.iter().map(|r| r.compress_secs).collect();
        let mean_comp_secs = mean(&comp_times);
        let median_comp_secs = median(&mut comp_times);

        let mut decomp_times: Vec<f64> = rows.iter().map(|r| r.decompress_secs).collect();
        let mean_decomp_secs = mean(&decomp_times);
        let median_decomp_secs = median(&mut decomp_times);

        let mut total_times: Vec<f64> = rows
            .iter()
            .map(|r| r.compress_secs + r.decompress_secs)
            .collect();
        let mean_total_secs = mean(&total_times);
        let median_total_secs = median(&mut total_times);

        let lossless_count = rows.iter().filter(|r| r.lossless).count();
        let lossless_rate = lossless_count as f64 / rows.len() as f64;

        stats_vec.push(ModelStats {
            model: model.to_string(),
            count: rows.len(),
            median_ratio,
            mean_ratio,
            weighted_mean_ratio,
            std_ratio,
            median_bpb,
            mean_bpb,
            weighted_mean_bpb,
            std_bpb,
            median_comp_secs,
            mean_comp_secs,
            median_decomp_secs,
            mean_decomp_secs,
            median_total_secs,
            mean_total_secs,
            lossless_rate,
        });
    }

    stats_vec.sort_by(|a, b| a.median_bpb.partial_cmp(&b.median_bpb).unwrap());
    stats_vec
}

/// Prints aggregate statistics to stdout in a formatted table.
pub fn print_aggregate_stats(stats: &[ModelStats]) {
    println!("\n{:=<120}", "");
    println!(
        "{:<22} {:>5} {:>8} {:>8} {:>8} {:>7} {:>8} {:>8} {:>7} {:>8} {:>8} {:>10}",
        "Model",
        "N",
        "Med.Ratio",
        "Mn.Ratio",
        "WMn.Ratio",
        "σ(Rat)",
        "Med.bpb",
        "Mn.bpb",
        "σ(bpb)",
        "Med.cmp(s)",
        "Med.dcp(s)",
        "Lossless%"
    );
    println!("{:-<120}", "");
    for s in stats {
        println!(
            "{:<22} {:>5} {:>9.3} {:>8.3} {:>9.3} {:>7.3} {:>8.3} {:>8.3} {:>7.3} {:>10.3} {:>10.3} {:>9.1}%",
            s.model,
            s.count,
            s.median_ratio,
            s.mean_ratio,
            s.weighted_mean_ratio,
            s.std_ratio,
            s.median_bpb,
            s.mean_bpb,
            s.std_bpb,
            s.median_comp_secs,
            s.median_decomp_secs,
            s.lossless_rate * 100.0,
        );
    }
    println!("{:=<120}", "");
}

/// Saves aggregate statistics to a CSV file.
pub fn write_aggregate_stats_csv(stats: &[ModelStats], path: &str) {
    let mut out = String::from(
        "Model,N,Median_Ratio,Mean_Ratio,WMean_Ratio,Std_Ratio,\
         Median_bpb,Mean_bpb,WMean_bpb,Std_bpb,\
         Median_comp_s,Mean_comp_s,Median_decomp_s,Mean_decomp_s,\
         Median_total_s,Mean_total_s,Lossless_rate\n",
    );
    for s in stats {
        out.push_str(&format!(
            "{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n",
            s.model, s.count,
            s.median_ratio, s.mean_ratio, s.weighted_mean_ratio, s.std_ratio,
            s.median_bpb, s.mean_bpb, s.weighted_mean_bpb, s.std_bpb,
            s.median_comp_secs, s.mean_comp_secs,
            s.median_decomp_secs, s.mean_decomp_secs,
            s.median_total_secs, s.mean_total_secs,
            s.lossless_rate,
        ));
    }
    fs::write(path, &out)
        .unwrap_or_else(|e| eprintln!("warning: cannot write stats CSV to '{path}': {e}"));
    println!("Aggregate stats saved → {path}");
}

// ── generate_plots ────────────────────────────────────────────────────────────

/// Generates five combined bar+line PNG charts (one per metric) and an
/// aggregate-statistics PNG inside `output_dir` (auto-created if absent).
///
/// Each metric PNG is 2400 × 760 px:
/// * **Left half** — grouped bar chart (files on x-axis, one bar per model).
/// * **Right half** — line chart (files on x-axis, one line per model) for a
///   cleaner cross-file trend view.
///
/// | File                      | Metric                      |
/// |---------------------------|-----------------------------|
/// | `compression_ratio.png`   | Compression ratio           |
/// | `bits_per_byte.png`       | Bits per byte               |
/// | `compression_time.png`    | Compression time (s)        |
/// | `decompression_time.png`  | Decompression time (s)      |
/// | `total_time.png`          | Total time (comp + decomp)  |
/// | `aggregate_stats.png`     | Aggregate stats overview    |
///
/// Aggregate statistics are also printed to stdout and saved to
/// `{output_dir}/aggregate_stats.csv`.
pub fn generate_plots(results: &[BenchmarkResult], output_dir: &str) {
    fs::create_dir_all(output_dir)
        .unwrap_or_else(|e| eprintln!("warning: cannot create '{output_dir}': {e}"));

    let models = unique_ordered(results.iter().map(|r| r.model.as_str()));
    let mut files = unique_ordered(results.iter().map(|r| r.file.as_str()));
    files.sort_unstable();

    plot_metric(
        results,
        &models,
        &files,
        output_dir,
        "compression_ratio.png",
        "Compression Ratio  (higher → better)",
        "Ratio (×)",
        |r| r.ratio,
    );
    plot_metric(
        results,
        &models,
        &files,
        output_dir,
        "bits_per_byte.png",
        "Bits per Byte  (lower → better)",
        "bits / byte",
        |r| r.bits_per_byte,
    );
    plot_metric(
        results,
        &models,
        &files,
        output_dir,
        "compression_time.png",
        "Compression Time  (lower → better)",
        "seconds",
        |r| r.compress_secs,
    );
    plot_metric(
        results,
        &models,
        &files,
        output_dir,
        "decompression_time.png",
        "Decompression Time  (lower → better)",
        "seconds",
        |r| r.decompress_secs,
    );
    plot_metric(
        results,
        &models,
        &files,
        output_dir,
        "total_time.png",
        "Total Time – compress + decompress  (lower → better)",
        "seconds",
        |r| r.compress_secs + r.decompress_secs,
    );

    let stats = compute_aggregate_stats(results);
    print_aggregate_stats(&stats);
    write_aggregate_stats_csv(&stats, &format!("{output_dir}/aggregate_stats.csv"));
    plot_aggregate_stats(&stats, output_dir);
    plot_scatter(&stats, output_dir);
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// Returns the shortest human-readable form of a metric value for bar annotations.
fn format_bar_value(v: f64) -> String {
    if v >= 100.0 {
        format!("{:.0}", v)
    } else if v >= 10.0 {
        format!("{:.1}", v)
    } else if v >= 1.0 {
        format!("{:.2}", v)
    } else {
        format!("{:.3}", v)
    }
}

/// Returns the items of `iter` deduplicated while preserving first-seen order.
fn unique_ordered<'a>(iter: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for s in iter {
        if seen.insert(s) {
            out.push(s);
        }
    }
    out
}

/// Renders a combined 2-panel PNG for a single metric.
///
/// * **Left panel** – grouped bar chart (files on x-axis, one bar per model).
/// * **Right panel** – line chart with the same data (cleaner trend view).
///
/// Canvas width scales with the number of models so that every bar is at
/// least [`PX_PER_BAR`] pixels wide and labels never overlap.
fn plot_metric<F>(
    results: &[BenchmarkResult],
    models: &[&str],
    files: &[&str],
    output_dir: &str,
    filename: &str,
    title: &str,
    y_label: &str,
    value_fn: F,
) where
    F: Fn(&BenchmarkResult) -> f64,
{
    /// Minimum pixels allocated to each bar in the bar-chart panel.
    const PX_PER_BAR: u32 = 18;
    /// Fixed canvas height.
    const CANVAS_H: u32 = 900;
    /// Minimum width of a single panel.
    const MIN_PANEL_W: u32 = 1400;

    let path = format!("{output_dir}/{filename}");

    let model_idx: HashMap<&str, usize> = models.iter().enumerate().map(|(i, &m)| (m, i)).collect();
    let file_idx: HashMap<&str, usize> = files.iter().enumerate().map(|(i, &f)| (f, i)).collect();

    let mut lookup: HashMap<(usize, usize), f64> = HashMap::new();
    for r in results {
        if let (Some(&mi), Some(&fi)) = (
            model_idx.get(r.model.as_str()),
            file_idx.get(r.file.as_str()),
        ) {
            lookup.insert((mi, fi), value_fn(r));
        }
    }

    let n_models = models.len();
    let n_files = files.len();

    // Layout: each file group = n_models bars + 1-unit spacer.
    let group_w = n_models as i32 + 1;
    let total_w = group_w * n_files as i32;

    // Scale canvas so each bar is at least PX_PER_BAR pixels wide.
    let bar_panel_w = (total_w as u32 * PX_PER_BAR + 400).max(MIN_PANEL_W);
    let canvas_w = bar_panel_w * 2;

    let max_val = {
        let raw = results.iter().map(|r| value_fn(r)).fold(0.0f64, f64::max);
        if raw < 1e-12 { 1.0 } else { raw * 1.15 }
    };

    let root = BitMapBackend::new(&path, (canvas_w, CANVAS_H)).into_drawing_area();
    root.fill(&WHITE).expect("fill background");

    let panels = root.split_evenly((1, 2));
    let bar_area = &panels[0];
    let line_area = &panels[1];

    // ── Left panel: grouped bar chart ────────────────────────────────────────
    {
        let mut chart = ChartBuilder::on(bar_area)
            .caption(format!("{title}  — bars"), ("sans-serif", 22).into_font())
            .margin(40)
            .x_label_area_size(55)
            .y_label_area_size(90)
            .build_cartesian_2d(0i32..total_w, 0.0f64..max_val)
            .expect("build bar chart");

        let group_label_style = ("sans-serif", 14u32)
            .into_font()
            .color(&BLACK)
            .pos(Pos::new(HPos::Center, VPos::Top));

        chart
            .configure_mesh()
            .x_labels(1)
            .x_label_formatter(&|_| String::new())
            .y_desc(y_label)
            .disable_x_mesh()
            .draw()
            .expect("draw bar mesh");

        for (mi, &model) in models.iter().enumerate() {
            let color = PALETTE[mi % PALETTE.len()];

            let bars: Vec<_> = files
                .iter()
                .enumerate()
                .filter_map(|(fi, _)| {
                    let val = *lookup.get(&(mi, fi))?;
                    let x0 = fi as i32 * group_w + mi as i32;
                    Some(Rectangle::new([(x0, 0.0), (x0 + 1, val)], color.filled()))
                })
                .collect();

            chart
                .draw_series(bars)
                .expect("draw bars")
                .label(model)
                .legend(move |(x, y)| {
                    Rectangle::new([(x, y - 6), (x + 28, y + 6)], color.filled())
                });
        }

        // File-group labels centred below each group.
        for (fi, &name) in files.iter().enumerate() {
            let centre = fi as i32 * group_w + n_models as i32 / 2;
            chart
                .draw_series(std::iter::once(
                    EmptyElement::at((centre, 0.0_f64))
                        + Text::new(name.to_string(), (0, 8), group_label_style.clone()),
                ))
                .expect("draw group label");
        }

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.8))
            .border_style(BLACK.mix(0.5))
            .label_font(("sans-serif", 13))
            .position(SeriesLabelPosition::UpperRight)
            .draw()
            .expect("draw bar legend");
    }

    // ── Right panel: line chart ──────────────────────────────────────────────
    {
        let x_range = 0.0f64..(n_files as f64 - 1.0 + 0.5);

        let mut chart = ChartBuilder::on(line_area)
            .caption(format!("{title}  — lines"), ("sans-serif", 22).into_font())
            .margin(40)
            .x_label_area_size(55)
            .y_label_area_size(90)
            .build_cartesian_2d(x_range, 0.0f64..max_val)
            .expect("build line chart");

        let files_owned: Vec<String> = files.iter().map(|s| s.to_string()).collect();

        chart
            .configure_mesh()
            .x_labels(n_files)
            .x_label_formatter(&|x| {
                let idx = x.round() as usize;
                files_owned.get(idx).cloned().unwrap_or_default()
            })
            .y_desc(y_label)
            .draw()
            .expect("draw line mesh");

        for (mi, &model) in models.iter().enumerate() {
            let color = PALETTE[mi % PALETTE.len()];

            let points: Vec<(f64, f64)> = files
                .iter()
                .enumerate()
                .filter_map(|(fi, _)| Some((fi as f64, *lookup.get(&(mi, fi))?)))
                .collect();

            if points.is_empty() {
                continue;
            }

            chart
                .draw_series(LineSeries::new(points.clone(), color.stroke_width(2)))
                .expect("draw line")
                .label(model)
                .legend(move |(x, y)| {
                    PathElement::new(vec![(x, y), (x + 24, y)], color.stroke_width(2))
                });

            chart
                .draw_series(
                    points
                        .iter()
                        .map(|&(x, y)| Circle::new((x, y), 4, color.filled())),
                )
                .expect("draw line dots");
        }

        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.8))
            .border_style(BLACK.mix(0.5))
            .label_font(("sans-serif", 13))
            .position(SeriesLabelPosition::UpperRight)
            .draw()
            .expect("draw line legend");
    }

    root.present().expect("flush bitmap");
    println!("Plot saved  → {path}");
}

/// Renders a scatter plot of **median bits/byte vs median total time** from
/// aggregated benchmark statistics — one dot per model.
///
/// * X axis — median total time (compress + decompress, in seconds).
/// * Y axis — median bits per byte.
/// * Each dot is coloured by [`PALETTE`] and labelled with the model name.
///
/// Lower-left corner = best: smaller compressed size AND faster.
///
/// Output: `{output_dir}/scatter_bpb_vs_time.png` at 1800 × 960 px.
pub fn plot_scatter(stats: &[ModelStats], output_dir: &str) {
    let path = format!("{output_dir}/scatter_bpb_vs_time.png");

    if stats.is_empty() {
        return;
    }

    let max_time = stats
        .iter()
        .map(|s| s.median_total_secs)
        .fold(0.0f64, f64::max)
        * 1.20;
    let max_bpb = stats.iter().map(|s| s.mean_bpb).fold(0.0f64, f64::max) * 1.10;
    let min_bpb = (stats.iter().map(|s| s.mean_bpb).fold(f64::MAX, f64::min) * 0.92).max(0.0);

    let root = BitMapBackend::new(&path, (1800, 960)).into_drawing_area();
    root.fill(&WHITE).expect("fill");

    let mut chart = ChartBuilder::on(&root)
        .caption(
            "Mean Bits/Byte  vs  Median Total Time  (lower-left = better)",
            ("sans-serif", 24).into_font(),
        )
        .margin(60)
        .x_label_area_size(60)
        .y_label_area_size(90)
        .build_cartesian_2d(0.0f64..max_time, min_bpb..max_bpb)
        .expect("build scatter chart");

    chart
        .configure_mesh()
        .x_desc("Median total time — compress + decompress  (s)")
        .y_desc("Median bits / byte")
        .draw()
        .expect("draw scatter mesh");

    let label_style = ("sans-serif", 12u32)
        .into_font()
        .color(&BLACK.mix(0.80))
        .pos(Pos::new(HPos::Left, VPos::Bottom));

    for (mi, s) in stats.iter().enumerate() {
        let color = PALETTE[mi % PALETTE.len()];
        let x = s.median_total_secs;
        let y = s.mean_bpb;

        chart
            .draw_series(std::iter::once(Circle::new((x, y), 8, color.filled())))
            .expect("draw scatter dot")
            .label(s.model.as_str())
            .legend(move |(lx, ly)| Circle::new((lx + 8, ly), 7, color.filled()));

        chart
            .draw_series(std::iter::once(
                EmptyElement::at((x, y))
                    + Text::new(s.model.clone(), (12, -10), label_style.clone()),
            ))
            .expect("draw scatter label");
    }

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.85))
        .border_style(BLACK.mix(0.4))
        .label_font(("sans-serif", 12))
        .position(SeriesLabelPosition::UpperLeft)
        .draw()
        .expect("draw scatter legend");

    root.present().expect("flush bitmap");
    println!("Plot saved  → {path}");
}

/// Renders a 2-panel aggregate-statistics PNG: median bits/byte (left) and
/// median total time (right), one bar per model, sorted by median bpb.
fn plot_aggregate_stats(stats: &[ModelStats], output_dir: &str) {
    let path = format!("{output_dir}/aggregate_stats.png");

    if stats.is_empty() {
        return;
    }

    let models: Vec<&str> = stats.iter().map(|s| s.model.as_str()).collect();
    let n = models.len();

    let max_bpb = stats.iter().map(|s| s.median_bpb).fold(0.0f64, f64::max) * 1.15;
    let max_time = stats
        .iter()
        .map(|s| s.median_total_secs)
        .fold(0.0f64, f64::max)
        * 1.15;

    let root = BitMapBackend::new(&path, (2400, 760)).into_drawing_area();
    root.fill(&WHITE).expect("fill");

    let panels = root.split_evenly((1, 2));

    let draw_panel = |area: &DrawingArea<BitMapBackend, _>,
                      title: &str,
                      y_label: &str,
                      max_y: f64,
                      value_fn: &dyn Fn(&ModelStats) -> f64| {
        let mut chart = ChartBuilder::on(area)
            .caption(title, ("sans-serif", 20).into_font())
            .margin(30)
            .x_label_area_size(80)
            .y_label_area_size(80)
            .build_cartesian_2d(0i32..n as i32, 0.0f64..max_y)
            .expect("build agg chart");

        let models_owned: Vec<String> = models.iter().map(|s| s.to_string()).collect();

        chart
            .configure_mesh()
            .x_labels(n)
            .x_label_formatter(&|x| {
                let idx = *x as usize;
                models_owned
                    .get(idx)
                    .map(|s| {
                        // Rotate-style: wrap at 10 chars
                        if s.len() > 10 {
                            format!("{}…", &s[..9])
                        } else {
                            s.clone()
                        }
                    })
                    .unwrap_or_default()
            })
            .x_label_style(("sans-serif", 11).into_font())
            .y_desc(y_label)
            .disable_x_mesh()
            .draw()
            .expect("draw agg mesh");

        for (i, s) in stats.iter().enumerate() {
            let color = PALETTE[i % PALETTE.len()];
            let val = value_fn(s);
            chart
                .draw_series(std::iter::once(Rectangle::new(
                    [(i as i32, 0.0), (i as i32 + 1, val)],
                    color.filled(),
                )))
                .expect("draw agg bar");

            let label_style = ("sans-serif", 12u32)
                .into_font()
                .color(&BLACK)
                .pos(Pos::new(HPos::Center, VPos::Bottom));

            chart
                .draw_series(std::iter::once(
                    EmptyElement::at((i as i32, val))
                        + Text::new(format_bar_value(val), (8, -6), label_style),
                ))
                .expect("draw agg label");
        }
    };

    draw_panel(
        &panels[0],
        "Aggregate – Median Bits/Byte  (lower → better)",
        "bits / byte",
        max_bpb,
        &|s| s.median_bpb,
    );

    draw_panel(
        &panels[1],
        "Aggregate – Median Total Time  (lower → better)",
        "seconds",
        max_time,
        &|s| s.median_total_secs,
    );

    root.present().expect("flush bitmap");
    println!("Plot saved  → {path}");
}

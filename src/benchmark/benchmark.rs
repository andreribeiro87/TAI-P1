//! Benchmark harness: run every model against every data file, record
//! compression metrics, persist them to CSV, and render PNG bar charts.
//!
//! ## Entry points
//!
//! | Function              | Purpose                                            |
//! |-----------------------|----------------------------------------------------|
//! | [`run_benchmarks`]    | Compress + decompress every (model × file) pair    |
//! | [`write_csv`]         | Serialise results to a CSV file                    |
//! | [`generate_plots`]    | Render one grouped-bar PNG per metric              |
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
    path::{Path, PathBuf},
    time::Instant,
};

use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};

use crate::{compress::compress, decompress::decompress, mmap::mmap_read, model::ModelKind};

// ── Constants ─────────────────────────────────────────────────────────────────

/// All models that the benchmark exercises.
const ALL_MODELS: &[(ModelKind, &str)] = &[
    (ModelKind::Order0, "order-0"),
    (ModelKind::Order0Adaptive, "order-0-adaptive"),
    (ModelKind::Order1, "order-1"),
    (ModelKind::Order2, "order-2"),
    (ModelKind::Order3, "order-3"),
    (ModelKind::PpmLite, "ppm-lite"),
    (ModelKind::PpmZ, "ppm-z"),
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
];

// ── Public data type ──────────────────────────────────────────────────────────

/// One row of benchmark output: metrics for a single (model, file) pair.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    /// Human-readable model name (e.g. `"order-1"`).
    pub model: &'static str,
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
    let mut results = Vec::new();

    for (kind, model_name) in &model_list {
        for &file_name in &file_list {
            let path: PathBuf = base.join(file_name);

            if !path.exists() {
                eprintln!("warning: '{}' not found, skipping", path.display());
                continue;
            }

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
            let compressed = match compress(&data, *kind) {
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
                 c={compress_secs:.3}s  d={decompress_secs:.3}s  lossless={lossless}"
            );

            results.push(BenchmarkResult {
                model: model_name,
                file: file_name.to_string(),
                original_bytes,
                compressed_bytes,
                ratio,
                bits_per_byte,
                compress_secs,
                decompress_secs,
                lossless,
            });
        }
    }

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
         t_comp (s),t_decomp (s),t_total (s),Lossless\n",
    );
    for r in results {
        out.push_str(&format!(
            "{},{},{:.4},{:.4},{:.4},{:.4},{:.6},{:.6},{:.6},{}\n",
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
        ));
    }
    fs::write(path, &out)
        .unwrap_or_else(|e| eprintln!("warning: cannot write CSV to '{path}': {e}"));
    println!("Results saved → {path}");
}

// ── generate_plots ────────────────────────────────────────────────────────────

/// Generates five grouped-bar PNG charts — one per metric — inside
/// `output_dir` (created automatically if it does not exist).
///
/// | File                      | Metric                      |
/// |---------------------------|-----------------------------|
/// | `compression_ratio.png`   | Compression ratio           |
/// | `bits_per_byte.png`       | Bits per byte               |
/// | `compression_time.png`    | Compression time (s)        |
/// | `decompression_time.png`  | Decompression time (s)      |
/// | `total_time.png`          | Total time (comp + decomp)  |
pub fn generate_plots(results: &[BenchmarkResult], output_dir: &str) {
    fs::create_dir_all(output_dir)
        .unwrap_or_else(|e| eprintln!("warning: cannot create '{output_dir}': {e}"));

    let models = unique_ordered(results.iter().map(|r| r.model));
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

/// Renders a grouped-bar chart for a single metric.
///
/// X axis: file names (drawn manually at each group centre via pixel offsets).
/// Within each file group there is one bar per model, coloured by [`PALETTE`].
/// Each bar carries a small numeric annotation at its top.
/// The chart is written as a 1400 × 720 PNG.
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
    let path = format!("{output_dir}/{filename}");

    let model_idx: HashMap<&str, usize> = models.iter().enumerate().map(|(i, &m)| (m, i)).collect();
    let file_idx: HashMap<&str, usize> = files.iter().enumerate().map(|(i, &f)| (f, i)).collect();

    let mut lookup: HashMap<(usize, usize), f64> = HashMap::new();
    for r in results {
        if let (Some(&mi), Some(&fi)) = (model_idx.get(r.model), file_idx.get(r.file.as_str())) {
            lookup.insert((mi, fi), value_fn(r));
        }
    }

    let n_models = models.len();
    let n_files = files.len();

    // Layout: each file group = n_models bars + 1-unit gap.
    let group_w = n_models as i32 + 1;
    let total_w = group_w * n_files as i32;

    let max_val = {
        let raw = results.iter().map(|r| value_fn(r)).fold(0.0f64, f64::max);
        if raw < 1e-12 { 1.0 } else { raw * 1.15 }
    };

    let root = BitMapBackend::new(&path, (16 * 1000, 9 * 1000)).into_drawing_area();
    root.fill(&WHITE).expect("fill background");

    let mut chart = ChartBuilder::on(&root)
        .caption(title, ("sans-serif", 22).into_font())
        .margin(30)
        .x_label_area_size(50)
        .y_label_area_size(80)
        .build_cartesian_2d(0i32..total_w, 0.0f64..max_val)
        .expect("build chart");

    // Suppress automatic x-axis labels; file group names are drawn manually below.
    chart
        .configure_mesh()
        .x_labels(1)
        .x_label_formatter(&|_| String::new())
        .y_desc(y_label)
        .disable_x_mesh()
        .draw()
        .expect("draw mesh");

    let value_style = ("sans-serif", 15u32)
        .into_font()
        .color(&BLACK)
        .pos(Pos::new(HPos::Center, VPos::Bottom));

    let group_label_style = ("sans-serif", 14u32)
        .into_font()
        .color(&BLACK)
        .pos(Pos::new(HPos::Center, VPos::Top));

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
            .legend(move |(x, y)| Rectangle::new([(x, y - 6), (x + 32, y + 6)], color.filled()));

        // Numeric annotation just above each bar top.
        for (fi, _) in files.iter().enumerate() {
            if let Some(&val) = lookup.get(&(mi, fi)) {
                let x0 = fi as i32 * group_w + mi as i32;
                chart
                    .draw_series(std::iter::once(
                        EmptyElement::at((x0, val))
                            + Text::new(format_bar_value(val), (10, -8), value_style.clone()),
                    ))
                    .expect("draw value label");
            }
        }
    }

    // File group names centred below each group, drawn in the x-label area
    // via a downward pixel offset from the chart baseline (y = 0).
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
        .label_font(("sans-serif", 14))
        .position(SeriesLabelPosition::UpperRight)
        .draw()
        .expect("draw legend");

    root.present().expect("flush bitmap");
    println!("Plot saved  → {path}");
}

//! Benchmark module for arithmetic-coding libraries.
//!
//! Compares three codecs on every file found in `data/`:
//!   • **arcode 0.2.4**               – adaptive order-0 arithmetic coder
//!   • **arithmetic-coding 0.4.0**    – uniform (non-adaptive) arithmetic coder
//!   • **simple-arithmetic-coding 0.2.2** – adaptive arithmetic coder (built-in model)
//!
//! Metrics collected per (file × codec):
//!   `Compressor | Original (MB) | Compressed (MB) | Ratio | bits/byte |
//!    t_comp (s) | t_decomp (s) | t_total (s) | Lossless`
//!
//! Outputs:
//!   • `results.csv`  – plain-text CSV table
//!   • `plots/*.png`  – bar-chart PNGs generated with `plotters`

use std::{
    convert::Infallible,
    fs,
    io::{BufReader, Cursor, Write},
    ops::Range,
    path::{Path, PathBuf},
    time::Instant,
};

// ── arcode ───────────────────────────────────────────────────────────────────
use arcode::{ArithmeticDecoder, ArithmeticEncoder, EOFKind, Model as ArcodeModel};
use bitbit::{BitReader as BitBitReader, BitWriter as BitBitWriter, MSB};

// ── arithmetic-coding ────────────────────────────────────────────────────────
use arithmetic_coding::{Decoder as AcDecoder, Encoder as AcEncoder, Model as AcModel};
use bitstream_io::{BigEndian, BitReader as BsReader, BitWrite, BitWriter as BsWriter};

// ── simple-arithmetic-coding ─────────────────────────────────────────────────
use simple_arithmetic_coding::{decode_routine, encode_routine};

// ── plotters ─────────────────────────────────────────────────────────────────
use plotters::prelude::*;

// ─────────────────────────────────────────────────────────────────────────────
// Result type
// ─────────────────────────────────────────────────────────────────────────────

/// A single benchmark observation.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    /// Codec identifier string.
    pub compressor: String,
    /// Source file name (no path).
    pub file: String,
    /// Uncompressed size in megabytes.
    pub original_mb: f64,
    /// Compressed size in megabytes.
    pub compressed_mb: f64,
    /// Compression ratio = original / compressed.
    pub ratio: f64,
    /// Information density = (compressed bytes × 8) / original bytes.
    pub bits_per_byte: f64,
    /// Wall-clock seconds to compress.
    pub t_comp_secs: f64,
    /// Wall-clock seconds to decompress.
    pub t_decomp_secs: f64,
    /// `t_comp + t_decomp`.
    pub t_total_secs: f64,
    /// `true` when round-trip produces bit-identical output.
    pub lossless: bool,
}

// ─────────────────────────────────────────────────────────────────────────────
// Codec 1 — arcode  (adaptive, order-0, single model)
// ─────────────────────────────────────────────────────────────────────────────

/// Encode `data` with **arcode**.
///
/// Uses a single adaptive order-0 model over 256 byte symbols plus one EOF
/// symbol.  Precision is set to 42 bits.
fn arcode_encode(data: &[u8]) -> Vec<u8> {
    const PRECISION: u64 = 42;
    const NUM_SYMBOLS: u32 = 257; // 256 bytes + 1 EOF

    let mut encoder = ArithmeticEncoder::new(PRECISION);
    let mut model = ArcodeModel::builder()
        .num_symbols(NUM_SYMBOLS)
        .eof(EOFKind::End)
        .build();

    let mut output: Vec<u8> = Vec::new();
    // `BitWriter` writes directly into the `Vec<u8>` (which implements `Write`).
    let mut out_writer: BitBitWriter<_> = BitBitWriter::new(&mut output);

    for &byte in data {
        encoder
            .encode(byte as u32, &mut model, &mut out_writer)
            .expect("arcode encode error");
        model.update_symbol(byte as u32);
    }
    // Encode EOF sentinel.
    encoder
        .encode(model.eof(), &mut model, &mut out_writer)
        .expect("arcode EOF encode error");
    encoder
        .finish_encode(&mut out_writer)
        .expect("arcode finish error");
    out_writer.pad_to_byte().expect("arcode pad error");

    output
}

/// Decode `compressed` bytes previously produced by [`arcode_encode`].
fn arcode_decode(compressed: &[u8]) -> Vec<u8> {
    const PRECISION: u64 = 42;
    const NUM_SYMBOLS: u32 = 257;

    let mut decoder = ArithmeticDecoder::new(PRECISION);
    let mut model = ArcodeModel::builder()
        .num_symbols(NUM_SYMBOLS)
        .eof(EOFKind::End)
        .build();

    let mut output: Vec<u8> = Vec::new();
    let mut buf_reader = BufReader::new(Cursor::new(compressed));
    let mut input: BitBitReader<_, MSB> = BitBitReader::new(&mut buf_reader); // MSB: most-significant-bit first

    while !decoder.finished() {
        let sym = decoder
            .decode(&mut model, &mut input)
            .expect("arcode decode error");
        if sym != model.eof() {
            output.push(sym as u8);
        }
        model.update_symbol(sym);
    }
    output
}

// ─────────────────────────────────────────────────────────────────────────────
// Codec 2 — arithmetic-coding  (non-adaptive / uniform)
// ─────────────────────────────────────────────────────────────────────────────

/// Uniform (non-adaptive) byte model for the `arithmetic-coding` crate.
///
/// Symbol `b` maps to the half-open interval `[b, b+1)`.
/// EOF (encoded as `None`) maps to `[256, 257)`.
/// The denominator is constant at 257.
#[derive(Clone, Debug)]
struct UniformByteModel;

impl AcModel for UniformByteModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Infallible> {
        Ok(match symbol {
            None => 256..257, // EOF slot
            Some(&b) => b as u32..(b as u32 + 1),
        })
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        if value >= 256 {
            None
        } else {
            Some(value as u8)
        }
    }

    fn max_denominator(&self) -> u32 {
        257
    }
}

/// Encode `data` with the **arithmetic-coding** crate and a uniform byte model.
fn arithmetic_coding_encode(data: &[u8]) -> Vec<u8> {
    let model = UniformByteModel;
    let mut bitwriter = BsWriter::endian(Vec::new(), BigEndian);
    {
        let mut encoder = AcEncoder::new(model, &mut bitwriter);
        encoder
            .encode_all(data.iter().copied())
            .expect("arithmetic-coding encode error");
        // `encoder` is dropped here, releasing the borrow on `bitwriter`.
    }
    bitwriter
        .byte_align()
        .expect("arithmetic-coding align error");
    bitwriter.into_writer()
}

/// Decode `compressed` bytes produced by [`arithmetic_coding_encode`].
fn arithmetic_coding_decode(compressed: &[u8]) -> Vec<u8> {
    let model = UniformByteModel;
    let bitreader = BsReader::endian(Cursor::new(compressed), BigEndian);
    let mut decoder = AcDecoder::new(model, bitreader);
    decoder
        .decode_all()
        .map(|r| r.expect("arithmetic-coding decode error"))
        .collect()
}

// ─────────────────────────────────────────────────────────────────────────────
// Codec 3 — simple-arithmetic-coding  (adaptive, built-in model)
// ─────────────────────────────────────────────────────────────────────────────

/// Encode `data` with **simple-arithmetic-coding**.
fn simple_ac_encode(data: &[u8]) -> Vec<u8> {
    let mut input = BufReader::new(data);
    let mut output: Vec<u8> = Vec::new();
    encode_routine(&mut input, &mut output).expect("simple-ac encode error");
    output
}

/// Decode `compressed` bytes produced by [`simple_ac_encode`].
fn simple_ac_decode(compressed: &[u8]) -> Vec<u8> {
    let mut input = BufReader::new(compressed);
    let mut output: Vec<u8> = Vec::new();
    decode_routine(&mut input, &mut output).expect("simple-ac decode error");
    output
}

// ─────────────────────────────────────────────────────────────────────────────
// Codec dispatch table
// ─────────────────────────────────────────────────────────────────────────────

type CodecFn = fn(&[u8]) -> Vec<u8>;

/// All codecs to benchmark: `(name, encode_fn, decode_fn)`.
const CODECS: &[(&str, CodecFn, CodecFn)] = &[
    ("arcode", arcode_encode, arcode_decode),
    (
        "arithmetic-coding",
        arithmetic_coding_encode,
        arithmetic_coding_decode,
    ),
    (
        "simple-arithmetic-coding",
        simple_ac_encode,
        simple_ac_decode,
    ),
];

// ─────────────────────────────────────────────────────────────────────────────
// Benchmark runner
// ─────────────────────────────────────────────────────────────────────────────

/// Run all codecs on all files in `data/` and return the collected results.
pub fn run_benchmarks() -> Vec<BenchmarkResult> {
    let data_dir = Path::new("data");
    let mut results = Vec::new();

    // Collect and sort file paths for deterministic ordering.
    let mut entries: Vec<PathBuf> = fs::read_dir(data_dir)
        .expect("Cannot open data/ directory")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    entries.sort();

    for path in &entries {
        let data = fs::read(path).expect("Failed to read input file");
        let file_name = path.file_name().unwrap().to_string_lossy().to_string();

        println!(
            "\n── File: {} ({:.3} MB) ───────────────────────",
            file_name,
            data.len() as f64 / 1_048_576.0
        );

        for &(name, encode_fn, decode_fn) in CODECS {
            print!("   [{name:<25}] compress … ");
            std::io::stdout().flush().ok();

            // ── Compress ─────────────────────────────────────────────────────
            let t0 = Instant::now();
            let compressed = encode_fn(&data);
            let t_comp = t0.elapsed().as_secs_f64();

            // ── Decompress ───────────────────────────────────────────────────
            print!("decompress … ");
            std::io::stdout().flush().ok();
            let t1 = Instant::now();
            let decompressed = decode_fn(&compressed);
            let t_decomp = t1.elapsed().as_secs_f64();

            let lossless = decompressed == data;
            let orig = data.len() as f64;
            let comp = compressed.len() as f64;
            let ratio = orig / comp;
            let bpb = (comp * 8.0) / orig;

            println!(
                "ratio={ratio:.3}  bpb={bpb:.3}  \
                 comp={t_comp:.3}s  decomp={t_decomp:.3}s  \
                 lossless={lossless}"
            );

            results.push(BenchmarkResult {
                compressor: name.to_string(),
                file: file_name.clone(),
                original_mb: orig / 1_048_576.0,
                compressed_mb: comp / 1_048_576.0,
                ratio,
                bits_per_byte: bpb,
                t_comp_secs: t_comp,
                t_decomp_secs: t_decomp,
                t_total_secs: t_comp + t_decomp,
                lossless,
            });
        }
    }

    results
}

// ─────────────────────────────────────────────────────────────────────────────
// CSV export
// ─────────────────────────────────────────────────────────────────────────────

/// Serialise `results` into a CSV file at `path`.
pub fn write_csv(results: &[BenchmarkResult], path: &str) {
    let header = "Compressor,File,Original (MB),Compressed (MB),\
                  Ratio,bits/byte,t_comp (s),t_decomp (s),t_total (s),Lossless\n";

    let mut buf = String::from(header);
    for r in results {
        buf.push_str(&format!(
            "{},{},{:.4},{:.4},{:.4},{:.4},{:.6},{:.6},{:.6},{}\n",
            r.compressor,
            r.file,
            r.original_mb,
            r.compressed_mb,
            r.ratio,
            r.bits_per_byte,
            r.t_comp_secs,
            r.t_decomp_secs,
            r.t_total_secs,
            r.lossless,
        ));
    }

    fs::write(path, buf).expect("Failed to write CSV");
    println!("\n✔ CSV  → {path}");
}

// ─────────────────────────────────────────────────────────────────────────────
// Plots
// ─────────────────────────────────────────────────────────────────────────────

/// Matplotlib-inspired palette: one colour per codec.
const PALETTE: [RGBColor; 3] = [
    RGBColor(31, 119, 180), // blue
    RGBColor(255, 127, 14), // orange
    RGBColor(44, 160, 44),  // green
];

/// Render a grouped-bar chart.
///
/// # Parameters
/// * `results`     – full result set
/// * `title`       – chart title string
/// * `y_label`     – y-axis label
/// * `file_names`  – ordered list of file labels (x groups)
/// * `codec_names` – ordered list of codec labels (bars within each group)
/// * `value_of`    – accessor returning the y-value for a result row
/// * `out_path`    – output PNG file path
fn draw_grouped_bar<F>(
    results: &[BenchmarkResult],
    title: &str,
    y_label: &str,
    file_names: &[String],
    codec_names: &[String],
    value_of: F,
    out_path: &str,
) where
    F: Fn(&BenchmarkResult) -> f64,
{
    const W: u32 = 1000;
    const H: u32 = 500;
    const BAR_W: f64 = 0.22;

    let n_files = file_names.len();
    let n_codecs = codec_names.len();

    // Compute y-range with 15 % head-room.
    let max_val = results.iter().map(|r| value_of(r)).fold(0.0_f64, f64::max) * 1.15;

    let root = BitMapBackend::new(out_path, (W, H)).into_drawing_area();
    root.fill(&WHITE).unwrap();

    let mut chart = ChartBuilder::on(&root)
        .caption(title, ("sans-serif", 20).into_font())
        .margin(20)
        .x_label_area_size(50)
        .y_label_area_size(70)
        .build_cartesian_2d(0_f64..(n_files as f64), 0_f64..max_val)
        .unwrap();

    chart
        .configure_mesh()
        .x_labels(n_files)
        .x_label_formatter(&|v| {
            // Map tick value → file name
            let idx = (*v - 0.5).round() as usize;
            file_names.get(idx).cloned().unwrap_or_default()
        })
        .y_desc(y_label)
        .draw()
        .unwrap();

    // Draw one series (all bars) per codec.
    for (ci, codec) in codec_names.iter().enumerate() {
        let color = PALETTE[ci % PALETTE.len()];
        // Offset of this codec's bar within the group.
        let offset = (ci as f64 - (n_codecs as f64 - 1.0) / 2.0) * BAR_W;

        let bars: Vec<Rectangle<(f64, f64)>> = file_names
            .iter()
            .enumerate()
            .map(|(fi, fname)| {
                let x = fi as f64 + 0.5 + offset;
                let y = results
                    .iter()
                    .find(|r| &r.file == fname && &r.compressor == codec)
                    .map(|r| value_of(r))
                    .unwrap_or(0.0);
                Rectangle::new(
                    [(x - BAR_W / 2.0, 0.0), (x + BAR_W / 2.0, y)],
                    color.filled(),
                )
            })
            .collect();

        chart
            .draw_series(bars)
            .unwrap()
            .label(codec.as_str())
            .legend(move |(x, y)| Rectangle::new([(x, y - 5), (x + 12, y + 5)], color.filled()));
    }

    chart
        .configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .draw()
        .unwrap();

    root.present().unwrap();
}

/// Generate all benchmark plots into `plots_dir/`.
pub fn generate_plots(results: &[BenchmarkResult], plots_dir: &str) {
    fs::create_dir_all(plots_dir).expect("Failed to create plots/ directory");

    // Extract ordered unique file and codec names (insertion order).
    let file_names: Vec<String> = unique_ordered(results.iter().map(|r| r.file.clone()));
    let codec_names: Vec<String> = unique_ordered(results.iter().map(|r| r.compressor.clone()));

    let plots: &[(&str, &str, fn(&BenchmarkResult) -> f64)] = &[
        (
            "Compression Ratio  (original / compressed; higher is better)",
            "Ratio",
            |r| r.ratio,
        ),
        ("Bits per Byte  (lower is better)", "bits/byte", |r| {
            r.bits_per_byte
        }),
        ("Compression Time (s)", "seconds", |r| r.t_comp_secs),
        ("Decompression Time (s)", "seconds", |r| r.t_decomp_secs),
        ("Total Round-Trip Time (s)", "seconds", |r| r.t_total_secs),
    ];

    let stems = [
        "compression_ratio",
        "bits_per_byte",
        "compression_time",
        "decompression_time",
        "total_time",
    ];

    for ((title, y_label, accessor), stem) in plots.iter().zip(stems.iter()) {
        let out_path = format!("{plots_dir}/{stem}.png");
        draw_grouped_bar(
            results,
            title,
            y_label,
            &file_names,
            &codec_names,
            accessor,
            &out_path,
        );
        println!("✔ Plot  → {out_path}");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Return items from `iter` in first-seen order, removing duplicates.
fn unique_ordered(iter: impl Iterator<Item = String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    iter.filter(|s| seen.insert(s.clone())).collect()
}

use super::{constants::DEFAULT_FILES, types::BenchmarkResult};
use log::debug;
use std::{fs, io::Write, path::Path, process::Command, time::Instant};

struct ExternalVariant {
    name: &'static str,
    compress_bin: &'static str,
    compress_args: &'static [&'static str],
    decompress_bin: &'static str,
    decompress_args: &'static [&'static str],
}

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

fn tool_available(bin: &str) -> bool {
    Command::new("which")
        .arg(bin)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Runs every external tool variant against every file in `data_dir`.
///
/// Tools not found on `PATH` are silently skipped.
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
            debug!(
                "  skipping {}: '{}' not found on PATH",
                variant.name, variant.compress_bin
            );
            continue;
        }
        for file_name in &dir_files {
            if let Some(row) = run_one_external(variant, file_name, base, &tmp_dir) {
                results.push(row);
            }
        }
    }

    fs::remove_dir_all(&tmp_dir).ok();
    results
}

fn run_one_external(
    variant: &ExternalVariant,
    file_name: &str,
    base: &Path,
    tmp_dir: &Path,
) -> Option<BenchmarkResult> {
    let src = base.join(file_name);
    if !src.exists() {
        return None;
    }

    let compressed_path = tmp_dir.join(format!("{file_name}.{}.comp", variant.name));
    let decompressed_path = tmp_dir.join(format!("{file_name}.{}.decomp", variant.name));

    print!("  {} × {} … ", variant.name, file_name);
    std::io::stdout().flush().ok();

    let original_bytes = fs::metadata(&src).map(|m| m.len()).unwrap_or(0);

    let t_comp = Instant::now();
    let ok = Command::new(variant.compress_bin)
        .args(variant.compress_args)
        .arg(&src)
        .stdout(std::process::Stdio::from(
            fs::File::create(&compressed_path).ok()?,
        ))
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        debug!("compression failed");
        return None;
    }
    let compress_secs = t_comp.elapsed().as_secs_f64();

    let compressed_bytes = fs::metadata(&compressed_path).map(|m| m.len()).unwrap_or(0);

    let t_decomp = Instant::now();
    let ok = Command::new(variant.decompress_bin)
        .args(variant.decompress_args)
        .arg(&compressed_path)
        .stdout(std::process::Stdio::from(
            fs::File::create(&decompressed_path).ok()?,
        ))
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        debug!("decompression failed");
        fs::remove_file(&compressed_path).ok();
        return None;
    }
    let decompress_secs = t_decomp.elapsed().as_secs_f64();

    let lossless =
        fs::read(&src).unwrap_or_default() == fs::read(&decompressed_path).unwrap_or_default();
    if !lossless {
        debug!(
            "WARNING: lossless check FAILED for {} × {file_name}!",
            variant.name
        );
    }

    let ratio = original_bytes as f64 / compressed_bytes as f64;
    let bits_per_byte = (compressed_bytes as f64 * 8.0) / original_bytes as f64;
    println!(
        "ratio={ratio:.3}  bpb={bits_per_byte:.3}  c={compress_secs:.3}s  d={decompress_secs:.3}s  lossless={lossless}"
    );

    fs::remove_file(&compressed_path).ok();
    fs::remove_file(&decompressed_path).ok();

    Some(BenchmarkResult {
        model: variant.name.to_string(),
        file: file_name.to_string(),
        original_bytes,
        compressed_bytes,
        ratio,
        bits_per_byte,
        compress_secs,
        decompress_secs,
        lossless,
        transforms: String::new(),
    })
}

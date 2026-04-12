use super::types::BenchmarkResult;
use log::debug;
use std::{fs, io::Write, path::Path};

/// Serialises benchmark results to a CSV file at `path` (overwrites).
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
    fs::write(path, &out).unwrap_or_else(|e| debug!("warning: cannot write CSV to '{path}': {e}"));
    println!("Results saved → {path}");
}

/// Appends rows to an existing CSV file, or creates it if absent.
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

/// Loads previously written results from a CSV file.
pub fn read_csv(path: &str) -> Vec<BenchmarkResult> {
    let content =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read CSV '{path}': {e}"));

    let mut results = Vec::new();
    for line in content.lines().skip(1) {
        let cols: Vec<&str> = line.splitn(11, ',').collect();
        if cols.len() < 10 {
            continue;
        }
        let original_mb: f64 = cols[2].trim().parse().unwrap_or(0.0);
        let compressed_mb: f64 = cols[3].trim().parse().unwrap_or(0.0);
        let transforms = cols
            .get(10)
            .map(|s| s.trim().trim_matches('"').to_string())
            .unwrap_or_default();

        results.push(BenchmarkResult {
            model: cols[0].to_string(),
            file: cols[1].to_string(),
            original_bytes: (original_mb * 1_048_576.0) as u64,
            compressed_bytes: (compressed_mb * 1_048_576.0) as u64,
            ratio: cols[4].trim().parse().unwrap_or(0.0),
            bits_per_byte: cols[5].trim().parse().unwrap_or(0.0),
            compress_secs: cols[6].trim().parse().unwrap_or(0.0),
            decompress_secs: cols[7].trim().parse().unwrap_or(0.0),
            lossless: cols[9].trim().parse().unwrap_or(false),
            transforms,
        });
    }

    println!("Loaded {} rows from {path}", results.len());
    results
}

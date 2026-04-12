use std::fs;

use super::types::{BenchmarkResult, ModelStats};
use log::debug;

pub(super) fn median(values: &mut Vec<f64>) -> f64 {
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

pub(super) fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

pub(super) fn std_dev(values: &[f64], m: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    (values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt()
}

/// Computes per-model aggregate statistics from a slice of benchmark results.
///
/// Returns one [`ModelStats`] per unique model, sorted by `median_bpb` ascending.
pub fn compute_aggregate_stats(results: &[BenchmarkResult]) -> Vec<ModelStats> {
    let mut seen = std::collections::HashSet::new();
    let models: Vec<&str> = results
        .iter()
        .map(|r| r.model.as_str())
        .filter(|&m| seen.insert(m))
        .collect();

    let mut stats_vec: Vec<ModelStats> = models
        .iter()
        .filter_map(|&model| build_model_stats(model, results))
        .collect();

    stats_vec.sort_by(|a, b| a.median_bpb.partial_cmp(&b.median_bpb).unwrap());
    stats_vec
}

fn build_model_stats(model: &str, results: &[BenchmarkResult]) -> Option<ModelStats> {
    let rows: Vec<&BenchmarkResult> = results.iter().filter(|r| r.model == model).collect();
    if rows.is_empty() {
        return None;
    }

    let total_orig: u64 = rows.iter().map(|r| r.original_bytes).sum();

    let mut ratios: Vec<f64> = rows.iter().map(|r| r.ratio).collect();
    let mean_ratio = mean(&ratios);
    let stats = ModelStats {
        model: model.to_string(),
        count: rows.len(),
        median_ratio: median(&mut ratios),
        mean_ratio,
        weighted_mean_ratio: rows
            .iter()
            .map(|r| r.ratio * r.original_bytes as f64)
            .sum::<f64>()
            / total_orig as f64,
        std_ratio: std_dev(&ratios, mean_ratio),
        median_bpb: {
            let mut v: Vec<f64> = rows.iter().map(|r| r.bits_per_byte).collect();
            median(&mut v)
        },
        mean_bpb: {
            let v: Vec<f64> = rows.iter().map(|r| r.bits_per_byte).collect();
            mean(&v)
        },
        weighted_mean_bpb: rows
            .iter()
            .map(|r| r.bits_per_byte * r.original_bytes as f64)
            .sum::<f64>()
            / total_orig as f64,
        std_bpb: {
            let v: Vec<f64> = rows.iter().map(|r| r.bits_per_byte).collect();
            let m = mean(&v);
            std_dev(&v, m)
        },
        median_comp_secs: {
            let mut v: Vec<f64> = rows.iter().map(|r| r.compress_secs).collect();
            median(&mut v)
        },
        mean_comp_secs: {
            let v: Vec<f64> = rows.iter().map(|r| r.compress_secs).collect();
            mean(&v)
        },
        median_decomp_secs: {
            let mut v: Vec<f64> = rows.iter().map(|r| r.decompress_secs).collect();
            median(&mut v)
        },
        mean_decomp_secs: {
            let v: Vec<f64> = rows.iter().map(|r| r.decompress_secs).collect();
            mean(&v)
        },
        median_total_secs: {
            let mut v: Vec<f64> = rows
                .iter()
                .map(|r| r.compress_secs + r.decompress_secs)
                .collect();
            median(&mut v)
        },
        mean_total_secs: {
            let v: Vec<f64> = rows
                .iter()
                .map(|r| r.compress_secs + r.decompress_secs)
                .collect();
            mean(&v)
        },
        lossless_rate: rows.iter().filter(|r| r.lossless).count() as f64 / rows.len() as f64,
    };
    Some(stats)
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
        .unwrap_or_else(|e| debug!("warning: cannot write stats CSV to '{path}': {e}"));
    println!("Aggregate stats saved → {path}");
}

use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use log::debug;
use rayon::prelude::*;

use crate::{
    compress::{compress, compress_parallel},
    decompress::decompress,
    heuristic::{HeuristicMode, InferredCompressionPlan, infer_compression_plan},
    mmap::mmap_read,
    model::ModelKind,
    transformation::learned_reorder::{TransformPolicy, select_transformations},
};

use super::{
    constants::{ALL_MODELS, DEFAULT_FILES},
    types::BenchmarkResult,
};

/// Runs all enabled models against every file in `data_dir` and returns the
/// collected metrics.
///
/// * If `models` is empty, all built-in models are used ([`ALL_MODELS`]).
/// * If `files` is empty, [`DEFAULT_FILES`] (`A`–`H`) is used.
/// * Files missing from `data_dir` emit a warning and are skipped.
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

    let dir_files = match fs::read_dir(data_dir) {
        Ok(entries) => entries
            .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
            .collect::<Vec<String>>(),
        Err(e) => {
            debug!("warning: cannot read data directory '{}': {e}", data_dir);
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

    pool.install(|| {
        model_list
            .par_iter()
            .map(|(kind, model_name)| {
                file_list
                    .iter()
                    .filter_map(|&file_name| benchmark_one(*kind, model_name, file_name, base))
                    .collect::<Vec<_>>()
            })
            .flatten()
            .collect()
    })
}

fn benchmark_one(
    kind: ModelKind,
    model_name: &str,
    file_name: &str,
    base: &Path,
) -> Option<BenchmarkResult> {
    let path: PathBuf = base.join(file_name);
    if !path.exists() {
        debug!("warning: '{}' not found, skipping", path.display());
        return None;
    }

    let plan = make_plan(kind, model_name, &path);
    let kind2 = plan.model;

    print!("  {model_name:8} × {file_name} … ");

    let data = match mmap_read(&path) {
        Ok(d) => d,
        Err(e) => {
            debug!("cannot read: {e}");
            return None;
        }
    };

    let original_bytes = data.len() as u64;
    let t0 = Instant::now();
    let (chain, transforms_str) = build_transform_chain(&plan, kind2, &data);
    let transform_refs: Vec<&dyn crate::transformation::Transformation> =
        chain.iter().map(|b| b.as_ref()).collect();

    let compression_result = match plan.parallel_block_size {
        Some(block_size) => compress_parallel(&data, kind2, block_size, &transform_refs),
        None => compress(&data, kind2, &transform_refs),
    };
    let compressed = match compression_result {
        Ok(c) => c,
        Err(e) => {
            debug!("compression error: {e}");
            return None;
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
            debug!("decompression error: {e}");
            return None;
        }
    };
    let decompress_secs = t0.elapsed().as_secs_f64();

    let lossless = recovered[..] == data[..];
    if !lossless {
        debug!("ERROR: lossless check FAILED for {model_name} × {file_name}!");
    }

    println!(
        "ratio={ratio:.3}  bpb={bits_per_byte:.3}  \
         c={compress_secs:.3}s  d={decompress_secs:.3}s  lossless={lossless}  \
         transforms=[{transforms_str}]"
    );

    Some(BenchmarkResult {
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
    })
}

fn make_plan(kind: ModelKind, model_name: &str, path: &Path) -> InferredCompressionPlan {
    match model_name {
        "heuristic-fast"
        | "heuristic-normal-fast"
        | "heuristic-normal-accurate"
        | "heuristic-accurate" => {
            infer_compression_plan(path.to_str().unwrap(), HeuristicMode::from_str(model_name))
        }
        _ => InferredCompressionPlan {
            model: kind,
            transform_actions: None,
            shortlist: vec![kind],
            used_empirical_selector: false,
            parallel_block_size: None,
        },
    }
}

fn build_transform_chain(
    plan: &InferredCompressionPlan,
    kind2: ModelKind,
    data: &[u8],
) -> (Vec<Box<dyn crate::transformation::Transformation>>, String) {
    if let Some(actions) = &plan.transform_actions {
        let s = if actions.is_empty() {
            "Identity".to_string()
        } else {
            actions
                .iter()
                .map(|a| format!("{a:?}"))
                .collect::<Vec<_>>()
                .join(" → ")
        };
        return (
            TransformPolicy::new(actions.clone()).to_transformations(),
            s,
        );
    }
    if kind2.prefers_identity_transform() {
        return (Vec::new(), "Identity".to_string());
    }
    let actions = select_transformations(data);
    let policy = TransformPolicy::new(actions);
    let s = policy
        .actions
        .iter()
        .map(|a| format!("{a:?}"))
        .collect::<Vec<_>>()
        .join(" → ");
    (policy.to_transformations(), s)
}

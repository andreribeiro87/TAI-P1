//! Learned Reorder transformation policy.
//!
//! This module selects transform chains for each block. It uses a combination
//! of heuristic analysis and an optional trained MLP classifier.
//!
//! # Features
//!
//! The policy analyzes a 32-dimensional feature vector including:
//! - Entropy estimate
//! - Byte histogram variance
//! - Run-length density
//! - BWT cost estimate
//! - Text vs binary classification
//!
//! # Architecture
//!
//! The trained model is a gated residual MLP classifier:
//! - Input: 32-dimensional feature vector
//! - Hidden: context-gated hidden state
//! - Residual refinement: one hidden-to-hidden SiLU block
//! - Output: logits over valid transform chains
//!
//! # Rust Inference
//!
//! Weights are baked in as `f32` arrays; inference is a small forward pass
//! over the extracted feature vector.

use std::{path::Path, sync::OnceLock};

use crate::prng::analyze_glibc_random_bytes;
use crate::transformation::{
    Transformation, bpe::BpeTransformation, bwt::BwtM03Transformation,
    byte_plane::BytePlaneTransform, color::ColorTransform, delta::DeltaTransformation,
    mtf::MtfTransformation, predictor::RowPredictorTransformation, repair::RepairTransformation,
    rle::RleTransformation, stereo::StereoMidSideTransform, wavelet::Wavelet53Transformation,
};

// ── Trained MLP weights ──────────────────────────────────────────────────────

pub const REORDER_INPUT_DIM: usize = 34;

struct ReorderMlpWeights {
    hidden_dim: usize,
    /// Actual input dimension the weights were trained with.
    /// May differ from `REORDER_INPUT_DIM`; runtime features are zero-padded to match.
    input_dim: usize,
    input_w: Vec<f32>,
    input_b: Vec<f32>,
    gate_w: Vec<f32>,
    gate_b: Vec<f32>,
    hidden_w: Vec<f32>,
    hidden_b: Vec<f32>,
    output_w: Vec<f32>,
    output_b: Vec<f32>,
    /// Per-class additive mask applied after the output layer.
    /// `0.0` for present classes, `f32::NEG_INFINITY` for absent ones.
    /// Empty means no masking (all classes treated as present).
    logit_mask: Vec<f32>,
}

static REORDER_MLP: OnceLock<Option<ReorderMlpWeights>> = OnceLock::new();
static TEXT_BIN_MLP: OnceLock<Option<ReorderMlpWeights>> = OnceLock::new();
static MEDIA_MLP: OnceLock<Option<ReorderMlpWeights>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReorderDomain {
    TextBinary,
    Media,
}

fn load_present_class_mask(path: &str, num_chains: usize) -> Vec<f32> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return Vec::new(),
    };
    if bytes.len() < 4 {
        return Vec::new();
    }
    let n_present = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut mask = vec![f32::NEG_INFINITY; num_chains];
    for i in 0..n_present {
        let offset = 4 + i * 4;
        if offset + 4 <= bytes.len() {
            let idx = u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            if idx < num_chains {
                mask[idx] = 0.0;
            }
        }
    }
    mask
}

fn load_f32_bin(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("Cannot read {path}: {e}"));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn reorder_weights_dir() -> String {
    std::env::var("REORDER_WEIGHTS_DIR").unwrap_or_else(|_| "ml/weights/reorder/bin".to_string())
}

fn try_load_mlp_from_stem(
    stem: &str,
    mask_stem: Option<&str>,
    num_chains: usize,
) -> Option<ReorderMlpWeights> {
    let dir = reorder_weights_dir();
    let base = format!("{dir}/{stem}");
    let l1w_path = format!("{base}1_weight.bin");
    if !Path::new(&l1w_path).exists() {
        return None;
    }

    let mut weights = load_mlp_weights(&base, num_chains)?;
    if let Some(mask_stem) = mask_stem {
        let mask_path = format!("{dir}/{mask_stem}.bin");
        weights.logit_mask = load_present_class_mask(&mask_path, num_chains);
    }
    Some(weights)
}

fn init_reorder_mlp() -> Option<ReorderMlpWeights> {
    let num_chains = reorder_chain_recipes().len();
    let dir = reorder_weights_dir();
    let result = try_load_mlp_from_stem("reorder_layer", None, num_chains)
        .or_else(|| try_load_mlp_from_stem("learned_reorder_layer", None, num_chains));
    match &result {
        Some(_) => eprintln!("[reorder] generic reorder MLP loaded from '{dir}'"),
        None => eprintln!(
            "[reorder] generic reorder MLP not found in '{dir}' (looked for reorder_layer / learned_reorder_layer weights)"
        ),
    }
    result
}

fn load_mlp_weights(base: &str, num_chains: usize) -> Option<ReorderMlpWeights> {
    let input_w = load_f32_bin(&format!("{base}1_weight.bin"));
    let input_b = load_f32_bin(&format!("{base}1_bias.bin"));
    let gate_w = load_f32_bin(&format!("{base}2_weight.bin"));
    let gate_b = load_f32_bin(&format!("{base}2_bias.bin"));
    let hidden_w = load_f32_bin(&format!("{base}3_weight.bin"));
    let hidden_b = load_f32_bin(&format!("{base}3_bias.bin"));
    let output_w = load_f32_bin(&format!("{base}4_weight.bin"));
    let output_b = load_f32_bin(&format!("{base}4_bias.bin"));

    let hidden_dim = input_b.len();
    if hidden_dim == 0 {
        return None;
    }

    // Derive the actual input dimension from the weight matrix shape rather than
    // hardcoding REORDER_INPUT_DIM. This allows loading weights trained with a
    // different (e.g. 34) feature dimension; the runtime feature vector is then
    // zero-padded to match during inference.
    let input_dim = if input_w.len() % hidden_dim == 0 {
        input_w.len() / hidden_dim
    } else {
        return None;
    };

    if input_dim < REORDER_INPUT_DIM {
        eprintln!(
            "[reorder] WARNING: weight input_dim={input_dim} < REORDER_INPUT_DIM={REORDER_INPUT_DIM} — cannot load"
        );
        return None;
    }
    if input_dim != REORDER_INPUT_DIM {
        eprintln!(
            "[reorder] WARNING: weight input_dim={input_dim} != REORDER_INPUT_DIM={REORDER_INPUT_DIM} — will zero-pad runtime features"
        );
    }

    let weights = ReorderMlpWeights {
        hidden_dim,
        input_dim,
        input_w,
        input_b,
        gate_w,
        gate_b,
        hidden_w,
        hidden_b,
        output_w,
        output_b,
        logit_mask: Vec::new(),
    };

    if weights.gate_w.len() != hidden_dim * input_dim
        || weights.gate_b.len() != hidden_dim
        || weights.hidden_w.len() != hidden_dim * hidden_dim
        || weights.hidden_b.len() != hidden_dim
        || weights.output_w.len() != num_chains * hidden_dim
        || weights.output_b.len() != num_chains
    {
        return None;
    }

    Some(weights)
}

fn init_named_domain_mlp(
    stems: &[(&str, Option<&str>)],
    num_chains: usize,
) -> Option<ReorderMlpWeights> {
    stems
        .iter()
        .find_map(|(stem, mask_stem)| try_load_mlp_from_stem(stem, *mask_stem, num_chains))
}

fn get_reorder_mlp() -> &'static Option<ReorderMlpWeights> {
    REORDER_MLP.get_or_init(init_reorder_mlp)
}

fn get_text_bin_mlp() -> &'static Option<ReorderMlpWeights> {
    TEXT_BIN_MLP.get_or_init(|| {
        let dir = reorder_weights_dir();
        let result = init_named_domain_mlp(
            &[
                (
                    "text_bin_reorder_layer",
                    Some("text_bin_reorder_present_classes"),
                ),
                ("text_reorder_layer", Some("text_reorder_present_classes")),
            ],
            text_chain_recipes().len(),
        );
        match &result {
            Some(_) => eprintln!("[reorder] text/bin MLP loaded from '{dir}'"),
            None => eprintln!("[reorder] text/bin MLP not found in '{dir}' (looked for text_bin_reorder_layer / text_reorder_layer weights)"),
        }
        result
    })
}

fn get_media_mlp() -> &'static Option<ReorderMlpWeights> {
    MEDIA_MLP.get_or_init(|| {
        let dir = reorder_weights_dir();
        let result = init_named_domain_mlp(
            &[
                ("media_reorder_layer", Some("media_reorder_present_classes")),
                ("image_reorder_layer", Some("image_reorder_present_classes")),
            ],
            media_chain_recipes().len(),
        );
        match &result {
            Some(_) => eprintln!("[reorder] media MLP loaded from '{dir}'"),
            None => eprintln!("[reorder] media MLP not found in '{dir}' (looked for media_reorder_layer / image_reorder_layer weights)"),
        }
        result
    })
}

/// Compute 32-dimensional feature vector for the trained MLP.
///
/// Features match the Python training pipeline exactly.
fn compute_mlp_features(data: &[u8]) -> [f32; REORDER_INPUT_DIM] {
    let n = data.len() as f32;
    if n == 0.0 {
        return [0.0; REORDER_INPUT_DIM];
    }

    let mut feat = [0.0f32; REORDER_INPUT_DIM];

    // Byte histogram
    let mut hist = [0u32; 256];
    for &b in data {
        hist[b as usize] += 1;
    }

    // 0: byte entropy
    let mut entropy = 0.0f64;
    for &c in &hist {
        if c > 0 {
            let p = c as f64 / data.len() as f64;
            entropy -= p * p.log2();
        }
    }
    feat[0] = entropy as f32 / 8.0; // normalize to [0, 1]

    // 1: run density (fraction of bytes in runs >= 2)
    let mut run_bytes = 0u32;
    let mut i = 0;
    while i < data.len() {
        let mut j = i + 1;
        while j < data.len() && data[j] == data[i] {
            j += 1;
        }
        if j - i >= 2 {
            run_bytes += (j - i) as u32;
        }
        i = j;
    }
    feat[1] = run_bytes as f32 / n;

    // 2: histogram variance
    let mean = data.len() as f64 / 256.0;
    let var: f64 = hist
        .iter()
        .map(|&c| {
            let d = c as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / 256.0;
    feat[2] = (var.sqrt() / (data.len() as f64)).min(1.0) as f32;

    // 3: bigram variance (sampled for speed)
    let sample_step = (data.len() / 1024).max(1);
    let mut bigram_hist = [0u32; 256];
    for idx in (0..data.len().saturating_sub(1)).step_by(sample_step) {
        bigram_hist[data[idx] as usize] += 1;
    }
    let bmean = bigram_hist.iter().sum::<u32>() as f64 / 256.0;
    let bvar: f64 = bigram_hist
        .iter()
        .map(|&c| {
            let d = c as f64 - bmean;
            d * d
        })
        .sum::<f64>()
        / 256.0;
    feat[3] = (bvar.sqrt() / (data.len() as f64 / sample_step as f64)).min(1.0) as f32;

    // 4: ascii ratio
    let ascii = data
        .iter()
        .filter(|&&b| (b >= 32 && b < 127) || b == b'\n' || b == b'\t' || b == b'\r')
        .count();
    feat[4] = ascii as f32 / n;

    // 5: BWT benefit estimate (heuristic)
    let unique = hist.iter().filter(|&&c| c > 0).count();
    let max_e = (unique as f64).log2();
    let e_ratio = if max_e > 0.0 { entropy / max_e } else { 1.0 };
    feat[5] = (feat[1] as f64 * (1.0 - e_ratio)) as f32;

    // 6: zero byte density
    feat[6] = hist[0] as f32 / n;

    // 7: high byte density (>= 0x80)
    let high = data.iter().filter(|&&b| b >= 128).count();
    feat[7] = high as f32 / n;

    // 8: unique byte ratio
    feat[8] = unique as f32 / 256.0;

    // 9: repetition ratio (1 - unique_ratio)
    feat[9] = 1.0 - feat[8];

    // 10: first byte (normalized)
    feat[10] = data[0] as f32 / 255.0;

    // 11: last byte (normalized)
    feat[11] = data[data.len() - 1] as f32 / 255.0;

    // 12-15: byte histogram moments (coarsened to 4 bins)
    for bin in 0..4 {
        let start = bin * 64;
        let end = (bin + 1) * 64;
        let count: u32 = hist[start..end].iter().sum();
        feat[12 + bin] = count as f32 / n;
    }

    // 16-23: coarsened histogram (8 bins)
    for bin in 0..8 {
        let start = bin * 32;
        let end = (bin + 1) * 32;
        let count: u32 = hist[start..end].iter().sum();
        feat[16 + bin] = count as f32 / n;
    }

    // 24: longest run length (normalized)
    let mut longest_run = 0u32;
    i = 0;
    while i < data.len() {
        let mut j = i + 1;
        while j < data.len() && data[j] == data[i] {
            j += 1;
        }
        longest_run = longest_run.max((j - i) as u32);
        i = j;
    }
    feat[24] = (longest_run as f32 / n).min(1.0);

    // 25: number of distinct bytes / 256
    feat[25] = unique as f32 / 256.0;

    // 26-29: byte value statistics
    let byte_sum: u64 = data.iter().map(|&b| b as u64).sum();
    let byte_mean = byte_sum as f32 / n;
    feat[26] = byte_mean / 255.0;
    let byte_var: f32 = data
        .iter()
        .map(|&b| {
            let d = b as f32 - byte_mean;
            d * d
        })
        .sum::<f32>()
        / n;
    feat[27] = (byte_var.sqrt() / 255.0).min(1.0);
    feat[28] = (*data.iter().min().unwrap()) as f32 / 255.0;
    feat[29] = (*data.iter().max().unwrap()) as f32 / 255.0;

    // 30: block size (log scale, normalized)
    feat[30] = (n.log2() / 25.0).min(1.0); // 2^25 = 33M

    // 31: number of runs / n (inverse of run density)
    let mut num_runs = 0u32;
    i = 0;
    while i < data.len() {
        let mut j = i + 1;
        while j < data.len() && data[j] == data[i] {
            j += 1;
        }
        num_runs += 1;
        i = j;
    }
    feat[31] = num_runs as f32 / n;

    // 32: H1 (bigram conditional entropy) / 8.0
    // H1 = H(bigram_joint) - H(context)
    {
        let mut bigram = [[0u32; 256]; 256];
        for w in data.windows(2) {
            bigram[w[0] as usize][w[1] as usize] += 1;
        }
        let n_pairs = (data.len() - 1) as f64;
        if n_pairs > 0.0 {
            let mut h_joint = 0.0f64;
            let mut context_counts = [0u32; 256];
            for a in 0..256 {
                for b in 0..256 {
                    let c = bigram[a][b];
                    if c > 0 {
                        let p = c as f64 / n_pairs;
                        h_joint -= p * p.log2();
                        context_counts[a] += c;
                    }
                }
            }
            let mut h_context = 0.0f64;
            for &c in &context_counts {
                if c > 0 {
                    let p = c as f64 / n_pairs;
                    h_context -= p * p.log2();
                }
            }
            feat[32] = ((h_joint - h_context) / 8.0) as f32;
        }
    }

    // 33: H2 (trigram conditional entropy) / 8.0
    // H2 = H(trigram_joint) - H(bigram_joint_of_prefixes)
    {
        use std::collections::HashMap;
        let n_tri = data.len().saturating_sub(2);
        if n_tri > 0 {
            let mut tri_counts: HashMap<(u8, u8, u8), u32> = HashMap::new();
            let mut bi_counts: HashMap<(u8, u8), u32> = HashMap::new();
            for w in data.windows(3) {
                *tri_counts.entry((w[0], w[1], w[2])).or_insert(0) += 1;
            }
            for w in data.windows(2) {
                *bi_counts.entry((w[0], w[1])).or_insert(0) += 1;
            }
            let n_tri_f = n_tri as f64;
            let n_bi_f = (data.len() - 1) as f64;
            let mut h_tri = 0.0f64;
            for &c in tri_counts.values() {
                let p = c as f64 / n_tri_f;
                h_tri -= p * p.log2();
            }
            let mut h_bi = 0.0f64;
            for &c in bi_counts.values() {
                let p = c as f64 / n_bi_f;
                h_bi -= p * p.log2();
            }
            feat[33] = ((h_tri - h_bi) / 8.0) as f32;
        }
    }

    feat
}

pub fn extract_mlp_features(data: &[u8]) -> [f32; REORDER_INPUT_DIM] {
    compute_mlp_features(data)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn mlp_predict(features: &[f32; REORDER_INPUT_DIM], mlp: &ReorderMlpWeights) -> Vec<f32> {
    let mut hidden = vec![0.0f32; mlp.hidden_dim];
    let mut gated = vec![0.0f32; mlp.hidden_dim];

    for row_idx in 0..mlp.hidden_dim {
        let mut input_acc = mlp.input_b[row_idx];
        let mut gate_acc = mlp.gate_b[row_idx];
        let input_row = &mlp.input_w[row_idx * mlp.input_dim..(row_idx + 1) * mlp.input_dim];
        let gate_row = &mlp.gate_w[row_idx * mlp.input_dim..(row_idx + 1) * mlp.input_dim];
        for col_idx in 0..REORDER_INPUT_DIM {
            input_acc += input_row[col_idx] * features[col_idx];
            gate_acc += gate_row[col_idx] * features[col_idx];
        }
        // Weights at indices REORDER_INPUT_DIM..input_dim correspond to the
        // extra training features that don't exist at runtime — they are
        // effectively multiplied by 0.0 (zero-padded), so we skip them.
        hidden[row_idx] = silu(input_acc);
        gated[row_idx] = hidden[row_idx] * sigmoid(gate_acc);
    }

    for row_idx in 0..mlp.hidden_dim {
        let mut residual_acc = mlp.hidden_b[row_idx];
        let row = &mlp.hidden_w[row_idx * mlp.hidden_dim..(row_idx + 1) * mlp.hidden_dim];
        for col_idx in 0..mlp.hidden_dim {
            residual_acc += row[col_idx] * gated[col_idx];
        }
        gated[row_idx] += silu(residual_acc);
    }

    let num_chains = mlp.output_b.len();
    let mut logits = vec![0.0f32; num_chains];
    for row_idx in 0..num_chains {
        let mut acc = mlp.output_b[row_idx];
        let row = &mlp.output_w[row_idx * mlp.hidden_dim..(row_idx + 1) * mlp.hidden_dim];
        for col_idx in 0..mlp.hidden_dim {
            acc += row[col_idx] * gated[col_idx];
        }
        logits[row_idx] = acc;
    }

    if !mlp.logit_mask.is_empty() {
        for (logit, &mask_val) in logits.iter_mut().zip(mlp.logit_mask.iter()) {
            *logit += mask_val;
        }
    }

    logits
}

fn select_actions_from_mlp(
    features: &[f32; REORDER_INPUT_DIM],
    mlp: &ReorderMlpWeights,
    recipes: &'static [&'static [TransformAction]],
) -> Vec<TransformAction> {
    let best_index = mlp_predict(features, mlp)
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
        .unwrap_or(0);
    recipes[best_index].to_vec()
}

/// Returns `true` when `data` is very likely near-random or encrypted:
///
/// - Detected as a glibc-style PRNG stream via the lagged recurrence check, or
/// - Byte entropy exceeds `7.9` bits/byte with a nearly flat histogram.
///
/// In both cases no transform can reduce entropy, so the identity chain is
/// always optimal.
fn is_likely_random_or_encrypted(data: &[u8]) -> bool {
    if data.len() < 64 {
        return false;
    }

    if analyze_glibc_random_bytes(data).is_confident_glibc_like() {
        return true;
    }

    let mut hist = [0u32; 256];
    for &b in data {
        hist[b as usize] += 1;
    }
    let n = data.len() as f64;
    let entropy: f64 = hist
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.log2()
        })
        .sum();

    entropy > 7.9
}

fn looks_like_riff_form(data: &[u8], form_type: &[u8]) -> bool {
    data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == form_type
}

fn looks_like_form_aiff(data: &[u8]) -> bool {
    data.len() >= 12 && &data[0..4] == b"FORM" && &data[8..12] == b"AIFF"
}

fn looks_like_iso_base_media(data: &[u8]) -> bool {
    if data.len() < 12 || &data[4..8] != b"ftyp" {
        return false;
    }

    let brand = &data[8..12];
    brand == b"isom"
        || brand == b"iso2"
        || brand == b"mp41"
        || brand == b"mp42"
        || brand == b"M4A "
        || brand == b"M4V "
        || brand == b"qt  "
        || brand == b"avif"
        || brand == b"heic"
        || brand == b"heix"
        || brand == b"hevc"
        || brand == b"mif1"
        || brand == b"msf1"
}

fn looks_like_precompressed_media_container(data: &[u8]) -> bool {
    data.starts_with(b"\x89PNG\r\n\x1a\n")
        || data.starts_with(b"\xff\xd8\xff")
        || data.starts_with(b"GIF87a")
        || data.starts_with(b"GIF89a")
        || data.starts_with(b"ID3")
        || data.starts_with(b"fLaC")
        || data.starts_with(b"OggS")
        || data.starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
        || looks_like_riff_form(data, b"AVI ")
        || looks_like_riff_form(data, b"WEBP")
        || looks_like_iso_base_media(data)
}

fn looks_like_media_container(data: &[u8]) -> bool {
    looks_like_precompressed_media_container(data)
        || data.starts_with(b"BM")
        || looks_like_riff_form(data, b"WAVE")
        || looks_like_form_aiff(data)
}

fn detect_reorder_domain(data: &[u8]) -> ReorderDomain {
    if looks_like_media_container(data) {
        return ReorderDomain::Media;
    }

    let features = BlockFeatures::extract(data);
    if matches!(features.block_type, BlockType::Text) && features.text_ratio >= 0.75 {
        return ReorderDomain::TextBinary;
    }

    let image_like =
        ColorTransform::should_apply(data) || RowPredictorTransformation::should_apply(data);
    let audio_like = StereoMidSideTransform::should_apply(data)
        && (Wavelet53Transformation::should_apply(data)
            || DeltaTransformation::should_apply_first_order(data));

    if image_like || audio_like {
        ReorderDomain::Media
    } else {
        ReorderDomain::TextBinary
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockType {
    Text,
    Binary,
    Mixed,
    Numerical,
    Repetitive,
}

#[derive(Debug, Clone)]
pub struct BlockFeatures {
    pub entropy: f64,
    pub histogram_variance: f64,
    pub run_density: f64,
    pub zero_density: f64,
    pub bwt_benefit_estimate: f64,
    pub text_ratio: f64,
    pub repetition_ratio: f64,
    pub block_type: BlockType,
}

impl BlockFeatures {
    pub fn extract(data: &[u8]) -> Self {
        if data.is_empty() {
            return Self {
                entropy: 0.0,
                histogram_variance: 0.0,
                run_density: 0.0,
                zero_density: 0.0,
                bwt_benefit_estimate: 0.0,
                text_ratio: 1.0,
                repetition_ratio: 0.0,
                block_type: BlockType::Text,
            };
        }

        let entropy = Self::compute_entropy(data);
        let histogram = Self::compute_histogram(data);
        let histogram_variance = Self::compute_histogram_variance(&histogram);
        let run_density = Self::compute_run_density(data);
        let zero_density = histogram[0] as f64 / data.len() as f64;
        let text_ratio = Self::compute_text_ratio(data);
        let repetition_ratio = Self::compute_repetition_ratio(data);
        let bwt_benefit_estimate = Self::estimate_bwt_benefit(data, &histogram);
        let block_type =
            Self::classify_block_type(entropy, text_ratio, run_density, repetition_ratio);

        Self {
            entropy,
            histogram_variance,
            run_density,
            zero_density,
            bwt_benefit_estimate,
            text_ratio,
            repetition_ratio,
            block_type,
        }
    }

    fn compute_entropy(data: &[u8]) -> f64 {
        let hist = Self::compute_histogram(data);
        let total = data.len() as f64;

        let mut entropy = 0.0;
        for &count in &hist {
            if count > 0 {
                let p = count as f64 / total;
                entropy -= p * p.log2();
            }
        }
        entropy
    }

    fn compute_histogram(data: &[u8]) -> [usize; 256] {
        let mut hist = [0usize; 256];
        for &b in data {
            hist[b as usize] += 1;
        }
        hist
    }

    fn compute_histogram_variance(hist: &[usize; 256]) -> f64 {
        let n = hist.len() as f64;
        let mean = hist.iter().sum::<usize>() as f64 / n;
        let variance = hist
            .iter()
            .map(|&count| {
                let d = count as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        variance
    }

    fn compute_run_density(data: &[u8]) -> f64 {
        if data.len() < 2 {
            return 0.0;
        }

        let mut runs = 1;
        for i in 1..data.len() {
            if data[i] != data[i - 1] {
                runs += 1;
            }
        }

        1.0 - (runs as f64 / data.len() as f64)
    }

    fn compute_text_ratio(data: &[u8]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }

        let text_chars = data
            .iter()
            .filter(|&&b| b >= 32 && b < 127 || b == b'\n' || b == b'\t' || b == b'\r')
            .count();

        text_chars as f64 / data.len() as f64
    }

    fn compute_repetition_ratio(data: &[u8]) -> f64 {
        if data.len() < 256 {
            return 0.0;
        }

        let hist = Self::compute_histogram(data);
        let unique = hist.iter().filter(|&&c| c > 0).count();
        let unique_ratio = unique as f64 / 256.0;

        1.0 - unique_ratio
    }

    fn estimate_bwt_benefit(data: &[u8], hist: &[usize; 256]) -> f64 {
        let unique_symbols = hist.iter().filter(|&&c| c > 0).count();

        let run_density = Self::compute_run_density(data);

        let entropy = Self::compute_entropy(data);
        let max_entropy = (unique_symbols as f64).log2();
        let entropy_ratio = if max_entropy > 0.0 {
            entropy / max_entropy
        } else {
            1.0
        };

        run_density * (1.0 - entropy_ratio)
    }

    fn classify_block_type(
        _entropy: f64,
        text_ratio: f64,
        run_density: f64,
        repetition_ratio: f64,
    ) -> BlockType {
        if repetition_ratio > 0.7 {
            return BlockType::Repetitive;
        }

        if text_ratio > 0.9 {
            return BlockType::Text;
        }

        if text_ratio < 0.3 {
            return BlockType::Binary;
        }

        if run_density > 0.5 {
            return BlockType::Numerical;
        }

        BlockType::Mixed
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransformAction {
    Bwt,
    Mtf,
    Rle,
    DeltaFirstOrder,
    DeltaSecondOrder,
    DeltaXor,
    Repair,
    Bpe,
    ColorYCoCg,
    RowPredictor,
    BytePlane,
    StereoMidSide,
    Wavelet53,
}

const CHAIN_IDENTITY: &[TransformAction] = &[];
const CHAIN_ROW_PREDICTOR: &[TransformAction] = &[TransformAction::RowPredictor];
const CHAIN_ROW_PREDICTOR_BYTE_PLANE: &[TransformAction] =
    &[TransformAction::RowPredictor, TransformAction::BytePlane];
const CHAIN_ROW_PREDICTOR_BWT_MTF: &[TransformAction] = &[
    TransformAction::RowPredictor,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_ROW_PREDICTOR_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::RowPredictor,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_ROW_PREDICTOR_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_ROW_PREDICTOR_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
#[allow(dead_code)]
const CHAIN_COLOR: &[TransformAction] = &[TransformAction::ColorYCoCg];
const CHAIN_COLOR_ROW: &[TransformAction] =
    &[TransformAction::ColorYCoCg, TransformAction::RowPredictor];
const CHAIN_COLOR_ROW_BYTE_PLANE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
];
const CHAIN_COLOR_ROW_BWT_MTF: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_COLOR_ROW_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_COLOR_ROW_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_COLOR_ROW_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_BYTE_PLANE: &[TransformAction] = &[TransformAction::BytePlane];
const CHAIN_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_WAVELET: &[TransformAction] = &[TransformAction::Wavelet53];
const CHAIN_WAVELET_BYTE_PLANE: &[TransformAction] =
    &[TransformAction::Wavelet53, TransformAction::BytePlane];
const CHAIN_WAVELET_BWT_MTF: &[TransformAction] = &[
    TransformAction::Wavelet53,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_WAVELET_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Wavelet53,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_WAVELET_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_WAVELET_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_COLOR_WAVELET_BP: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
];
const CHAIN_COLOR_WAVELET_BWT_MTF: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_COLOR_WAVELET_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_COLOR_WAVELET_BP_BWT_MTF: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_COLOR_WAVELET_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_DELTA_FIRST: &[TransformAction] = &[TransformAction::DeltaFirstOrder];
const CHAIN_DELTA_FIRST_BYTE_PLANE: &[TransformAction] =
    &[TransformAction::DeltaFirstOrder, TransformAction::BytePlane];
const CHAIN_DELTA_FIRST_BWT_MTF: &[TransformAction] = &[
    TransformAction::DeltaFirstOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_DELTA_FIRST_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::DeltaFirstOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_DELTA_FIRST_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::DeltaFirstOrder,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_DELTA_SECOND: &[TransformAction] = &[TransformAction::DeltaSecondOrder];
const CHAIN_DELTA_SECOND_BWT_MTF: &[TransformAction] = &[
    TransformAction::DeltaSecondOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_DELTA_SECOND_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::DeltaSecondOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_DELTA_XOR: &[TransformAction] = &[TransformAction::DeltaXor];
const CHAIN_DELTA_XOR_BWT_MTF: &[TransformAction] = &[
    TransformAction::DeltaXor,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_DELTA_XOR_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::DeltaXor,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_BPE: &[TransformAction] = &[TransformAction::Bpe];
const CHAIN_BPE_BWT_MTF: &[TransformAction] = &[
    TransformAction::Bpe,
    TransformAction::Bwt,
    TransformAction::Mtf,
];
const CHAIN_BPE_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Bpe,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];

const CHAIN_BPE_DELTA_FIRST_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Bpe,
    TransformAction::DeltaFirstOrder,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
const CHAIN_BPE_DELTA_XOR_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Bpe,
    TransformAction::DeltaXor,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];

#[allow(dead_code)]
const CHAIN_BWT: &[TransformAction] = &[TransformAction::Bwt];
const CHAIN_BWT_MTF: &[TransformAction] = &[TransformAction::Bwt, TransformAction::Mtf];
const CHAIN_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];
#[allow(dead_code)]
const CHAIN_STEREO: &[TransformAction] = &[TransformAction::StereoMidSide];
#[allow(dead_code)]
const CHAIN_STEREO_DELTA_FIRST: &[TransformAction] = &[
    TransformAction::StereoMidSide,
    TransformAction::DeltaFirstOrder,
];
#[allow(dead_code)]
const CHAIN_STEREO_DELTA_FIRST_BYTE_PLANE: &[TransformAction] = &[
    TransformAction::StereoMidSide,
    TransformAction::DeltaFirstOrder,
    TransformAction::BytePlane,
];
#[allow(dead_code)]
const CHAIN_STEREO_WAVELET: &[TransformAction] =
    &[TransformAction::StereoMidSide, TransformAction::Wavelet53];
#[allow(dead_code)]
const CHAIN_STEREO_WAVELET_BYTE_PLANE: &[TransformAction] = &[
    TransformAction::StereoMidSide,
    TransformAction::Wavelet53,
    TransformAction::BytePlane,
];
const CHAIN_COLOR_ROW_DELTA_FIRST_BP_BWT_MTF_RLE: &[TransformAction] = &[
    TransformAction::ColorYCoCg,
    TransformAction::RowPredictor,
    TransformAction::DeltaFirstOrder,
    TransformAction::BytePlane,
    TransformAction::Bwt,
    TransformAction::Mtf,
    TransformAction::Rle,
];

fn text_chain_recipes() -> &'static [&'static [TransformAction]] {
    &[
        CHAIN_IDENTITY,                    // 0: identity
        CHAIN_BWT_MTF,                     // 1: bwt → mtf
        CHAIN_BWT_MTF_RLE,                 // 2: bwt → mtf → rle
        CHAIN_DELTA_FIRST,                 // 3: delta 1st
        CHAIN_DELTA_FIRST_BWT_MTF,         // 4: delta 1st → bwt → mtf
        CHAIN_DELTA_FIRST_BWT_MTF_RLE,     // 5: delta 1st → bwt → mtf → rle
        CHAIN_DELTA_XOR,                   // 6: delta XOR
        CHAIN_DELTA_XOR_BWT_MTF,           // 7: delta XOR → bwt → mtf
        CHAIN_DELTA_XOR_BWT_MTF_RLE,       // 8: delta XOR → bwt → mtf → rle
        CHAIN_DELTA_SECOND,                // 9: delta 2nd
        CHAIN_DELTA_SECOND_BWT_MTF,        // 10: delta 2nd → bwt → mtf
        CHAIN_DELTA_SECOND_BWT_MTF_RLE,    // 11: delta 2nd → bwt → mtf → rle
        CHAIN_BPE,                         // 12: bpe
        CHAIN_BPE_BWT_MTF,                 // 13: bpe → bwt → mtf
        CHAIN_BPE_BWT_MTF_RLE,             // 14: bpe → bwt → mtf → rle
        CHAIN_BPE_DELTA_FIRST_BWT_MTF_RLE, // 15: bpe → delta → bwt → mtf → rle
        CHAIN_BPE_DELTA_FIRST_BWT_MTF_RLE, // 17: bpe → delta → bwt → mtf → rle (maps same as 15)
        CHAIN_BPE_DELTA_XOR_BWT_MTF_RLE,   // 18: bpe → delta XOR → bwt → mtf → rle
    ]
}

fn image_chain_recipes() -> &'static [&'static [TransformAction]] {
    &[
        CHAIN_IDENTITY,                             // 0: identity
        CHAIN_ROW_PREDICTOR,                        // 1: row_predictor
        CHAIN_ROW_PREDICTOR_BYTE_PLANE,             // 2: row → byte_plane
        CHAIN_ROW_PREDICTOR_BWT_MTF,                // 3: row → bwt → mtf
        CHAIN_ROW_PREDICTOR_BWT_MTF_RLE,            // 4: row → bwt → mtf → rle
        CHAIN_ROW_PREDICTOR_BP_BWT_MTF,             // 5: row → bp → bwt → mtf
        CHAIN_ROW_PREDICTOR_BP_BWT_MTF_RLE,         // 6: row → bp → bwt → mtf → rle
        CHAIN_COLOR_ROW,                            // 7: color → row
        CHAIN_COLOR_ROW_BYTE_PLANE,                 // 8: color → row → bp
        CHAIN_COLOR_ROW_BWT_MTF,                    // 9: color → row → bwt → mtf
        CHAIN_COLOR_ROW_BWT_MTF_RLE,                // 10: color → row → bwt → mtf → rle
        CHAIN_COLOR_ROW_BP_BWT_MTF,                 // 11: color → row → bp → bwt → mtf
        CHAIN_COLOR_ROW_BP_BWT_MTF_RLE,             // 12: color → row → bp → bwt → mtf → rle
        CHAIN_BYTE_PLANE,                           // 13: byte_plane
        CHAIN_BP_BWT_MTF,                           // 14: bp → bwt → mtf
        CHAIN_BP_BWT_MTF_RLE,                       // 15: bp → bwt → mtf → rle
        CHAIN_WAVELET,                              // 16: wavelet
        CHAIN_WAVELET_BYTE_PLANE,                   // 17: wavelet → bp
        CHAIN_WAVELET_BWT_MTF,                      // 18: wavelet → bwt → mtf
        CHAIN_WAVELET_BWT_MTF_RLE,                  // 19: wavelet → bwt → mtf → rle
        CHAIN_WAVELET_BP_BWT_MTF,                   // 20: wavelet → bp → bwt → mtf
        CHAIN_WAVELET_BP_BWT_MTF_RLE,               // 21: wavelet → bp → bwt → mtf → rle
        CHAIN_COLOR_WAVELET_BP,                     // 22: color → wavelet → bp
        CHAIN_COLOR_WAVELET_BWT_MTF,                // 23: color → wavelet → bwt → mtf
        CHAIN_COLOR_WAVELET_BWT_MTF_RLE,            // 24: color → wavelet → bwt → mtf → rle
        CHAIN_COLOR_WAVELET_BP_BWT_MTF,             // 25: color → wavelet → bp → bwt → mtf
        CHAIN_COLOR_WAVELET_BP_BWT_MTF_RLE,         // 26: color → wavelet → bp → bwt → mtf → rle
        CHAIN_DELTA_FIRST,                          // 27: delta
        CHAIN_DELTA_FIRST_BYTE_PLANE,               // 28: delta → bp
        CHAIN_DELTA_FIRST_BWT_MTF,                  // 29: delta → bwt → mtf
        CHAIN_DELTA_FIRST_BWT_MTF_RLE,              // 30: delta → bwt → mtf → rle
        CHAIN_DELTA_FIRST_BP_BWT_MTF_RLE,           // 31: delta → bp → bwt → mtf → rle
        CHAIN_COLOR_ROW_DELTA_FIRST_BP_BWT_MTF_RLE, // 32: full pipeline (7)
    ]
}

fn media_chain_recipes() -> &'static [&'static [TransformAction]] {
    image_chain_recipes()
}

pub fn media_transform_chain_recipes() -> &'static [&'static [TransformAction]] {
    media_chain_recipes()
}

fn reorder_chain_recipes() -> &'static [&'static [TransformAction]] {
    text_chain_recipes()
}

pub fn format_transform_actions(actions: &[TransformAction]) -> String {
    if actions.is_empty() {
        "Identity".to_string()
    } else {
        actions
            .iter()
            .map(|action| format!("{action:?}"))
            .collect::<Vec<_>>()
            .join(" → ")
    }
}

#[derive(Debug, Clone)]
pub struct TransformPolicy {
    pub actions: Vec<TransformAction>,
}

impl TransformPolicy {
    pub fn new(actions: Vec<TransformAction>) -> Self {
        Self { actions }
    }

    /// Select transforms using the trained MLP if weights are available,
    /// falling back to the heuristic policy otherwise.
    pub fn select(features: &BlockFeatures) -> Self {
        Self::select_heuristic(features)
    }

    fn select_heuristic_from_data(data: &[u8], features: &BlockFeatures) -> Self {
        let mut actions = Vec::new();

        if ColorTransform::should_apply(data) {
            actions.push(TransformAction::ColorYCoCg);
            if RowPredictorTransformation::should_apply(data) {
                actions.push(TransformAction::RowPredictor);
            }
            if BytePlaneTransform::should_apply(data) {
                actions.push(TransformAction::BytePlane);
            }
            return Self { actions };
        }

        if StereoMidSideTransform::should_apply(data) {
            actions.push(TransformAction::StereoMidSide);
            if DeltaTransformation::should_apply_first_order(data) {
                actions.push(TransformAction::DeltaFirstOrder);
            }
            if Wavelet53Transformation::should_apply(data) {
                actions.push(TransformAction::Wavelet53);
            }
            if BytePlaneTransform::should_apply(data) {
                actions.push(TransformAction::BytePlane);
            }
            return Self { actions };
        }

        if RowPredictorTransformation::should_apply(data) {
            actions.push(TransformAction::RowPredictor);
            if BytePlaneTransform::should_apply(data) {
                actions.push(TransformAction::BytePlane);
            }
            return Self { actions };
        }

        if Wavelet53Transformation::should_apply(data) {
            actions.push(TransformAction::Wavelet53);
            if BytePlaneTransform::should_apply(data) {
                actions.push(TransformAction::BytePlane);
            }
            return Self { actions };
        }

        Self::select_heuristic(features)
    }

    /// Select transforms using the trained MLP from raw block data.
    ///
    /// This is the primary selection method when trained weights are available.
    /// Falls back to heuristic if MLP weights are not loaded.
    pub fn select_from_data(data: &[u8], features: &BlockFeatures) -> Self {
        if looks_like_precompressed_media_container(data) {
            eprintln!("[reorder] precompressed media container detected — using Identity");
            return Self {
                actions: Vec::new(),
            };
        }

        if is_likely_random_or_encrypted(data) {
            eprintln!(
                "[reorder] near-random / encrypted data detected (entropy>{:.2}) — using Identity",
                features.entropy
            );
            return Self {
                actions: Vec::new(),
            };
        }

        let mlp_feats = compute_mlp_features(data);
        let domain = detect_reorder_domain(data);
        eprintln!(
            "[reorder] domain={:?}, block_type={:?}, entropy={:.3}, text_ratio={:.3}",
            domain, features.block_type, features.entropy, features.text_ratio
        );

        match domain {
            ReorderDomain::Media => {
                if let Some(mlp) = get_media_mlp() {
                    let actions = select_actions_from_mlp(&mlp_feats, mlp, media_chain_recipes());
                    eprintln!("[reorder] media MLP selected: {:?}", actions);
                    return Self { actions };
                }
                eprintln!("[reorder] media MLP weights not found — will try fallback");
            }
            ReorderDomain::TextBinary => {
                if let Some(mlp) = get_text_bin_mlp() {
                    let actions = select_actions_from_mlp(&mlp_feats, mlp, text_chain_recipes());
                    eprintln!("[reorder] text/bin MLP selected: {:?}", actions);
                    return Self { actions };
                }
                eprintln!("[reorder] text/bin MLP weights not found — will try fallback");
            }
        }

        if let Some(mlp) = get_reorder_mlp() {
            let mlp_feats = compute_mlp_features(data);
            let actions = select_actions_from_mlp(&mlp_feats, mlp, reorder_chain_recipes());
            eprintln!("[reorder] generic reorder MLP selected: {:?}", actions);
            return Self { actions };
        }

        eprintln!("[reorder] no MLP weights available — using heuristic fallback");
        Self::select_heuristic_from_data(data, features)
    }

    /// Select transforms using heuristic rules (no trained model).
    pub fn select_heuristic(features: &BlockFeatures) -> Self {
        let mut actions = Vec::new();

        match features.block_type {
            BlockType::Text => {
                actions.push(TransformAction::Bwt);
                actions.push(TransformAction::Mtf);
                if features.run_density > 0.3 {
                    actions.push(TransformAction::Rle);
                }
                if features.entropy < 6.0 {
                    actions.push(TransformAction::Bpe);
                }
            }
            BlockType::Binary => {
                if features.bwt_benefit_estimate > 0.3 {
                    actions.push(TransformAction::Bwt);
                    actions.push(TransformAction::Mtf);
                    if features.run_density > 0.4 {
                        actions.push(TransformAction::Rle);
                    }
                }
                if features.repetition_ratio > 0.3 {
                    actions.push(TransformAction::Repair);
                }
            }
            BlockType::Numerical => {
                if features.run_density > 0.5 && features.zero_density < 0.3 {
                    actions.push(TransformAction::DeltaFirstOrder);
                }
                actions.push(TransformAction::Bwt);
                actions.push(TransformAction::Mtf);
            }
            BlockType::Repetitive => {
                actions.push(TransformAction::Repair);
                actions.push(TransformAction::Bwt);
                actions.push(TransformAction::Mtf);
                actions.push(TransformAction::Rle);
            }
            BlockType::Mixed => {
                if features.bwt_benefit_estimate > 0.2 {
                    actions.push(TransformAction::Bwt);
                    actions.push(TransformAction::Mtf);
                }
                if features.run_density > 0.4 {
                    actions.push(TransformAction::Rle);
                }
            }
        }

        Self { actions }
    }

    pub fn to_transformations(&self) -> Vec<Box<dyn Transformation>> {
        self.actions
            .iter()
            .map(|action| match action {
                TransformAction::Bwt => {
                    Box::new(BwtM03Transformation {}) as Box<dyn Transformation>
                }
                TransformAction::Mtf => Box::new(MtfTransformation {}) as Box<dyn Transformation>,
                TransformAction::Rle => Box::new(RleTransformation {}) as Box<dyn Transformation>,
                TransformAction::DeltaFirstOrder => {
                    Box::new(DeltaTransformation::first_order()) as Box<dyn Transformation>
                }
                TransformAction::DeltaSecondOrder => {
                    Box::new(DeltaTransformation::second_order()) as Box<dyn Transformation>
                }
                TransformAction::DeltaXor => {
                    Box::new(DeltaTransformation::xor()) as Box<dyn Transformation>
                }
                TransformAction::Repair => {
                    Box::new(RepairTransformation {}) as Box<dyn Transformation>
                }
                TransformAction::Bpe => {
                    Box::new(BpeTransformation::new()) as Box<dyn Transformation>
                }
                TransformAction::ColorYCoCg => {
                    Box::new(ColorTransform {}) as Box<dyn Transformation>
                }
                TransformAction::RowPredictor => {
                    Box::new(RowPredictorTransformation {}) as Box<dyn Transformation>
                }
                TransformAction::BytePlane => {
                    Box::new(BytePlaneTransform {}) as Box<dyn Transformation>
                }
                TransformAction::StereoMidSide => {
                    Box::new(StereoMidSideTransform {}) as Box<dyn Transformation>
                }
                TransformAction::Wavelet53 => {
                    Box::new(Wavelet53Transformation {}) as Box<dyn Transformation>
                }
            })
            .collect()
    }
}

pub fn select_transformations(data: &[u8]) -> Vec<TransformAction> {
    let features = BlockFeatures::extract(data);
    let policy = TransformPolicy::select_from_data(data, &features);
    policy.actions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compress::compress_silent, decompress::decompress_silent, model::ModelKind};
    use std::{fs, path::PathBuf};

    fn fixture_path(relative: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative)
    }

    #[test]
    fn test_feature_extraction_text() {
        let text = b"Hello, world! This is a test of the text classification.";
        let features = BlockFeatures::extract(text);

        assert!(features.text_ratio > 0.9);
        assert_eq!(features.block_type, BlockType::Text);
    }

    #[test]
    fn test_feature_extraction_binary() {
        let binary: Vec<u8> = (0..=255).filter(|&b| b < 32 || b >= 127).collect();
        let features = BlockFeatures::extract(&binary);

        assert!(features.text_ratio < 0.1);
    }

    #[test]
    fn test_feature_extraction_repetitive() {
        let repetitive: Vec<u8> = b"ab".iter().copied().cycle().take(1024).collect();
        let features = BlockFeatures::extract(&repetitive);

        assert!(features.repetition_ratio > 0.5);
        assert_eq!(features.block_type, BlockType::Repetitive);
    }

    #[test]
    fn test_entropy_calculation() {
        let uniform: Vec<u8> = vec![0; 100];
        let uniform_entropy = BlockFeatures::compute_entropy(&uniform);
        assert!(uniform_entropy < 0.01);

        let random: Vec<u8> = (0..=255).cycle().take(256).collect();
        let random_entropy = BlockFeatures::compute_entropy(&random);
        assert!(random_entropy > 7.0);
    }

    #[test]
    fn test_policy_selection_text() {
        let text = b"the quick brown fox jumps over the lazy dog. ".repeat(10);
        let features = BlockFeatures::extract(&text);
        let policy = TransformPolicy::select(&features);

        assert!(policy.actions.contains(&TransformAction::Bwt));
        assert!(policy.actions.contains(&TransformAction::Mtf));
    }

    #[test]
    fn test_policy_selection_repetitive() {
        let repetitive: Vec<u8> = b"ab".iter().copied().cycle().take(1024).collect();
        let features = BlockFeatures::extract(&repetitive);
        let policy = TransformPolicy::select(&features);

        assert!(policy.actions.contains(&TransformAction::Repair));
    }

    #[test]
    fn test_to_transformations() {
        let policy = TransformPolicy::new(vec![
            TransformAction::Bwt,
            TransformAction::Mtf,
            TransformAction::Rle,
        ]);

        let transforms = policy.to_transformations();
        assert_eq!(transforms.len(), 3);
    }

    #[test]
    fn test_policy_selection_image_like() {
        let image_like: Vec<u8> = (0u8..128)
            .flat_map(|value| [value, value.wrapping_mul(2), 255u8.wrapping_sub(value)])
            .collect();
        let actions = select_transformations(&image_like);
        assert!(
            actions.contains(&TransformAction::ColorYCoCg)
                || actions.contains(&TransformAction::RowPredictor)
        );
    }

    #[test]
    fn test_detect_reorder_domain_text_binary() {
        let text = b"the quick brown fox jumps over the lazy dog";
        assert_eq!(detect_reorder_domain(text), ReorderDomain::TextBinary);
    }

    #[test]
    fn test_detect_reorder_domain_media_signature() {
        let mut wav_like = b"RIFF".to_vec();
        wav_like.extend_from_slice(&[0, 0, 0, 0]);
        wav_like.extend_from_slice(b"WAVE");
        wav_like.extend(std::iter::repeat_n(0u8, 64));
        assert_eq!(detect_reorder_domain(&wav_like), ReorderDomain::Media);
    }

    #[test]
    fn test_precompressed_media_bypass_does_not_match_bmp() {
        let mut bmp_like = b"BM".to_vec();
        bmp_like.extend(std::iter::repeat_n(0u8, 64));
        assert!(!looks_like_precompressed_media_container(&bmp_like));
    }

    #[test]
    fn test_select_transformations_png_signature_uses_identity() {
        let mut png_like = b"\x89PNG\r\n\x1a\n".to_vec();
        png_like.extend_from_slice(&[0, 0, 0, 13]);
        png_like.extend_from_slice(b"IHDR");
        png_like.extend(std::iter::repeat_n(0u8, 64));

        assert!(select_transformations(&png_like).is_empty());
    }

    #[test]
    fn test_select_transformations_webp_signature_uses_identity() {
        let mut webp_like = b"RIFF".to_vec();
        webp_like.extend_from_slice(&[0, 0, 0, 0]);
        webp_like.extend_from_slice(b"WEBP");
        webp_like.extend(std::iter::repeat_n(0u8, 64));

        assert!(select_transformations(&webp_like).is_empty());
    }

    #[test]
    fn test_detect_reorder_domain_stereo_audio_like() {
        let audio_like: Vec<u8> = (0i16..128)
            .flat_map(|sample| {
                let left = sample.wrapping_mul(4).to_le_bytes();
                let right = sample.wrapping_mul(4).wrapping_add(1).to_le_bytes();
                [left[0], left[1], right[0], right[1]]
            })
            .collect();
        assert_eq!(detect_reorder_domain(&audio_like), ReorderDomain::Media);
    }

    #[test]
    #[ignore = "smoke test against real text and media corpus inputs"]
    fn smoke_two_head_routing_roundtrip_real_inputs() {
        let text_path = fixture_path("train-data/dickens");
        let media_path = fixture_path("train-data-images/images/kodak/24.png");

        let text = fs::read(&text_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", text_path.display()));
        let media = fs::read(&media_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", media_path.display()));

        let text_features = BlockFeatures::extract(&text);
        let media_features = BlockFeatures::extract(&media);

        assert_eq!(detect_reorder_domain(&text), ReorderDomain::TextBinary);
        assert_eq!(detect_reorder_domain(&media), ReorderDomain::Media);

        let text_policy = TransformPolicy::select_from_data(&text, &text_features);
        let media_policy = TransformPolicy::select_from_data(&media, &media_features);

        eprintln!("text sample: {}", text_path.display());
        eprintln!("text actions: {:?}", text_policy.actions);
        eprintln!("media sample: {}", media_path.display());
        eprintln!("media actions: {:?}", media_policy.actions);

        for (label, data, actions) in [
            ("text", text.as_slice(), text_policy.actions.as_slice()),
            ("media", media.as_slice(), media_policy.actions.as_slice()),
        ] {
            let policy = TransformPolicy::new(actions.to_vec());
            let boxed = policy.to_transformations();
            let refs: Vec<&dyn Transformation> = boxed.iter().map(|t| t.as_ref()).collect();
            let compressed = compress_silent(data, ModelKind::Order0Adaptive, &refs)
                .unwrap_or_else(|e| panic!("{label} compression failed: {e}"));
            let decompressed = decompress_silent(&compressed)
                .unwrap_or_else(|e| panic!("{label} decompression failed: {e}"));
            assert_eq!(decompressed, data, "{label} roundtrip mismatch");
        }
    }
}

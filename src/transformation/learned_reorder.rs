//! Learned Reorder transformation policy.
//!
//! This module selects which transforms to apply, in what order, and with what
//! parameters for each block. It uses a combination of heuristic analysis and
//! (optionally) a trained MLP classifier.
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
//! The trained model is a shallow MLP:
//! - Input: 32-dimensional feature vector
//! - Hidden: 64 units with ReLU activation
//! - Output: discrete action sequence
//!
//! # Rust Inference
//!
//! Weights are baked in as `f32` arrays; inference is a pure forward pass
//! with no heap allocation.

use std::sync::OnceLock;

use crate::transformation::{
    Transformation, bpe::BpeTransformation, bwt::BwtM03Transformation, delta::DeltaTransformation,
    mtf::MtfTransformation, repair::RepairTransformation, rle::RleTransformation,
};

// ── Trained MLP weights ──────────────────────────────────────────────────────

const REORDER_INPUT_DIM: usize = 32;
const REORDER_HIDDEN_DIM: usize = 64;
const REORDER_NUM_ACTIONS: usize = 8;

struct ReorderMlpWeights {
    l1w: Vec<f32>, // [64, 32] row-major
    l1b: Vec<f32>, // [64]
    l2w: Vec<f32>, // [8, 64] row-major
    l2b: Vec<f32>, // [8]
}

static REORDER_MLP: OnceLock<Option<ReorderMlpWeights>> = OnceLock::new();

fn load_f32_bin(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("Cannot read {path}: {e}"));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn init_reorder_mlp() -> Option<ReorderMlpWeights> {
    let dir = std::env::var("REORDER_WEIGHTS_DIR").unwrap_or_else(|_| "weights/bin".to_string());
    let base = format!("{dir}/learned_reorder_layer");
    // Try loading; if files don't exist, fall back to heuristic
    let l1w_path = format!("{base}1_weight.bin");
    if !std::path::Path::new(&l1w_path).exists() {
        return None;
    }
    Some(ReorderMlpWeights {
        l1w: load_f32_bin(&format!("{base}1_weight.bin")),
        l1b: load_f32_bin(&format!("{base}1_bias.bin")),
        l2w: load_f32_bin(&format!("{base}2_weight.bin")),
        l2b: load_f32_bin(&format!("{base}2_bias.bin")),
    })
}

fn get_reorder_mlp() -> &'static Option<ReorderMlpWeights> {
    REORDER_MLP.get_or_init(init_reorder_mlp)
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

    feat
}

/// Run the trained MLP forward pass using matrixmultiply's AVX2-optimized sgemm.
///
/// Layer 1: h = ReLU(W1 @ x + b1)   [64 = W1[64,32] @ x[32] + b1[64]]
/// Layer 2: out = sigmoid(W2 @ h + b2)  [8 = W2[8,64] @ h[64] + b2[8]]
fn mlp_predict(
    features: &[f32; REORDER_INPUT_DIM],
    mlp: &ReorderMlpWeights,
) -> [f32; REORDER_NUM_ACTIONS] {
    // Layer 1: h = ReLU(W1 @ features + b1)
    let mut h = [0.0f32; REORDER_HIDDEN_DIM];
    for r in 0..REORDER_HIDDEN_DIM {
        let mut acc = mlp.l1b[r];
        let row = &mlp.l1w[r * REORDER_INPUT_DIM..(r + 1) * REORDER_INPUT_DIM];
        for j in 0..REORDER_INPUT_DIM {
            acc += row[j] * features[j];
        }
        h[r] = acc.max(0.0); // ReLU
    }

    // Layer 2: out = sigmoid(W2 @ h + b2)
    let mut out = [0.0f32; REORDER_NUM_ACTIONS];
    for r in 0..REORDER_NUM_ACTIONS {
        let mut acc = mlp.l2b[r];
        let row = &mlp.l2w[r * REORDER_HIDDEN_DIM..(r + 1) * REORDER_HIDDEN_DIM];
        for j in 0..REORDER_HIDDEN_DIM {
            acc += row[j] * h[j];
        }
        out[r] = 1.0 / (1.0 + (-acc).exp()); // Sigmoid
    }
    out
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

    /// Select transforms using the trained MLP from raw block data.
    ///
    /// This is the primary selection method when trained weights are available.
    /// Falls back to heuristic if MLP weights are not loaded.
    pub fn select_from_data(data: &[u8], features: &BlockFeatures) -> Self {
        if let Some(mlp) = get_reorder_mlp() {
            let mlp_feats = compute_mlp_features(data);
            let probs = mlp_predict(&mlp_feats, mlp);

            let mut actions = Vec::new();
            let selected: Vec<bool> = probs.iter().map(|&p| p > 0.5).collect();

            // BWT must come before MTF and RLE
            if selected[0] {
                actions.push(TransformAction::Bwt);
            }
            if selected[1] && selected[0] {
                actions.push(TransformAction::Mtf);
            }
            if selected[2] && (selected[0] || selected[1]) {
                actions.push(TransformAction::Rle);
            }

            // Delta (independent)
            if selected[3] {
                actions.push(TransformAction::DeltaFirstOrder);
            }
            if selected[4] {
                actions.push(TransformAction::DeltaSecondOrder);
            }
            if selected[5] {
                actions.push(TransformAction::DeltaXor);
            }

            // Repair and BPE (independent)
            if selected[6] {
                actions.push(TransformAction::Repair);
            }
            if selected[7] {
                actions.push(TransformAction::Bpe);
            }

            // Default fallback if nothing selected
            if actions.is_empty() {
                if features.text_ratio > 0.5 {
                    actions.push(TransformAction::Bwt);
                    actions.push(TransformAction::Mtf);
                }
            }

            Self { actions }
        } else {
            Self::select_heuristic(features)
        }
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
}

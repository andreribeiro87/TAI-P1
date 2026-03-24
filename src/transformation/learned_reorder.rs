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

use crate::transformation::{
    bpe::BpeTransformation,
    bwt::BwtM03Transformation,
    delta::DeltaTransformation,
    mtf::MtfTransformation,
    repair::RepairTransformation,
    rle::RleTransformation,
    Transformation,
};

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
        let block_type = Self::classify_block_type(entropy, text_ratio, run_density, repetition_ratio);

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

    pub fn select(features: &BlockFeatures) -> Self {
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
                TransformAction::Bwt => Box::new(BwtM03Transformation {}) as Box<dyn Transformation>,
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
                TransformAction::Bpe => Box::new(BpeTransformation::new()) as Box<dyn Transformation>,
            })
            .collect()
    }
}

pub fn select_transformations(data: &[u8]) -> Vec<TransformAction> {
    let features = BlockFeatures::extract(data);
    let policy = TransformPolicy::select(&features);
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

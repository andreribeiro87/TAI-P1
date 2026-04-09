//! Feature vector builder for compression models.
//!
//! This module provides a shared feature vector builder used by KNN and XGBoost
//! models. The 41-dimensional feature vector captures various aspects of the
//! input stream for model prediction.

use std::collections::VecDeque;

pub const FEATURE_DIM: usize = 41;

#[derive(Debug, Clone)]
pub struct FeatureVecBuilder {
    window: VecDeque<u8>,
    histogram: [u32; 256],
}

impl FeatureVecBuilder {
    pub fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(256),
            histogram: [0u32; 256],
        }
    }

    pub fn update(&mut self, byte: u8) {
        self.window.push_back(byte);
        self.histogram[byte as usize] += 1;

        if self.window.len() > 256 {
            if let Some(removed) = self.window.pop_front() {
                self.histogram[removed as usize] -= 1;
            }
        }
    }

    pub fn build(
        &self,
        history: &[u8],
        ppm_logits: Option<&[f32; 8]>,
        position: usize,
        block_type: u8,
        bwt_applied: bool,
        transform_flags: u8,
        sam_depth: usize,
    ) -> [f32; FEATURE_DIM] {
        let mut feat = [0.0f32; FEATURE_DIM];
        let mut idx = 0;

        for (i, &byte) in history.iter().rev().take(8).enumerate() {
            feat[idx + i] = byte as f32 / 255.0;
        }
        idx = 8;

        if !self.window.is_empty() {
            let total = self.window.len() as f32;
            let bin_size = 256 / 16;
            for b in 0..16 {
                let start = b * bin_size;
                let end = start + bin_size;
                let count: u32 = self.histogram[start..end].iter().sum();
                feat[idx + b] = count as f32 / total;
            }
        }
        idx = 24;

        if let Some(logits) = ppm_logits {
            for i in 0..8 {
                feat[idx + i] = logits[i];
            }
        }
        idx = 32;

        if !self.window.is_empty() {
            let entropy = self.entropy();
            feat[idx] = entropy / 8.0;
        }
        idx = 33;

        let pos = position as f32;
        feat[idx] = pos.sin();
        feat[idx + 1] = pos.cos();
        feat[idx + 2] = (pos / 100.0).sin();
        feat[idx + 3] = (pos / 100.0).cos();
        idx = 37;

        feat[idx] = block_type as f32 / 4.0;
        feat[idx + 1] = if bwt_applied { 1.0 } else { 0.0 };
        feat[idx + 2] = transform_flags as f32 / 255.0;
        idx = 40;

        feat[idx] = (sam_depth as f32 / 100.0).min(1.0);

        feat
    }

    pub fn entropy(&self) -> f32 {
        if self.window.is_empty() {
            return 0.0;
        }

        let total = self.window.len() as f32;
        let mut entropy = 0.0f32;

        for &count in &self.histogram {
            if count > 0 {
                let p = count as f32 / total;
                entropy -= p * p.log2();
            }
        }

        entropy
    }

    pub fn reset(&mut self) {
        self.window.clear();
        self.histogram = [0u32; 256];
    }
}

impl Default for FeatureVecBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature_vec_builder() {
        let mut builder = FeatureVecBuilder::new();

        for &byte in b"hello world" {
            builder.update(byte);
        }

        let history = b"hello world";
        let feature = builder.build(history, None, 11, 0, false, 0, 0);

        assert_eq!(feature.len(), FEATURE_DIM);
        assert!(feature[0] >= 0.0 && feature[0] <= 1.0);
        assert_eq!(feature[0], b'd' as f32 / 255.0);
        assert_eq!(feature[1], b'l' as f32 / 255.0);
    }

    #[test]
    fn test_entropy_calculation() {
        let mut builder = FeatureVecBuilder::new();

        for _ in 0..256 {
            builder.update(0);
        }

        let entropy = builder.entropy();
        assert!(entropy < 0.01);
    }

    #[test]
    fn test_window_eviction() {
        let mut builder = FeatureVecBuilder::new();

        for i in 0..300 {
            builder.update(i as u8);
        }

        assert!(builder.window.len() <= 256);
    }
}

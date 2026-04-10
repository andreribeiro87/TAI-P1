use crate::model::feature_vec::FeatureVecBuilder;

use super::{DEFAULT_MONDRIAN_SEED, FEATURE_DIM, REGIME_COUNT};
use super::classify::classify_regime;
use super::tree::MondrianTree;
use super::types::RegimeType;

#[derive(Debug, Clone)]
pub struct MondrianForest {
    pub(crate) n_trees: usize,
    pub(crate) n_classes: usize,
    #[allow(dead_code)]
    pub(crate) feature_dim: usize,
    #[allow(dead_code)]
    pub(crate) discount_param: f32,
    #[allow(dead_code)]
    pub(crate) max_depth: i32,
    pub(crate) drift_threshold: f32,
    pub(crate) ema_alpha: f32,
    pub(crate) min_samples_before_drift: usize,
    pub(crate) rng_seed: u64,
    pub(crate) trees: Vec<MondrianTree>,
    pub(crate) error_ema: f32,
    pub(crate) total_samples: usize,
    pub(crate) drift_detected: bool,
    pub(crate) feature_builder: FeatureVecBuilder,
    pub(crate) history: Vec<u8>,
}

impl MondrianForest {
    pub fn new(n_trees: usize) -> Self {
        Self::with_seed(n_trees, DEFAULT_MONDRIAN_SEED)
    }

    pub fn with_seed(n_trees: usize, seed: u64) -> Self {
        let n_classes = REGIME_COUNT;
        let feature_dim = FEATURE_DIM;
        let discount_param = 10.0;
        let max_depth = 20;

        let trees: Vec<MondrianTree> = (0..n_trees)
            .map(|index| {
                MondrianTree::with_params(
                    n_classes,
                    feature_dim,
                    discount_param,
                    max_depth,
                    seed.wrapping_add(index as u64),
                )
            })
            .collect();

        Self {
            n_trees,
            n_classes,
            feature_dim,
            discount_param,
            max_depth,
            drift_threshold: 0.15,
            ema_alpha: 0.01,
            min_samples_before_drift: 100,
            rng_seed: seed,
            trees,
            error_ema: 0.0,
            total_samples: 0,
            drift_detected: false,
            feature_builder: FeatureVecBuilder::new(),
            history: Vec::with_capacity(256),
        }
    }

    pub(crate) fn seed_for_tree(&self, index: usize, salt: u64) -> u64 {
        self.rng_seed
            .wrapping_add(index as u64)
            .wrapping_add(salt.rotate_left(13))
    }

    fn current_regime_label(&self) -> usize {
        if self.history.is_empty() {
            return RegimeType::Binary.as_usize();
        }

        let window = if self.history.len() > 256 {
            &self.history[self.history.len() - 256..]
        } else {
            self.history.as_slice()
        };

        let text_bytes = window
            .iter()
            .filter(|&&byte| (32..127).contains(&byte) || matches!(byte, b'\n' | b'\r' | b'\t'))
            .count();
        let text_ratio = text_bytes as f32 / window.len() as f32;

        let unique_ratio = {
            let mut seen = [false; 256];
            let mut unique = 0usize;
            for &byte in window {
                let slot = &mut seen[byte as usize];
                if !*slot {
                    *slot = true;
                    unique += 1;
                }
            }
            unique as f32 / 256.0
        };

        let run_density = compute_run_density(window);

        classify_regime(
            self.feature_builder.entropy(),
            text_ratio,
            run_density,
            unique_ratio,
        )
        .as_usize()
    }

    pub fn predict_and_update(&mut self, byte: u8) -> [f32; REGIME_COUNT] {
        let feature =
            self.feature_builder
                .build(&self.history, None, self.history.len(), 0, false, 0, 0);
        let probs = self.get_regime_vector(&feature);
        let label = self.current_regime_label();
        self.update(&feature, label);
        self.feature_builder.update(byte);
        self.history.push(byte);
        if self.history.len() > 256 {
            self.history.remove(0);
        }
        probs
    }

    pub fn reset(&mut self) {
        let base_seed = self.rng_seed;
        for (index, tree) in self.trees.iter_mut().enumerate() {
            tree.reset_with_seed(base_seed.wrapping_add(index as u64));
        }
        self.error_ema = 0.0;
        self.total_samples = 0;
        self.drift_detected = false;
        self.feature_builder = FeatureVecBuilder::new();
        self.history.clear();
    }

    pub fn update(&mut self, x: &[f32], y: usize) -> f32 {
        let predictions: Vec<usize> = self.trees.iter().map(|t| t.predict(x)).collect();

        let mut counts = vec![0usize; self.n_classes];
        for &p in &predictions {
            counts[p] += 1;
        }
        let ensemble_pred = counts
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);

        let error = if ensemble_pred != y { 1.0 } else { 0.0 };
        self.error_ema = self.ema_alpha * error + (1.0 - self.ema_alpha) * self.error_ema;
        self.total_samples += 1;

        self.drift_detected = self.total_samples >= self.min_samples_before_drift
            && self.error_ema > self.drift_threshold;

        for tree in &mut self.trees {
            tree.update(x, y);
        }

        if self.drift_detected {
            self.handle_drift(x, y);
        }

        self.error_ema
    }

    fn handle_drift(&mut self, x: &[f32], y: usize) {
        let worst_idx = self
            .trees
            .iter()
            .enumerate()
            .map(|(i, tree)| (i, if tree.predict(x) != y { 1usize } else { 0 }))
            .max_by(|(_, a), (_, b)| a.cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);

        let reset_seed = self.seed_for_tree(worst_idx, self.total_samples as u64);
        self.trees[worst_idx].reset_with_seed(reset_seed);
    }

    pub fn predict_proba(&self, x: &[f32]) -> Vec<f32> {
        let n = self.trees.len() as f32;
        let mut result = vec![0.0f32; self.n_classes];
        for tree in &self.trees {
            for (i, &p) in tree.predict_proba(x).iter().enumerate() {
                result[i] += p;
            }
        }
        result.iter_mut().for_each(|r| *r /= n);
        result
    }

    pub fn predict(&self, x: &[f32]) -> usize {
        self.predict_proba(x)
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    pub fn get_regime_vector(&self, x: &[f32]) -> [f32; REGIME_COUNT] {
        let probs = self.predict_proba(x);
        let mut result = [0.0f32; REGIME_COUNT];
        for (i, &p) in probs.iter().enumerate().take(REGIME_COUNT) {
            result[i] = p;
        }
        result
    }

    pub fn get_drift_signal(&self) -> (bool, f32) {
        (self.drift_detected, self.error_ema)
    }

    pub fn reset_drift_signal(&mut self) {
        self.drift_detected = false;
    }
}

fn compute_run_density(window: &[u8]) -> f32 {
    if window.is_empty() {
        return 0.0;
    }
    let mut run_bytes = 0usize;
    let mut start = 0usize;
    while start < window.len() {
        let byte = window[start];
        let end = window[start..]
            .iter()
            .take_while(|&&b| b == byte)
            .count()
            + start;
        if end - start >= 4 {
            run_bytes += end - start;
        }
        start = end;
    }
    run_bytes as f32 / window.len() as f32
}

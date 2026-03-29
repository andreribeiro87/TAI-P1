//! Mondrian Forest: Online Random Forest based on Mondrian Processes.
//!
//! This module implements an online random forest that can grow and split
//! tree nodes as new data arrives without requiring full retraining. It
//! uses the Mondrian process for tree construction and provides both
//! classification and concept drift detection capabilities.
//!
//! The key feature is that Mondrian Forests are truly incremental - each
//! new sample can be incorporated into the forest without rebuilding from
//! scratch, making them ideal for online compression scenarios.
//!
//! ## Output
//!
//! - Regime probability vector: `[p(text), p(binary), p(structured_binary), p(compressed)]`
//! - Drift signal: `(drift_detected: bool, error_ema: f32)`

use std::f32::consts::E;

use rand::prelude::*;
use rand::Rng;

use crate::model::feature_vec::FeatureVecBuilder;

pub const REGIME_COUNT: usize = 4;
pub const FEATURE_DIM: usize = 41;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegimeType {
    Text = 0,
    Binary = 1,
    StructuredBinary = 2,
    Compressed = 3,
}

impl RegimeType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => RegimeType::Text,
            1 => RegimeType::Binary,
            2 => RegimeType::StructuredBinary,
            3 => RegimeType::Compressed,
            _ => RegimeType::Binary,
        }
    }

    pub fn as_usize(&self) -> usize {
        *self as usize
    }
}

#[derive(Debug, Clone)]
struct MondrianNode {
    min_bounds: Vec<f32>,
    max_bounds: Vec<f32>,
    split_dim: i32,
    split_value: f32,
    left: Option<Box<MondrianNode>>,
    right: Option<Box<MondrianNode>>,
    counts: Vec<i64>,
    n_samples: i64,
    depth: i32,
}

impl MondrianNode {
    fn new(feature_dim: usize, n_classes: usize) -> Self {
        let min_bounds = vec![f32::NEG_INFINITY; feature_dim];
        let max_bounds = vec![f32::INFINITY; feature_dim];
        let counts = vec![0i64; n_classes];

        Self {
            min_bounds,
            max_bounds,
            split_dim: -1,
            split_value: 0.0,
            left: None,
            right: None,
            counts,
            n_samples: 0,
            depth: 0,
        }
    }

    fn is_leaf(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }

    fn update_bounds(&mut self, x: &[f32]) {
        for i in 0..self.min_bounds.len() {
            self.min_bounds[i] = self.min_bounds[i].min(x[i]);
            self.max_bounds[i] = self.max_bounds[i].max(x[i]);
        }
    }

    fn total_gap(&self) -> f32 {
        self.max_bounds
            .iter()
            .zip(self.min_bounds.iter())
            .map(|(max, min)| max - min)
            .sum()
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct TreeStats {
    n_samples: i64,
    n_nodes: i32,
}

fn sample_exponential(rng: &mut StdRng, rate: f32) -> f32 {
    let u: f32 = rng.gen_range(0.0..1.0);
    -u.ln() / rate
}

fn sample_split(node: &MondrianNode, rng: &mut StdRng) -> (i32, f32, f32) {
    let gaps: Vec<f32> = node
        .max_bounds
        .iter()
        .zip(node.min_bounds.iter())
        .map(|(max, min)| max - min)
        .collect();

    let total_gap: f32 = gaps.iter().sum();

    if total_gap <= 0.0 {
        return (-1, 0.0, f32::INFINITY);
    }

    let split_time = sample_exponential(rng, 1.0 / total_gap);

    let mut valid_indices: Vec<usize> = Vec::new();
    for (i, &g) in gaps.iter().enumerate() {
        if g > 0.0 {
            valid_indices.push(i);
        }
    }

    if valid_indices.is_empty() {
        return (-1, 0.0, f32::INFINITY);
    }

    let mut cum_probs = Vec::with_capacity(valid_indices.len());
    let mut running_sum = 0.0f32;
    for &i in &valid_indices {
        running_sum += gaps[i];
        cum_probs.push(running_sum);
    }
    for p in &mut cum_probs {
        *p /= total_gap;
    }

    let r: f32 = rng.gen_range(0.0..1.0);
    let mut split_dim = valid_indices[0];
    for (i, &cp) in cum_probs.iter().enumerate() {
        if r <= cp {
            split_dim = valid_indices[i];
            break;
        }
    }

    let min_val = node.min_bounds[split_dim];
    let max_val = node.max_bounds[split_dim];
    let split_value: f32 = rng.gen_range(min_val..max_val);

    (split_dim as i32, split_value, split_time)
}

fn should_split(
    node: &MondrianNode,
    x: &[f32],
    max_depth: i32,
    parent_time: f32,
    rng: &mut StdRng,
) -> bool {
    if node.depth >= max_depth {
        return false;
    }

    let extended_gap: f32 = node
        .min_bounds
        .iter()
        .zip(node.max_bounds.iter())
        .zip(x.iter())
        .map(|((&min, &max), &xi)| {
            let new_min = min.min(xi);
            let new_max = max.max(xi);
            new_max - new_min
        })
        .sum();

    let original_gap = node.total_gap();
    let gap_increase = extended_gap - original_gap;

    if gap_increase <= 0.0 {
        return false;
    }

    let split_time = sample_exponential(rng, 1.0 / gap_increase);
    split_time < parent_time
}

#[derive(Debug, Clone)]
pub struct MondrianTree {
    n_classes: usize,
    discount_param: f32,
    max_depth: i32,
    root: MondrianNode,
    stats: TreeStats,
    rng: StdRng,
}

impl MondrianTree {
    pub fn new(n_classes: usize, feature_dim: usize) -> Self {
        Self {
            n_classes,
            discount_param: 10.0,
            max_depth: 20,
            root: MondrianNode::new(feature_dim, n_classes),
            stats: TreeStats {
                n_samples: 0,
                n_nodes: 1,
            },
            rng: StdRng::from_entropy(),
        }
    }

    fn add_sample_recursive(
        node: &mut MondrianNode,
        x: &[f32],
        y: usize,
        parent_time: f32,
        max_depth: i32,
        rng: &mut StdRng,
    ) {
        if node.is_leaf() {
            if should_split(node, x, max_depth, parent_time, rng) {
                let (split_dim, split_value, split_time) = sample_split(node, rng);

                if split_dim >= 0 {
                    let left_counts = vec![0i64; 4];
                    let right_counts = vec![0i64; 4];
                    let depth = node.depth + 1;

                    let left_min = node.min_bounds.clone();
                    let mut left_max = node.max_bounds.clone();
                    left_max[split_dim as usize] = split_value;

                    let mut right_min = node.min_bounds.clone();
                    let right_max = node.max_bounds.clone();
                    right_min[split_dim as usize] = split_value;

                    node.left = Some(Box::new(MondrianNode {
                        min_bounds: left_min,
                        max_bounds: left_max,
                        split_dim: -1,
                        split_value: 0.0,
                        left: None,
                        right: None,
                        counts: left_counts,
                        n_samples: 0,
                        depth,
                    }));

                    node.right = Some(Box::new(MondrianNode {
                        min_bounds: right_min,
                        max_bounds: right_max,
                        split_dim: -1,
                        split_value: 0.0,
                        left: None,
                        right: None,
                        counts: right_counts,
                        n_samples: 0,
                        depth,
                    }));

                    if x[split_dim as usize] <= split_value {
                        if let Some(ref mut left) = node.left {
                            Self::add_sample_recursive(left, x, y, split_time, max_depth, rng);
                        }
                    } else if let Some(ref mut right) = node.right {
                        Self::add_sample_recursive(right, x, y, split_time, max_depth, rng);
                    }
                    return;
                }
            }

            node.update_bounds(x);
            node.counts[y] += 1;
            node.n_samples += 1;
            return;
        }

        let split_dim = node.split_dim as usize;
        let split_value = node.split_value;

        if x[split_dim] <= split_value {
            if let Some(ref mut left) = node.left {
                Self::add_sample_recursive(left, x, y, 0.0, max_depth, rng);
            }
        } else if let Some(ref mut right) = node.right {
            Self::add_sample_recursive(right, x, y, 0.0, max_depth, rng);
        }
    }

    pub fn update(&mut self, x: &[f32], y: usize) {
        Self::add_sample_recursive(&mut self.root, x, y, 0.0, self.max_depth, &mut self.rng);
        self.stats.n_samples += 1;
    }

    fn predict_proba_at(&self, node: &MondrianNode, x: &[f32]) -> Vec<f32> {
        if node.is_leaf() {
            if node.n_samples == 0 {
                let uniform = 1.0 / self.n_classes as f32;
                return vec![uniform; self.n_classes];
            }

            let discount = E.powf(-self.discount_param * node.depth as f32);
            let total: f64 = node.counts.iter().map(|&c| c as f64 + 1.0).sum();
            let prior = 1.0 / self.n_classes as f32;

            let probs: Vec<f32> = node
                .counts
                .iter()
                .map(|&c| {
                    let p = (c as f64 + 1.0) / total;
                    (1.0 - discount) * p as f32 + discount * prior
                })
                .collect();

            return probs;
        }

        let split_dim = node.split_dim as usize;
        let split_value = node.split_value;

        if x[split_dim] <= split_value {
            if let Some(ref left) = node.left {
                self.predict_proba_at(left, x)
            } else {
                let uniform = 1.0 / self.n_classes as f32;
                vec![uniform; self.n_classes]
            }
        } else if let Some(ref right) = node.right {
            self.predict_proba_at(right, x)
        } else {
            let uniform = 1.0 / self.n_classes as f32;
            vec![uniform; self.n_classes]
        }
    }

    pub fn predict_proba(&self, x: &[f32]) -> Vec<f32> {
        self.predict_proba_at(&self.root, x)
    }

    pub fn predict(&self, x: &[f32]) -> usize {
        let probs = self.predict_proba(x);
        probs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    pub fn count_nodes(&self) -> i32 {
        self.count_nodes_recursive(&self.root)
    }

    fn count_nodes_recursive(&self, node: &MondrianNode) -> i32 {
        let mut count = 1;
        if let Some(ref left) = node.left {
            count += self.count_nodes_recursive(left);
        }
        if let Some(ref right) = node.right {
            count += self.count_nodes_recursive(right);
        }
        count
    }

    pub fn reset(&mut self) {
        self.root = MondrianNode::new(41, self.n_classes);
        self.stats = TreeStats {
            n_samples: 0,
            n_nodes: 1,
        };
        self.rng = StdRng::from_entropy();
    }
}

#[derive(Debug, Clone)]
pub struct MondrianForest {
    n_trees: usize,
    n_classes: usize,
    #[allow(dead_code)]
    feature_dim: usize,
    drift_threshold: f32,
    ema_alpha: f32,
    min_samples_before_drift: usize,
    trees: Vec<MondrianTree>,
    error_ema: f32,
    total_samples: usize,
    drift_detected: bool,
    feature_builder: FeatureVecBuilder,
    history: Vec<u8>,
}

impl MondrianForest {
    pub fn new(n_trees: usize) -> Self {
        let n_classes = REGIME_COUNT;
        let feature_dim = FEATURE_DIM;

        let trees: Vec<MondrianTree> = (0..n_trees)
            .map(|_| MondrianTree::new(n_classes, feature_dim))
            .collect();

        Self {
            n_trees,
            n_classes,
            feature_dim,
            drift_threshold: 0.15,
            ema_alpha: 0.01,
            min_samples_before_drift: 100,
            trees,
            error_ema: 0.0,
            total_samples: 0,
            drift_detected: false,
            feature_builder: FeatureVecBuilder::new(),
            history: Vec::with_capacity(256),
        }
    }

    pub fn predict_and_update(&mut self, byte: u8) -> [f32; REGIME_COUNT] {
        let feature =
            self.feature_builder
                .build(&self.history, None, self.history.len(), 0, false, 0);
        self.update(&feature, 0);
        let probs = self.get_regime_vector(&feature);
        self.feature_builder.update(byte);
        self.history.push(byte);
        if self.history.len() > 256 {
            self.history.remove(0);
        }
        probs
    }

    pub fn reset(&mut self) {
        for tree in &mut self.trees {
            tree.reset();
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
        let mut tree_errors = Vec::with_capacity(self.n_trees);
        for tree in &self.trees {
            let pred = tree.predict(x);
            let err = if pred != y { 1 } else { 0 };
            tree_errors.push(err);
        }

        let worst_idx = tree_errors
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);

        self.trees[worst_idx].reset();
    }

    pub fn predict_proba(&self, x: &[f32]) -> Vec<f32> {
        let all_probs: Vec<Vec<f32>> = self.trees.iter().map(|t| t.predict_proba(x)).collect();

        let mut result = vec![0.0f32; self.n_classes];
        for probs in &all_probs {
            for (i, &p) in probs.iter().enumerate() {
                result[i] += p;
            }
        }

        let n = all_probs.len() as f32;
        for r in &mut result {
            *r /= n;
        }

        result
    }

    pub fn predict(&self, x: &[f32]) -> usize {
        let probs = self.predict_proba(x);
        probs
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

pub fn classify_regime(
    entropy: f32,
    text_ratio: f32,
    _run_density: f32,
    unique_ratio: f32,
) -> RegimeType {
    let max_entropy = 8.0f32;
    let entropy_ratio = if max_entropy > 0.0 {
        entropy / max_entropy
    } else {
        0.0
    };

    if entropy_ratio > 0.95 && unique_ratio > 0.9 {
        return RegimeType::Compressed;
    }

    if text_ratio > 0.8 {
        return RegimeType::Text;
    }

    if text_ratio < 0.2 && entropy_ratio < 0.7 {
        return RegimeType::StructuredBinary;
    }

    RegimeType::Binary
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_regime_type_conversion() {
        assert_eq!(RegimeType::from_u8(0), RegimeType::Text);
        assert_eq!(RegimeType::from_u8(1), RegimeType::Binary);
        assert_eq!(RegimeType::from_u8(2), RegimeType::StructuredBinary);
        assert_eq!(RegimeType::from_u8(3), RegimeType::Compressed);
    }

    #[test]
    fn test_mondrian_tree_basic() {
        let mut tree = MondrianTree::new(4, 41);

        let features = [0.5f32; 41];
        tree.update(&features, 0);

        assert_eq!(tree.stats.n_samples, 1);
    }

    #[test]
    fn test_mondrian_tree_multiple_updates() {
        let mut tree = MondrianTree::new(4, 10);

        for i in 0..20 {
            let mut features = [0.0f32; 10];
            for j in 0..10 {
                features[j] = (i as f32 + j as f32 * 0.1) / 20.0;
            }
            tree.update(&features, i % 4);
        }

        assert!(tree.stats.n_samples > 0);
    }

    #[test]
    fn test_mondrian_tree_predict() {
        let mut tree = MondrianTree::new(4, 10);

        for i in 0..10 {
            let mut features = [0.0f32; 10];
            for j in 0..10 {
                features[j] = if i < 5 { 0.2 } else { 0.8 };
            }
            tree.update(&features, if i < 5 { 0 } else { 1 });
        }

        let test_features = [0.8f32; 10];
        let pred = tree.predict(&test_features);
        assert!(pred < 4);
    }

    #[test]
    fn test_mondrian_forest_basic() {
        let mut forest = MondrianForest::new(5);

        let features = [0.5f32; 41];
        let label = 0;
        forest.update(&features, label);

        assert_eq!(forest.total_samples, 1);
    }

    #[test]
    fn test_mondrian_forest_predict() {
        let mut forest = MondrianForest::new(5);

        for i in 0..30 {
            let mut features = [0.0f32; 41];
            for j in 0..41 {
                features[j] = (i as f32 + j as f32 * 0.1) / 30.0;
            }
            let label = i % 4;
            forest.update(&features, label);
        }

        let test_features = [0.7f32; 41];
        let probs = forest.predict_proba(&test_features);
        assert_eq!(probs.len(), 4);

        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_regime_vector() {
        let forest = MondrianForest::new(5);
        let features = [0.5f32; 41];
        let regime = forest.get_regime_vector(&features);
        assert_eq!(regime.len(), REGIME_COUNT);

        let sum: f32 = regime.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_drift_signal_initial() {
        let forest = MondrianForest::new(5);
        let (drift, _) = forest.get_drift_signal();
        assert!(!drift);
    }

    #[test]
    fn test_classify_regime() {
        assert_eq!(classify_regime(8.0, 0.1, 0.1, 0.95), RegimeType::Compressed);
        assert_eq!(classify_regime(3.0, 0.9, 0.2, 0.5), RegimeType::Text);
        assert_eq!(
            classify_regime(3.0, 0.1, 0.5, 0.3),
            RegimeType::StructuredBinary
        );
        assert_eq!(classify_regime(5.0, 0.5, 0.3, 0.6), RegimeType::Binary);
    }

    #[test]
    fn test_forest_reset() {
        let mut forest = MondrianForest::new(5);

        let features = [0.5f32; 41];
        forest.update(&features, 0);
        forest.update(&features, 1);

        assert!(forest.total_samples > 0);

        forest.reset();
        assert_eq!(forest.total_samples, 0);
        assert_eq!(forest.error_ema, 0.0);
    }

    #[test]
    fn test_predict_and_update_with_feature_builder() {
        use crate::model::feature_vec::FeatureVecBuilder;

        let mut forest = MondrianForest::new(5);
        let mut fb = FeatureVecBuilder::new();
        let mut history = Vec::new();

        for i in 0..10 {
            let byte = (i * 17) as u8;
            let feature = fb.build(&history, None, history.len(), 0, false, 0);
            forest.update(&feature, i % 4);
            fb.update(byte);
            history.push(byte);
        }

        let probs = forest.predict_and_update(b'x');
        assert_eq!(probs.len(), REGIME_COUNT);

        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }
}

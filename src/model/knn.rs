//! K-Nearest Neighbors model with VP-tree for efficient nearest neighbor search.
//!
//! This module implements a KNN classifier specifically designed for compression
//! probability prediction. It uses a VP-tree (Vantage Point tree) for O(log n)
//! nearest neighbor queries in high-dimensional feature space.
//!
//! The model maintains a sliding window of recent (feature_vector, next_byte)
//! training examples and predicts probability distributions over the next byte
//! based on frequency-weighted voting among K nearest neighbors.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::model::feature_vec::{FeatureVecBuilder, FEATURE_DIM as KNN_FEATURE_DIM};
const KNN_WINDOW_SIZE: usize = 4096;
const KNN_DEFAULT_K: usize = 16;
const KNN_MIN_K: usize = 4;
const KNN_MAX_K: usize = 32;
const KNN_EPSILON: f32 = 1e-6;
const KNN_REBUILD_INTERVAL: usize = 256;

#[derive(Debug, Clone)]
struct VpNode {
    vantage_idx: usize,
    threshold: f32,
    left: Option<Box<VpNode>>,
    right: Option<Box<VpNode>>,
    indices: Vec<usize>,
}

#[derive(Debug, Clone)]
struct VpHeapItem {
    dist: f32,
    idx: usize,
}

impl VpHeapItem {
    fn new(dist: f32, idx: usize) -> Self {
        Self { dist, idx }
    }
}

impl PartialEq for VpHeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist == other.dist
    }
}

impl Eq for VpHeapItem {}

impl PartialOrd for VpHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for VpHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .partial_cmp(&self.dist)
            .unwrap_or(Ordering::Equal)
    }
}

pub struct VpTree {
    root: Option<Box<VpNode>>,
    points: Vec<[f32; KNN_FEATURE_DIM]>,
    byte_labels: Vec<u8>,
    needs_rebuild: bool,
    inserts_since_rebuild: usize,
}

impl VpTree {
    pub fn new() -> Self {
        Self {
            root: None,
            points: Vec::new(),
            byte_labels: Vec::new(),
            needs_rebuild: false,
            inserts_since_rebuild: 0,
        }
    }

    fn distance(&self, a: &[f32; KNN_FEATURE_DIM], b: &[f32; KNN_FEATURE_DIM]) -> f32 {
        let mut sum = 0.0f32;
        for i in 0..KNN_FEATURE_DIM {
            let d = a[i] - b[i];
            sum += d * d;
        }
        sum.sqrt()
    }

    fn select_vantage(&self, indices: &[usize]) -> usize {
        if indices.len() <= 1 {
            return indices[0];
        }

        let sample_size = indices.len().min(5);
        let sample: Vec<usize> = if indices.len() > 5 {
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            let mut h = DefaultHasher::new();
            indices.hash(&mut h);
            let start = (h.finish() as usize) % (indices.len() - sample_size);
            indices[start..start + sample_size].to_vec()
        } else {
            indices[..sample_size].to_vec()
        };

        let mut best_vantage = sample[0];
        let mut best_spread = -1.0f32;

        for &vantage_idx in &sample {
            let mut distances = Vec::with_capacity(indices.len() - 1);
            for &idx in indices {
                if idx != vantage_idx {
                    distances.push(self.distance(&self.points[vantage_idx], &self.points[idx]));
                }
            }

            if !distances.is_empty() {
                let mean: f32 = distances.iter().sum::<f32>() / distances.len() as f32;
                let variance: f32 = distances
                    .iter()
                    .map(|&d| {
                        let diff = d - mean;
                        diff * diff
                    })
                    .sum::<f32>()
                    / distances.len() as f32;
                let spread = variance.sqrt();

                if spread > best_spread {
                    best_spread = spread;
                    best_vantage = vantage_idx;
                }
            }
        }

        best_vantage
    }

    fn build(&mut self, indices: &[usize]) -> Option<Box<VpNode>> {
        if indices.is_empty() {
            return None;
        }

        if indices.len() == 1 {
            return Some(Box::new(VpNode {
                vantage_idx: indices[0],
                threshold: 0.0,
                left: None,
                right: None,
                indices: indices.to_vec(),
            }));
        }

        let vantage_idx = self.select_vantage(indices);
        let remaining: Vec<usize> = indices
            .iter()
            .filter(|&&i| i != vantage_idx)
            .cloned()
            .collect();

        if remaining.is_empty() {
            return Some(Box::new(VpNode {
                vantage_idx,
                threshold: 0.0,
                left: None,
                right: None,
                indices: vec![vantage_idx],
            }));
        }

        let mut distances: Vec<(usize, f32)> = remaining
            .iter()
            .map(|&i| (i, self.distance(&self.points[vantage_idx], &self.points[i])))
            .collect();
        distances.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

        let median_idx = distances.len() / 2;
        let threshold = distances[median_idx].1;

        let left_indices: Vec<usize> = distances[..median_idx].iter().map(|(i, _)| *i).collect();
        let right_indices: Vec<usize> = distances[median_idx..].iter().map(|(i, _)| *i).collect();

        Some(Box::new(VpNode {
            vantage_idx,
            threshold,
            left: self.build(&left_indices),
            right: self.build(&right_indices),
            indices: vec![],
        }))
    }

    pub fn rebuild(&mut self) {
        if self.points.is_empty() {
            self.root = None;
            return;
        }

        let indices: Vec<usize> = (0..self.points.len()).collect();
        self.root = self.build(&indices);
        self.needs_rebuild = false;
        self.inserts_since_rebuild = 0;
    }

    pub fn insert(&mut self, point: [f32; KNN_FEATURE_DIM], label: u8) -> usize {
        let idx = self.points.len();
        self.points.push(point);
        self.byte_labels.push(label);
        self.inserts_since_rebuild += 1;

        if self.inserts_since_rebuild >= KNN_REBUILD_INTERVAL {
            self.needs_rebuild = true;
        }

        idx
    }

    fn search_knn(
        &self,
        query: &[f32; KNN_FEATURE_DIM],
        node: &VpNode,
        k: usize,
        heap: &mut BinaryHeap<VpHeapItem>,
    ) {
        let dist = self.distance(query, &self.points[node.vantage_idx]);

        if heap.len() < k {
            heap.push(VpHeapItem::new(dist, node.vantage_idx));
        } else if let Some(worst) = heap.peek() {
            if dist < worst.dist {
                heap.pop();
                heap.push(VpHeapItem::new(dist, node.vantage_idx));
            }
        }

        if node.left.is_none() && node.right.is_none() {
            for &idx in &node.indices {
                if idx != node.vantage_idx && idx < self.points.len() {
                    let d = self.distance(query, &self.points[idx]);
                    if heap.len() < k {
                        heap.push(VpHeapItem::new(d, idx));
                    } else if let Some(worst) = heap.peek() {
                        if d < worst.dist {
                            heap.pop();
                            heap.push(VpHeapItem::new(d, idx));
                        }
                    }
                }
            }
            return;
        }

        let left_dist = node
            .left
            .as_ref()
            .map(|n| {
                if n.vantage_idx < self.points.len() {
                    self.distance(query, &self.points[n.vantage_idx])
                } else {
                    f32::INFINITY
                }
            })
            .unwrap_or(f32::INFINITY);

        let right_dist = node
            .right
            .as_ref()
            .map(|n| {
                if n.vantage_idx < self.points.len() {
                    self.distance(query, &self.points[n.vantage_idx])
                } else {
                    f32::INFINITY
                }
            })
            .unwrap_or(f32::INFINITY);

        if left_dist < right_dist {
            if let Some(ref left) = node.left {
                self.search_knn(query, left, k, heap);
            }
            if heap.len() < k
                || node.threshold - dist <= heap.peek().map(|w| w.dist).unwrap_or(f32::INFINITY)
            {
                if let Some(ref right) = node.right {
                    self.search_knn(query, right, k, heap);
                }
            }
        } else {
            if let Some(ref right) = node.right {
                self.search_knn(query, right, k, heap);
            }
            if heap.len() < k
                || dist - node.threshold <= heap.peek().map(|w| w.dist).unwrap_or(f32::INFINITY)
            {
                if let Some(ref left) = node.left {
                    self.search_knn(query, left, k, heap);
                }
            }
        }
    }

    pub fn query_knn(&mut self, query: &[f32; KNN_FEATURE_DIM], k: usize) -> Vec<(f32, usize)> {
        if self.root.is_none() && !self.points.is_empty() {
            self.rebuild();
        }

        if self.needs_rebuild {
            self.rebuild();
        }

        if self.root.is_none() {
            return vec![];
        }

        let mut heap = BinaryHeap::new();
        self.search_knn(query, self.root.as_ref().unwrap(), k, &mut heap);

        let mut results: Vec<VpHeapItem> = heap.into_vec();
        results.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(Ordering::Equal));
        results
            .into_iter()
            .map(|item| (item.dist, item.idx))
            .collect()
    }

    pub fn remove_oldest(&mut self) {
        if !self.points.is_empty() {
            self.points.remove(0);
            self.byte_labels.remove(0);
            self.needs_rebuild = true;
            self.inserts_since_rebuild = 0;
        }
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub fn get_byte_label(&self, idx: usize) -> Option<u8> {
        self.byte_labels.get(idx).copied()
    }
}

impl Default for VpTree {
    fn default() -> Self {
        Self::new()
    }
}

pub struct KnnPredictor {
    vp_tree: VpTree,
    window_size: usize,
    k: usize,
    adaptive_k: bool,
    min_k: usize,
    max_k: usize,
    epsilon: f32,
    last_feature: Option<[f32; KNN_FEATURE_DIM]>,
    last_probs: Option<[f32; 256]>,
}

impl KnnPredictor {
    pub fn new() -> Self {
        Self::with_capacity(KNN_WINDOW_SIZE, KNN_DEFAULT_K)
    }

    pub fn with_capacity(window_size: usize, k: usize) -> Self {
        Self {
            vp_tree: VpTree::new(),
            window_size,
            k,
            adaptive_k: true,
            min_k: KNN_MIN_K,
            max_k: KNN_MAX_K,
            epsilon: KNN_EPSILON,
            last_feature: None,
            last_probs: None,
        }
    }

    pub fn with_adaptive_k(mut self, adaptive: bool) -> Self {
        self.adaptive_k = adaptive;
        self
    }

    pub fn compute_adaptive_k(&self, local_entropy: Option<f32>) -> usize {
        if !self.adaptive_k {
            return self.k;
        }

        let entropy = match local_entropy {
            Some(e) => e,
            None => return self.k,
        };

        let max_entropy = 8.0f32;
        let entropy_ratio = (entropy / max_entropy).clamp(0.0, 1.0);

        let k_range = self.max_k as f32 - self.min_k as f32;
        let adjusted_k = self.min_k as f32 + k_range * (1.0 - entropy_ratio);

        (adjusted_k as usize).clamp(self.min_k, self.max_k)
    }

    fn predict_probs_internal(&self, neighbors: &[(f32, usize)]) -> [f32; 256] {
        let mut probs = [self.epsilon; 256];

        if neighbors.is_empty() {
            let uniform = 1.0 / 256.0;
            for p in &mut probs {
                *p = uniform;
            }
            return probs;
        }

        let mut weights = [0.0f32; 256];
        let mut total_weight = 0.0f32;

        for &(dist, idx) in neighbors {
            if idx < self.vp_tree.byte_labels.len() {
                let byte_val = self.vp_tree.byte_labels[idx] as usize;
                let weight = 1.0 / (dist + self.epsilon);
                weights[byte_val] += weight;
                total_weight += weight;
            }
        }

        if total_weight > 0.0 {
            for i in 0..256 {
                probs[i] = weights[i] / total_weight;
            }
        }

        let sum: f32 = probs.iter().sum();
        if sum > 0.0 {
            for p in &mut probs {
                *p /= sum;
            }
        }

        probs
    }

    pub fn predict_logits(&mut self, feature: &[f32; KNN_FEATURE_DIM]) -> [f32; 256] {
        let k = self.compute_adaptive_k(None);
        let neighbors = self.vp_tree.query_knn(feature, k);
        let probs = self.predict_probs_internal(&neighbors);

        self.last_feature = Some(*feature);
        self.last_probs = Some(probs);

        let mut logits = [0.0f32; 256];
        for i in 0..256 {
            let p = probs[i].clamp(self.epsilon, 1.0 - self.epsilon);
            logits[i] = (p / (1.0 - p)).ln();
        }

        logits
    }

    pub fn predict_probs(&mut self, feature: &[f32; KNN_FEATURE_DIM]) -> [f32; 256] {
        let k = self.compute_adaptive_k(None);
        let neighbors = self.vp_tree.query_knn(feature, k);
        self.predict_probs_internal(&neighbors)
    }

    pub fn update(&mut self, feature: [f32; KNN_FEATURE_DIM], observed_byte: u8) {
        self.vp_tree.insert(feature, observed_byte);

        while self.vp_tree.len() > self.window_size {
            self.vp_tree.remove_oldest();
        }
    }

    pub fn predict_and_update(
        &mut self,
        feature: [f32; KNN_FEATURE_DIM],
        observed_byte: u8,
    ) -> [f32; 256] {
        let logits = self.predict_logits(&feature);
        self.update(feature, observed_byte);
        logits
    }

    pub fn len(&self) -> usize {
        self.vp_tree.len()
    }

    pub fn reset(&mut self) {
        self.vp_tree = VpTree::new();
        self.last_feature = None;
        self.last_probs = None;
    }
}

impl Default for KnnPredictor {
    fn default() -> Self {
        Self::new()
    }
}

pub struct KnnModel {
    predictor: KnnPredictor,
    feature_builder: FeatureVecBuilder,
    history: Vec<u8>,
}

impl KnnModel {
    pub fn new() -> Self {
        Self {
            predictor: KnnPredictor::new(),
            feature_builder: FeatureVecBuilder::new(),
            history: Vec::new(),
        }
    }

    pub fn predict(&mut self, byte: u8) -> [f32; 256] {
        let feature =
            self.feature_builder
                .build(&self.history, None, self.history.len(), 0, false, 0);
        let logits = self.predictor.predict_and_update(feature, byte);
        self.feature_builder.update(byte);
        self.history.push(byte);
        logits
    }

    pub fn len(&self) -> usize {
        self.predictor.len()
    }

    pub fn reset(&mut self) {
        self.predictor.reset();
        self.feature_builder = FeatureVecBuilder::new();
        self.history.clear();
    }
}

impl Default for KnnModel {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vp_tree_insert_and_query() {
        let mut tree = VpTree::new();

        for i in 0..10 {
            let mut point = [0.0f32; KNN_FEATURE_DIM];
            point[0] = i as f32;
            tree.insert(point, i as u8);
        }

        let query = [5.0f32; KNN_FEATURE_DIM];
        let neighbors = tree.query_knn(&query, 3);

        assert!(!neighbors.is_empty());
        assert!(neighbors.len() <= 3);
    }

    #[test]
    fn test_knn_predictor_basic() {
        let mut predictor = KnnPredictor::new();

        let data = b"hello world hello world hello world";
        for &byte in data {
            let mut feature = [0.0f32; KNN_FEATURE_DIM];
            feature[0] = byte as f32 / 255.0;
            let logits = predictor.predict_logits(&feature);
            predictor.update(feature, byte);
            assert_eq!(logits.len(), 256);
            for logit in &logits {
                assert!(logit.is_finite());
            }
        }

        assert_eq!(predictor.len(), data.len());
    }

    #[test]
    fn test_knn_adaptive_k() {
        let predictor = KnnPredictor::new().with_adaptive_k(true);

        assert_eq!(predictor.compute_adaptive_k(None), KNN_DEFAULT_K);
        assert_eq!(predictor.compute_adaptive_k(Some(0.0)), KNN_MAX_K);
        assert_eq!(predictor.compute_adaptive_k(Some(8.0)), KNN_MIN_K);
    }

    #[test]
    fn test_window_eviction() {
        let mut predictor = KnnPredictor::with_capacity(10, 5);

        for i in 0..20 {
            let mut feature = [0.0f32; KNN_FEATURE_DIM];
            feature[0] = i as f32;
            predictor.update(feature, i as u8);
        }

        assert_eq!(predictor.len(), 10);
    }

    #[test]
    fn test_model_update() {
        let mut predictor = KnnPredictor::new();

        let mut feature = [0.0f32; KNN_FEATURE_DIM];
        feature[0] = 1.0;
        predictor.update(feature, b'h');

        assert_eq!(predictor.len(), 1);

        feature[0] = 2.0;
        predictor.update(feature, b'e');

        assert_eq!(predictor.len(), 2);
    }

    #[test]
    fn test_knn_model() {
        let mut model = KnnModel::new();

        let data = b"test data for knn model";
        for &byte in data {
            let logits = model.predict(byte);
            assert_eq!(logits.len(), 256);
        }

        assert_eq!(model.len(), data.len());
    }

    #[test]
    fn test_predict_and_update() {
        let mut predictor = KnnPredictor::new();

        let feature1 = [1.0f32; KNN_FEATURE_DIM];
        let feature2 = [2.0f32; KNN_FEATURE_DIM];

        let logits1 = predictor.predict_and_update(feature1, b'a');
        assert_eq!(predictor.len(), 1);

        let logits2 = predictor.predict_and_update(feature2, b'b');
        assert_eq!(predictor.len(), 2);

        assert_eq!(logits1.len(), 256);
        assert_eq!(logits2.len(), 256);
    }
}

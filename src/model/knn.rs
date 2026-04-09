//! K-Nearest Neighbors model with VP-tree for efficient nearest neighbor search.
//!
//! This module implements a KNN classifier specifically designed for compression
//! probability prediction. It uses a VP-tree (Vantage Point tree) for O(log n)
//! nearest neighbor queries in high-dimensional feature space.
//!
//! The model maintains a sliding window of recent (feature_vector, next_byte)
//! training examples and predicts probability distributions over the next byte
//! based on frequency-weighted voting among K nearest neighbors.

use std::{
    cmp::Ordering,
    collections::BinaryHeap,
    fs,
    io::{self, Cursor, Read},
    ops::Range,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use arithmetic_coding::Model;

use super::{ALPHABET_SIZE, MAX_DENOM, NUM_SLOTS, cm::blend_f64_to_cumul};
use crate::model::feature_vec::{FEATURE_DIM as KNN_FEATURE_DIM, FeatureVecBuilder};
const KNN_WINDOW_SIZE: usize = 4096;
const KNN_DEFAULT_K: usize = 16;
const KNN_MIN_K: usize = 4;
const KNN_MAX_K: usize = 32;
const KNN_EPSILON: f32 = 1e-6;
const KNN_REBUILD_INTERVAL: usize = 256;
const KNN_BOOTSTRAP_MAGIC: &[u8; 4] = b"KNN1";
const KNN_BOOTSTRAP_VERSION: u32 = 1;

static KNN_WEIGHTS_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn knn_weights_dir() -> PathBuf {
    KNN_WEIGHTS_DIR
        .get_or_init(|| {
            std::env::var("KNN_WEIGHTS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("ml/weights/knn"))
        })
        .clone()
}

fn read_u8(cursor: &mut Cursor<&[u8]>) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    cursor.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn read_u32(cursor: &mut Cursor<&[u8]>) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    cursor.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_f32(cursor: &mut Cursor<&[u8]>) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    cursor.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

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
    active_start: usize,
    needs_rebuild: bool,
    inserts_since_rebuild: usize,
}

impl VpTree {
    pub fn new() -> Self {
        Self {
            root: None,
            points: Vec::new(),
            byte_labels: Vec::new(),
            active_start: 0,
            needs_rebuild: false,
            inserts_since_rebuild: 0,
        }
    }

    fn compact_front(&mut self) {
        if self.active_start == 0 {
            return;
        }

        self.points.drain(..self.active_start);
        self.byte_labels.drain(..self.active_start);
        self.active_start = 0;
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
        if self.active_start > 0 {
            self.compact_front();
        }

        if self.points.is_empty() {
            self.root = None;
            self.needs_rebuild = false;
            self.inserts_since_rebuild = 0;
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

    pub fn trim_to_window(&mut self, window_size: usize) {
        let active_len = self.len();
        let max_active_len = window_size.saturating_add(KNN_REBUILD_INTERVAL);
        if active_len <= max_active_len {
            return;
        }

        self.active_start = self.points.len().saturating_sub(window_size);
        self.needs_rebuild = true;
        self.inserts_since_rebuild = 0;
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
        if self.root.is_none() && !self.is_empty() {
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

    pub fn len(&self) -> usize {
        self.points.len().saturating_sub(self.active_start)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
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

    pub fn from_bootstrap(
        points: Vec<[f32; KNN_FEATURE_DIM]>,
        labels: Vec<u8>,
        window_size: usize,
        k: usize,
        adaptive_k: bool,
        min_k: usize,
        max_k: usize,
        epsilon: f32,
    ) -> Self {
        let mut predictor = Self::with_capacity(window_size, k);
        predictor.adaptive_k = adaptive_k;
        predictor.min_k = min_k;
        predictor.max_k = max_k;
        predictor.epsilon = epsilon;

        for (point, label) in points.into_iter().zip(labels.into_iter()) {
            predictor.update(point, label);
        }

        if !predictor.vp_tree.is_empty() {
            predictor.vp_tree.rebuild();
        }

        predictor
    }

    pub fn load_bootstrap(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let mut cursor = Cursor::new(bytes.as_slice());

        let mut magic = [0u8; 4];
        cursor.read_exact(&mut magic)?;
        if &magic != KNN_BOOTSTRAP_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid KNN bootstrap magic in {}", path.display()),
            ));
        }

        let version = read_u32(&mut cursor)?;
        if version != KNN_BOOTSTRAP_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported KNN bootstrap version {} in {}",
                    version,
                    path.display()
                ),
            ));
        }

        let feature_dim = read_u32(&mut cursor)? as usize;
        if feature_dim != KNN_FEATURE_DIM {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "KNN bootstrap feature dimension {} does not match runtime {}",
                    feature_dim, KNN_FEATURE_DIM
                ),
            ));
        }

        let point_count = read_u32(&mut cursor)? as usize;
        let window_size = read_u32(&mut cursor)? as usize;
        let k = read_u32(&mut cursor)? as usize;
        let adaptive_k = read_u8(&mut cursor)? != 0;
        let min_k = read_u32(&mut cursor)? as usize;
        let max_k = read_u32(&mut cursor)? as usize;
        let epsilon = read_f32(&mut cursor)?;

        let mut points = Vec::with_capacity(point_count);
        for _ in 0..point_count {
            let mut point = [0.0f32; KNN_FEATURE_DIM];
            for value in &mut point {
                *value = read_f32(&mut cursor)?;
            }
            points.push(point);
        }

        let mut labels = Vec::with_capacity(point_count);
        for _ in 0..point_count {
            labels.push(read_u8(&mut cursor)?);
        }

        Ok(Self::from_bootstrap(
            points,
            labels,
            window_size,
            k,
            adaptive_k,
            min_k,
            max_k,
            epsilon,
        ))
    }

    pub fn load_default() -> io::Result<Self> {
        Self::load_bootstrap(&knn_weights_dir().join("knn_bootstrap.bin"))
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
        self.vp_tree.trim_to_window(self.window_size);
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
    cumul: [u32; NUM_SLOTS + 1],
}

impl KnnModel {
    fn cold_start() -> Self {
        let mut model = Self {
            predictor: KnnPredictor::new(),
            feature_builder: FeatureVecBuilder::new(),
            history: Vec::with_capacity(8),
            cumul: [0u32; NUM_SLOTS + 1],
        };
        model.rebuild_cumul();
        model
    }

    pub fn new() -> Self {
        Self::load_default().unwrap_or_else(|_| Self::cold_start())
    }

    fn current_feature(&self) -> [f32; KNN_FEATURE_DIM] {
        self.feature_builder
            .build(&self.history, None, self.history.len(), 0, false, 0, 0)
    }

    fn rebuild_cumul(&mut self) {
        let probs = self.predictor.predict_probs(&self.current_feature());
        let mut blend = [0.0f64; NUM_SLOTS];
        for (index, &prob) in probs.iter().enumerate() {
            blend[index] = prob as f64;
        }
        blend[ALPHABET_SIZE] = KNN_EPSILON as f64;
        blend_f64_to_cumul(&blend, &mut self.cumul);
    }

    fn observe_byte(&mut self, byte: u8) {
        let feature = self.current_feature();
        self.predictor.update(feature, byte);
        self.feature_builder.update(byte);
        self.history.push(byte);
        if self.history.len() > 8 {
            self.history.remove(0);
        }
    }

    pub fn from_predictor(predictor: KnnPredictor) -> Self {
        let mut model = Self {
            predictor,
            feature_builder: FeatureVecBuilder::new(),
            history: Vec::with_capacity(8),
            cumul: [0u32; NUM_SLOTS + 1],
        };
        model.rebuild_cumul();
        model
    }

    pub fn load_bootstrap(path: &Path) -> io::Result<Self> {
        Ok(Self::from_predictor(KnnPredictor::load_bootstrap(path)?))
    }

    pub fn load_default() -> io::Result<Self> {
        Ok(Self::from_predictor(KnnPredictor::load_default()?))
    }

    pub fn predict(&mut self, byte: u8) -> [f32; 256] {
        let feature = self.current_feature();
        let logits = self.predictor.predict_logits(&feature);
        self.observe_byte(byte);
        self.rebuild_cumul();
        logits
    }

    pub fn len(&self) -> usize {
        self.predictor.len()
    }

    pub fn reset(&mut self) {
        self.predictor.reset();
        self.feature_builder = FeatureVecBuilder::new();
        self.history.clear();
        self.rebuild_cumul();
    }
}

impl Model for KnnModel {
    type Symbol = u8;
    type ValueError = std::convert::Infallible;
    type B = u32;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let slot = symbol.map_or(ALPHABET_SIZE, |&byte| byte as usize);
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.cumul[NUM_SLOTS]
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let slot = self
            .cumul
            .partition_point(|&cumulative| cumulative <= value)
            .saturating_sub(1);
        if slot >= ALPHABET_SIZE {
            None
        } else {
            Some(slot as u8)
        }
    }

    fn update(&mut self, symbol: Option<&u8>) {
        if let Some(&byte) = symbol {
            self.observe_byte(byte);
        }
        self.rebuild_cumul();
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
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(name: &str) -> PathBuf {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before unix epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("{name}_{suffix}.bin"))
    }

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
        let mut model = KnnModel::cold_start();

        let data = b"test data for knn model";
        for &byte in data {
            let logits = model.predict(byte);
            assert_eq!(logits.len(), 256);
        }

        assert_eq!(model.len(), data.len());
    }

    #[test]
    fn test_knn_model_arithmetic_interface() {
        let mut model = KnnModel::cold_start();

        let initial = model.probability(Some(&b'a')).unwrap();
        assert!(initial.end > initial.start);
        assert!(model.denominator() > 0);

        model.update(Some(&b'a'));
        let updated = model.probability(Some(&b'a')).unwrap();
        assert!(updated.end > updated.start);
        assert!(model.denominator() <= MAX_DENOM);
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

    #[test]
    fn test_load_knn_bootstrap() {
        let path = unique_temp_path("knn_bootstrap");

        let points = [[0.25f32; KNN_FEATURE_DIM], [0.75f32; KNN_FEATURE_DIM]];
        let labels = [b'a', b'b'];

        let mut bytes = Vec::new();
        bytes.extend_from_slice(KNN_BOOTSTRAP_MAGIC);
        bytes.extend_from_slice(&KNN_BOOTSTRAP_VERSION.to_le_bytes());
        bytes.extend_from_slice(&(KNN_FEATURE_DIM as u32).to_le_bytes());
        bytes.extend_from_slice(&(points.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(8u32).to_le_bytes());
        bytes.extend_from_slice(&(4u32).to_le_bytes());
        bytes.push(1);
        bytes.extend_from_slice(&(2u32).to_le_bytes());
        bytes.extend_from_slice(&(8u32).to_le_bytes());
        bytes.extend_from_slice(&1e-6f32.to_le_bytes());
        for point in &points {
            for value in point {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&labels);

        fs::write(&path, bytes).expect("failed to write KNN bootstrap fixture");

        let predictor = KnnPredictor::load_bootstrap(&path).expect("failed to load bootstrap");
        assert_eq!(predictor.len(), 2);

        let _ = fs::remove_file(path);
    }
}

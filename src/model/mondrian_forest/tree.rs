use std::f32::consts::E;

use rand::prelude::*;

use super::{DEFAULT_MONDRIAN_SEED};
use super::sampling::{sample_split, should_split};
use super::types::{MondrianNode, TreeStats};

#[derive(Debug, Clone)]
pub struct MondrianTree {
    pub(crate) n_classes: usize,
    pub(crate) feature_dim: usize,
    pub(crate) discount_param: f32,
    pub(crate) max_depth: i32,
    pub(crate) seed: u64,
    pub(crate) root: MondrianNode,
    pub(crate) stats: TreeStats,
    pub(crate) rng: StdRng,
}

impl MondrianTree {
    pub fn new(n_classes: usize, feature_dim: usize) -> Self {
        Self::with_params(n_classes, feature_dim, 10.0, 20, DEFAULT_MONDRIAN_SEED)
    }

    pub fn with_seed(n_classes: usize, feature_dim: usize, seed: u64) -> Self {
        Self::with_params(n_classes, feature_dim, 10.0, 20, seed)
    }

    pub fn with_params(
        n_classes: usize,
        feature_dim: usize,
        discount_param: f32,
        max_depth: i32,
        seed: u64,
    ) -> Self {
        Self {
            n_classes,
            feature_dim,
            discount_param,
            max_depth,
            seed,
            root: MondrianNode::new(feature_dim, n_classes),
            stats: TreeStats {
                n_samples: 0,
                n_nodes: 1,
            },
            rng: StdRng::seed_from_u64(seed),
        }
    }

    fn add_sample_recursive(
        node: &mut MondrianNode,
        x: &[f32],
        y: usize,
        parent_time: f32,
        max_depth: i32,
        rng: &mut StdRng,
    ) -> i32 {
        if node.is_leaf() {
            if should_split(node, x, max_depth, parent_time, rng) {
                let (split_dim, split_value, split_time) = sample_split(node, rng);

                if split_dim >= 0 {
                    let n_classes = node.counts.len();
                    let depth = node.depth + 1;

                    node.split_dim = split_dim;
                    node.split_value = split_value;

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
                        counts: vec![0i64; n_classes],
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
                        counts: vec![0i64; n_classes],
                        n_samples: 0,
                        depth,
                    }));

                    if x[split_dim as usize] <= split_value {
                        if let Some(ref mut left) = node.left {
                            let added = Self::add_sample_recursive(
                                left, x, y, split_time, max_depth, rng,
                            );
                            return 2 + added;
                        }
                    } else if let Some(ref mut right) = node.right {
                        let added = Self::add_sample_recursive(
                            right, x, y, split_time, max_depth, rng,
                        );
                        return 2 + added;
                    }
                    return 2;
                }
            }

            node.update_bounds(x);
            node.counts[y] += 1;
            node.n_samples += 1;
            return 0;
        }

        let split_dim = node.split_dim as usize;
        let split_value = node.split_value;

        if x[split_dim] <= split_value {
            if let Some(ref mut left) = node.left {
                return Self::add_sample_recursive(left, x, y, 0.0, max_depth, rng);
            }
        } else if let Some(ref mut right) = node.right {
            return Self::add_sample_recursive(right, x, y, 0.0, max_depth, rng);
        }

        0
    }

    pub fn update(&mut self, x: &[f32], y: usize) {
        let added_nodes =
            Self::add_sample_recursive(&mut self.root, x, y, 0.0, self.max_depth, &mut self.rng);
        self.stats.n_samples += 1;
        self.stats.n_nodes += added_nodes;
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

            return node
                .counts
                .iter()
                .map(|&c| {
                    let p = (c as f64 + 1.0) / total;
                    (1.0 - discount) * p as f32 + discount * prior
                })
                .collect();
        }

        let split_dim = node.split_dim as usize;

        if x[split_dim] <= node.split_value {
            node.left
                .as_ref()
                .map(|left| self.predict_proba_at(left, x))
                .unwrap_or_else(|| vec![1.0 / self.n_classes as f32; self.n_classes])
        } else {
            node.right
                .as_ref()
                .map(|right| self.predict_proba_at(right, x))
                .unwrap_or_else(|| vec![1.0 / self.n_classes as f32; self.n_classes])
        }
    }

    pub fn predict_proba(&self, x: &[f32]) -> Vec<f32> {
        self.predict_proba_at(&self.root, x)
    }

    pub fn predict(&self, x: &[f32]) -> usize {
        self.predict_proba(x)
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
        let left_count = node
            .left
            .as_ref()
            .map(|n| self.count_nodes_recursive(n))
            .unwrap_or(0);
        let right_count = node
            .right
            .as_ref()
            .map(|n| self.count_nodes_recursive(n))
            .unwrap_or(0);
        1 + left_count + right_count
    }

    pub fn reset(&mut self) {
        self.reset_with_seed(self.seed);
    }

    pub(crate) fn reset_with_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.root = MondrianNode::new(self.feature_dim, self.n_classes);
        self.stats = TreeStats {
            n_samples: 0,
            n_nodes: 1,
        };
        self.rng = StdRng::seed_from_u64(seed);
    }
}

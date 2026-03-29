//! XGBoost meta-selector model for compression model confidence weighting.
//!
//! This module implements a pure-Rust XGBoost inference engine that loads
//! pre-trained XGBoost models from JSON files and predicts confidence weights
//! for each compression model based on the 41-dimensional feature vector.
//!
//! XGBoost is used as a meta-selector: instead of predicting the next byte,
//! it predicts which subset of the other compression models is likely to be
//! most accurate for the current context.

use std::path::PathBuf;
use std::sync::OnceLock;

use serde::Deserialize;

use crate::model::feature_vec::FeatureVecBuilder;

pub const NUM_MODELS: usize = 14;

pub const MODEL_NAMES: [&str; NUM_MODELS] = [
    "ppm_1",
    "ppm_2",
    "ppm_4",
    "ppm_8",
    "markov_n",
    "ctw",
    "fenwick_0",
    "fenwick_1",
    "match_model",
    "sam",
    "mamba3",
    "rwkv",
    "knn",
    "mondrian",
];

static XGB_WEIGHTS_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn xgb_weights_dir() -> PathBuf {
    XGB_WEIGHTS_DIR
        .get_or_init(|| {
            std::env::var("XGB_WEIGHTS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("weights/xgb"))
        })
        .clone()
}

#[derive(Debug, Clone, Deserialize)]
struct XgbJsonRoot {
    learner: XgbLearner,
}

#[derive(Debug, Clone, Deserialize)]
struct XgbLearner {
    learner_model_param: LearnerModelParam,
    gradient_booster: GradientBooster,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct LearnerModelParam {
    #[serde(rename = "base_score")]
    base_score: String,
    #[serde(rename = "num_feature")]
    num_feature: String,
    #[serde(rename = "num_class")]
    num_class: String,
}

#[derive(Debug, Clone, Deserialize)]
struct GradientBooster {
    model: GbtreeModel,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct GbtreeModel {
    #[serde(rename = "gbtree_model_param")]
    gbtree_model_param: GbtreeModelParam,
    #[serde(rename = "trees")]
    trees: Vec<XgbTree>,
    #[serde(rename = "tree_info")]
    tree_info: Vec<i32>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct GbtreeModelParam {
    #[serde(rename = "num_trees")]
    num_trees: String,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct XgbTree {
    id: i32,
    #[serde(rename = "left_children")]
    left_children: Vec<i32>,
    #[serde(rename = "right_children")]
    right_children: Vec<i32>,
    #[serde(rename = "split_conditions")]
    split_conditions: Vec<f32>,
    #[serde(rename = "split_indices")]
    split_indices: Vec<i32>,
    #[serde(rename = "default_left")]
    default_left: XgbByteArray,
    #[serde(rename = "base_weights")]
    base_weights: Vec<f32>,
    #[serde(rename = "loss_changes")]
    loss_changes: Vec<f32>,
    #[serde(rename = "sum_hessian")]
    sum_hessian: Vec<f32>,
    #[serde(rename = "base_weight")]
    base_weight: Option<f32>,
    #[serde(rename = "leaf_child_count")]
    leaf_child_count: Option<Vec<i32>>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum XgbByteArray {
    Bytes(Vec<u8>),
    Ints(Vec<i32>),
}

impl XgbByteArray {
    fn get_bool(&self, index: usize) -> bool {
        match self {
            XgbByteArray::Bytes(bytes) => bytes.get(index).copied().unwrap_or(0) == 1,
            XgbByteArray::Ints(ints) => ints.get(index).copied().unwrap_or(0) == 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct XgbTreeData {
    left_children: Vec<i32>,
    right_children: Vec<i32>,
    split_conditions: Vec<f32>,
    split_indices: Vec<i32>,
    default_left: Vec<bool>,
    base_weights: Vec<f32>,
}

impl From<XgbTree> for XgbTreeData {
    fn from(tree: XgbTree) -> Self {
        let default_left: Vec<bool> = (0..tree.left_children.len())
            .map(|i| tree.default_left.get_bool(i))
            .collect();

        Self {
            left_children: tree.left_children,
            right_children: tree.right_children,
            split_conditions: tree.split_conditions,
            split_indices: tree.split_indices,
            default_left,
            base_weights: tree.base_weights,
        }
    }
}

#[derive(Debug, Clone)]
pub struct XgbRegressorModel {
    trees: Vec<XgbTreeData>,
    base_score: f32,
}

impl XgbRegressorModel {
    fn predict_single_tree(&self, features: &[f32], tree: &XgbTreeData) -> f32 {
        let mut node = 0usize;

        loop {
            if tree.left_children[node] == -1 {
                return tree.base_weights[node];
            }

            let feat_idx = tree.split_indices[node] as usize;
            if feat_idx >= features.len() {
                return tree.base_weights[node];
            }

            let split_val = tree.split_conditions[node];
            let go_left = if features[feat_idx] <= split_val {
                true
            } else {
                tree.default_left[node]
            };

            node = if go_left {
                tree.left_children[node] as usize
            } else {
                tree.right_children[node] as usize
            };
        }
    }

    pub fn predict(&self, features: &[f32; 41]) -> f32 {
        let mut sum = self.base_score;

        for tree in &self.trees {
            sum += self.predict_single_tree(features, tree);
        }

        sum
    }
}

#[derive(Debug, Clone)]
pub struct XgbMetaSelector {
    models: Vec<XgbRegressorModel>,
    model_names: Vec<String>,
}

impl XgbMetaSelector {
    pub fn load() -> Self {
        let mut models = Vec::with_capacity(NUM_MODELS);
        let mut model_names = Vec::with_capacity(NUM_MODELS);

        for name in &MODEL_NAMES {
            let model = Self::load_model(name);
            models.push(model);
            model_names.push(name.to_string());
        }

        Self {
            models,
            model_names,
        }
    }

    fn load_model(model_name: &str) -> XgbRegressorModel {
        let path = xgb_weights_dir().join(format!("xgb_{model_name}.json"));

        if !path.exists() {
            panic!(
                "XGBoost weights not found at {:?}. Run training first: uv run ml train-xgb",
                path
            );
        }

        let content = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!("Failed to read XGBoost weights at {:?}: {}", path, e);
        });

        let json: XgbJsonRoot = serde_json::from_str(&content).unwrap_or_else(|e| {
            panic!("Failed to parse XGBoost JSON at {:?}: {}", path, e);
        });

        let base_score: f32 = json
            .learner
            .learner_model_param
            .base_score
            .parse()
            .unwrap_or(0.5);

        let trees: Vec<XgbTreeData> = json
            .learner
            .gradient_booster
            .model
            .trees
            .into_iter()
            .map(XgbTreeData::from)
            .collect();

        XgbRegressorModel { trees, base_score }
    }

    pub fn predict_confidence_weights(&self, features: &[f32; 41]) -> [f32; NUM_MODELS] {
        let mut predicted_errors = [0.0f32; NUM_MODELS];

        for (i, model) in self.models.iter().enumerate() {
            predicted_errors[i] = model.predict(features);
        }

        let mut confidence_weights = [0.0f32; NUM_MODELS];
        for i in 0..NUM_MODELS {
            confidence_weights[i] = 1.0 / (predicted_errors[i] + 1.0);
        }

        let sum: f32 = confidence_weights.iter().sum();
        if sum > 0.0 {
            for w in &mut confidence_weights {
                *w /= sum;
            }
        } else {
            let uniform = 1.0 / NUM_MODELS as f32;
            for w in &mut confidence_weights {
                *w = uniform;
            }
        }

        confidence_weights
    }

    pub fn get_model_names(&self) -> &[String] {
        &self.model_names
    }
}

pub struct XgbModel {
    selector: XgbMetaSelector,
    feature_builder: FeatureVecBuilder,
    history: Vec<u8>,
}

impl XgbModel {
    pub fn new() -> Self {
        Self {
            selector: XgbMetaSelector::load(),
            feature_builder: FeatureVecBuilder::new(),
            history: Vec::with_capacity(256),
        }
    }

    pub fn predict(&mut self, byte: u8) -> [f32; NUM_MODELS] {
        let feature =
            self.feature_builder
                .build(&self.history, None, self.history.len(), 0, false, 0);
        let weights = self.selector.predict_confidence_weights(&feature);
        self.feature_builder.update(byte);
        self.history.push(byte);
        if self.history.len() > 256 {
            self.history.remove(0);
        }
        weights
    }

    pub fn predict_with_features(&self, features: &[f32; 41]) -> [f32; NUM_MODELS] {
        self.selector.predict_confidence_weights(features)
    }

    pub fn model_names(&self) -> &[String] {
        self.selector.get_model_names()
    }

    pub fn reset(&mut self) {
        self.feature_builder = FeatureVecBuilder::new();
        self.history.clear();
    }
}

impl Default for XgbModel {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_names_count() {
        assert_eq!(MODEL_NAMES.len(), NUM_MODELS);
    }

    #[test]
    fn test_confidence_weights_normalize() {
        let mut weights = [0.1f32; NUM_MODELS];
        weights[0] = 0.0;
        weights[1] = 10.0;

        let sum: f32 = weights.iter().sum();
        if sum > 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        }

        let new_sum: f32 = weights.iter().sum();
        assert!((new_sum - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_fallback_weights_uniform() {
        let mut confidence_weights = [0.0f32; NUM_MODELS];

        let sum: f32 = confidence_weights.iter().sum();
        if sum > 0.0 {
            for w in &mut confidence_weights {
                *w /= sum;
            }
        } else {
            let uniform = 1.0 / NUM_MODELS as f32;
            for w in &mut confidence_weights {
                *w = uniform;
            }
        }

        for w in &confidence_weights {
            assert!((*w - 1.0 / NUM_MODELS as f32).abs() < 0.001);
        }
    }

    #[test]
    fn test_xgb_weights_dir_default() {
        let dir = xgb_weights_dir();
        assert!(dir.to_str().unwrap().ends_with("weights/xgb"));
    }

    #[test]
    #[ignore = "requires XGBoost weights to be trained first"]
    fn test_xgb_predict_with_feature_builder() {
        use crate::model::feature_vec::FeatureVecBuilder;

        let mut xgb = XgbModel::new();
        let mut fb = FeatureVecBuilder::new();
        let mut history = Vec::new();

        for i in 0..10 {
            let byte = (i * 17) as u8;
            let feature = fb.build(&history, None, history.len(), 0, false, 0);
            let _weights = xgb.predict_with_features(&feature);
            fb.update(byte);
            history.push(byte);
        }

        let weights = xgb.predict(b'x');
        assert_eq!(weights.len(), NUM_MODELS);

        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }

    #[test]
    #[ignore = "requires XGBoost weights to be trained first"]
    fn test_xgb_with_trained_weights() {
        use crate::model::feature_vec::FeatureVecBuilder;

        let mut xgb = XgbModel::new();
        let mut fb = FeatureVecBuilder::new();
        let mut history = Vec::new();

        for i in 0..10 {
            let byte = (i * 17) as u8;
            let feature = fb.build(&history, None, history.len(), 0, false, 0);
            let _weights = xgb.predict_with_features(&feature);
            fb.update(byte);
            history.push(byte);
        }

        let weights = xgb.predict(b'x');
        assert_eq!(weights.len(), NUM_MODELS);

        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 0.01);
    }
}

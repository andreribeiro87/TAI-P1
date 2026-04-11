use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use serde::Deserialize;

use crate::{model::ModelKind, transformation::learned_reorder::TransformAction};

static XGB_WEIGHTS_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn xgb_weights_dir() -> PathBuf {
    XGB_WEIGHTS_DIR
        .get_or_init(|| {
            std::env::var("XGB_WEIGHTS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("ml/weights/xgb"))
        })
        .clone()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectorTransformMode {
    Raw,
    LearnedReorder,
}

impl SelectorTransformMode {
    pub(super) fn from_metadata(value: Option<&str>) -> Self {
        match value.unwrap_or("learned-reorder") {
            "raw" | "identity" | "none" => SelectorTransformMode::Raw,
            _ => SelectorTransformMode::LearnedReorder,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RankedModelCandidate {
    pub name: String,
    pub model_kind: ModelKind,
    pub predicted_cost: f32,
}

#[derive(Debug, Clone)]
pub struct RuntimeModelRecommendation {
    pub transform_actions: Vec<TransformAction>,
    pub transform_candidates: Vec<Vec<TransformAction>>,
    pub ranked_models: Vec<RankedModelCandidate>,
    pub top_k: usize,
    pub block_size: usize,
    pub objective: Option<String>,
    pub transform_mode: SelectorTransformMode,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct EmpiricalSelectorMetadata {
    pub(super) mode: Option<String>,
    pub(super) feature_dim: usize,
    pub(super) candidate_names: Vec<String>,
    pub(super) top_k: Option<usize>,
    pub(super) block_size: Option<usize>,
    pub(super) objective: Option<String>,
    pub(super) transform_mode: Option<String>,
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
struct LearnerModelParam {
    #[serde(rename = "base_score")]
    base_score: String,
    #[serde(default)]
    num_class: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct GradientBooster {
    model: GbtreeModel,
}

#[derive(Debug, Clone, Deserialize)]
struct GbtreeModel {
    #[serde(rename = "trees")]
    trees: Vec<XgbTree>,
}

#[derive(Debug, Clone, Deserialize)]
struct XgbTree {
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
pub(super) struct XgbTreeData {
    pub(super) left_children: Vec<i32>,
    pub(super) right_children: Vec<i32>,
    pub(super) split_conditions: Vec<f32>,
    pub(super) split_indices: Vec<i32>,
    pub(super) default_left: Vec<bool>,
    pub(super) base_weights: Vec<f32>,
}

impl From<XgbTree> for XgbTreeData {
    fn from(tree: XgbTree) -> Self {
        let default_left: Vec<bool> = (0..tree.left_children.len())
            .map(|index| tree.default_left.get_bool(index))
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
pub(super) struct XgbRegressorModel {
    pub(super) trees: Vec<XgbTreeData>,
    pub(super) base_score: f32,
}

impl XgbRegressorModel {
    pub(super) fn load(path: &Path) -> io::Result<Self> {
        let content = fs::read_to_string(path)?;
        Self::load_from_json(&path.display().to_string(), &content)
    }

    pub(super) fn load_from_json(source: &str, content: &str) -> io::Result<Self> {
        let json: XgbJsonRoot = serde_json::from_str(content).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("failed to parse XGBoost JSON at {source}: {err}"),
            )
        })?;

        let base_score = json
            .learner
            .learner_model_param
            .base_score
            .parse()
            .unwrap_or(0.5);
        let trees = json
            .learner
            .gradient_booster
            .model
            .trees
            .into_iter()
            .map(XgbTreeData::from)
            .collect();
        Ok(Self { trees, base_score })
    }

    pub(super) fn predict_single_tree(&self, features: &[f32], tree: &XgbTreeData) -> f32 {
        let mut node = 0usize;
        loop {
            if tree.left_children[node] == -1 {
                return tree.base_weights[node];
            }

            let feature_index = tree.split_indices[node] as usize;
            if feature_index >= features.len() {
                return tree.base_weights[node];
            }

            let go_left = if features[feature_index] <= tree.split_conditions[node] {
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

    pub(super) fn predict(&self, features: &[f32]) -> f32 {
        let mut sum = self.base_score;
        for tree in &self.trees {
            sum += self.predict_single_tree(features, tree);
        }
        sum
    }
}

#[derive(Debug, Clone)]
pub(super) struct CandidateRegressor {
    pub(super) name: String,
    pub(super) model_kind: ModelKind,
    pub(super) regressor: XgbRegressorModel,
}

#[derive(Debug, Clone)]
pub struct XgbMulticlassModel {
    trees: Vec<XgbTreeData>,
    base_score: f32,
    num_classes: usize,
}

impl XgbMulticlassModel {
    pub fn load(path: &Path) -> io::Result<Self> {
        let content = fs::read_to_string(path)?;
        Self::load_from_json(&path.display().to_string(), &content)
    }

    pub fn load_from_json(source: &str, content: &str) -> io::Result<Self> {
        let json: XgbJsonRoot = serde_json::from_str(content).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("failed to parse XGBoost JSON at {source}: {err}"),
            )
        })?;

        let base_score: f32 = json
            .learner
            .learner_model_param
            .base_score
            .parse()
            .unwrap_or(0.5);

        let num_classes: usize = json
            .learner
            .learner_model_param
            .num_class
            .as_deref()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2);

        let trees: Vec<XgbTreeData> = json
            .learner
            .gradient_booster
            .model
            .trees
            .into_iter()
            .map(XgbTreeData::from)
            .collect();

        Ok(Self {
            trees,
            base_score,
            num_classes,
        })
    }

    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    pub fn predict_class_scores(&self, features: &[f32]) -> Vec<f32> {
        let mut scores = vec![self.base_score; self.num_classes];
        for (tree_idx, tree) in self.trees.iter().enumerate() {
            let class_idx = tree_idx % self.num_classes;
            scores[class_idx] += predict_single_tree(features, tree);
        }
        scores
    }

    pub fn predict_ranked_indices(&self, features: &[f32]) -> Vec<usize> {
        let scores = self.predict_class_scores(features);
        let mut indexed: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
        indexed.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        indexed.into_iter().map(|(idx, _)| idx).collect()
    }
}

fn predict_single_tree(features: &[f32], tree: &XgbTreeData) -> f32 {
    let mut node = 0usize;
    loop {
        if tree.left_children[node] == -1 {
            return tree.base_weights[node];
        }

        let feature_index = tree.split_indices[node] as usize;
        if feature_index >= features.len() {
            return tree.base_weights[node];
        }

        let value = features[feature_index];
        let go_left = if value.is_nan() {
            tree.default_left[node]
        } else {
            value < tree.split_conditions[node]
        };

        node = if go_left {
            tree.left_children[node] as usize
        } else {
            tree.right_children[node] as usize
        };
    }
}

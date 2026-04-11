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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectorType {
    Regressors,
    Ranker,
}

impl SelectorType {
    pub(super) fn from_metadata(value: Option<&str>) -> Self {
        match value.unwrap_or("regressors") {
            "ranker" => SelectorType::Ranker,
            _ => SelectorType::Regressors,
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
    pub ranked_models: Vec<RankedModelCandidate>,
    pub top_k: usize,
    pub block_size: usize,
    pub objective: Option<String>,
    pub transform_mode: SelectorTransformMode,
}

#[derive(Debug, Clone, Deserialize)]
pub(super) struct EmpiricalSelectorMetadata {
    pub(super) mode: Option<String>,
    pub(super) selector_type: Option<String>,
    pub(super) feature_dim: usize,
    pub(super) context_feature_dim: Option<usize>,
    pub(super) candidate_feature_dim: Option<usize>,
    pub(super) candidate_names: Vec<String>,
    pub(super) top_k: Option<usize>,
    pub(super) block_size: Option<usize>,
    pub(super) objective: Option<String>,
    pub(super) transform_mode: Option<String>,
    pub(super) chain_source: Option<String>,
    pub(super) feature_mode: Option<String>,
    pub(super) model_filename: Option<String>,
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

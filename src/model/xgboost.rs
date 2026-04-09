//! Empirical XGBoost runtime selector for chunk-level model selection.
//!
//! The offline training pipeline writes one regressor per candidate model plus
//! a metadata file describing the feature dimension, transform mode, shortlist
//! size, and candidate set. This module loads those artifacts and ranks models
//! for a given byte chunk using the same reorder-feature extractor that was used
//! during training.

use std::{
    borrow::Cow,
    fs, io,
    path::{Path, PathBuf},
    sync::OnceLock,
    time::SystemTime,
};

use serde::Deserialize;

use crate::{
    model::ModelKind,
    transformation::{
        Transformation, apply_forward_chain,
        learned_reorder::{
            REORDER_INPUT_DIM, TransformAction, TransformPolicy, extract_mlp_features,
            select_transformations,
        },
    },
};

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
    fn from_metadata(value: Option<&str>) -> Self {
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
    pub ranked_models: Vec<RankedModelCandidate>,
    pub top_k: usize,
    pub block_size: usize,
    pub objective: Option<String>,
    pub transform_mode: SelectorTransformMode,
}

#[derive(Debug, Clone, Deserialize)]
struct EmpiricalSelectorMetadata {
    mode: Option<String>,
    feature_dim: usize,
    candidate_names: Vec<String>,
    top_k: Option<usize>,
    block_size: Option<usize>,
    objective: Option<String>,
    transform_mode: Option<String>,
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
struct XgbTreeData {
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
struct XgbRegressorModel {
    trees: Vec<XgbTreeData>,
    base_score: f32,
}

impl XgbRegressorModel {
    fn load(path: &Path) -> io::Result<Self> {
        let content = fs::read_to_string(path)?;
        let json: XgbJsonRoot = serde_json::from_str(&content).map_err(|err| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("failed to parse XGBoost JSON at {}: {err}", path.display()),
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

    fn predict_single_tree(&self, features: &[f32], tree: &XgbTreeData) -> f32 {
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

    fn predict(&self, features: &[f32]) -> f32 {
        let mut sum = self.base_score;
        for tree in &self.trees {
            sum += self.predict_single_tree(features, tree);
        }
        sum
    }
}

#[derive(Debug, Clone)]
struct CandidateRegressor {
    name: String,
    model_kind: ModelKind,
    regressor: XgbRegressorModel,
}

#[derive(Debug, Clone)]
pub struct EmpiricalXgbSelector {
    feature_dim: usize,
    top_k: usize,
    block_size: usize,
    objective: Option<String>,
    transform_mode: SelectorTransformMode,
    candidates: Vec<CandidateRegressor>,
}

impl EmpiricalXgbSelector {
    pub fn maybe_load() -> Option<Self> {
        match Self::load() {
            Ok(selector) => {
                eprintln!(
                    "[xgb] loaded empirical selector: {} candidates, top_k={}, block_size={}, feature_dim={}, transform_mode={:?}",
                    selector.candidates.len(),
                    selector.top_k,
                    selector.block_size,
                    selector.feature_dim,
                    selector.transform_mode,
                );
                Some(selector)
            }
            Err(err) => {
                eprintln!("[xgb] selector not available — falling back to legacy heuristic: {err}");
                None
            }
        }
    }

    pub fn load() -> io::Result<Self> {
        let dir = xgb_weights_dir();
        eprintln!("[xgb] loading empirical selector from {}", dir.display());
        let (metadata_path, metadata) = load_latest_empirical_metadata(&dir)?;
        eprintln!(
            "[xgb] metadata: {} (feature_dim={}, {} candidates)",
            metadata_path.display(),
            metadata.feature_dim,
            metadata.candidate_names.len()
        );
        if metadata.feature_dim != REORDER_INPUT_DIM {
            eprintln!(
                "[xgb] WARNING: metadata feature_dim={} but runtime produces REORDER_INPUT_DIM={}; \
                 will zero-pad runtime features to {} to match trained model",
                metadata.feature_dim, REORDER_INPUT_DIM, metadata.feature_dim
            );
        }

        let mut candidates = Vec::with_capacity(metadata.candidate_names.len());
        for name in &metadata.candidate_names {
            let model_kind = candidate_name_to_model_kind(name).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown empirical selector candidate '{name}'"),
                )
            })?;
            let regressor_path = dir.join(format!("xgb_{name}.json"));
            let regressor = XgbRegressorModel::load(&regressor_path)?;
            candidates.push(CandidateRegressor {
                name: name.clone(),
                model_kind,
                regressor,
            });
        }

        Ok(Self {
            feature_dim: metadata.feature_dim,
            top_k: metadata.top_k.unwrap_or(3).max(1),
            block_size: metadata.block_size.unwrap_or(65_536).max(1),
            objective: metadata.objective,
            transform_mode: SelectorTransformMode::from_metadata(
                metadata.transform_mode.as_deref(),
            ),
            candidates,
        })
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn candidate_count(&self) -> usize {
        self.candidates.len()
    }

    pub fn recommend_for_data(&self, data: &[u8]) -> io::Result<RuntimeModelRecommendation> {
        let transform_actions = match self.transform_mode {
            SelectorTransformMode::Raw => Vec::new(),
            SelectorTransformMode::LearnedReorder => select_transformations(data),
        };
        eprintln!(
            "[xgb] selected transform chain: {}",
            if transform_actions.is_empty() {
                "Identity".to_string()
            } else {
                transform_actions
                    .iter()
                    .map(|a| format!("{a:?}"))
                    .collect::<Vec<_>>()
                    .join(" → ")
            }
        );

        let transformed = transform_sample(data, &transform_actions);
        let raw_features = extract_mlp_features(transformed.as_ref());

        let feature_slice: Vec<f32> = if raw_features.len() == self.feature_dim {
            raw_features.to_vec()
        } else {
            // Pad with zeros or truncate to match the feature_dim the model was trained with.
            // Trees referencing out-of-bounds indices already default to base_weights[node],
            // so zero-padding is equivalent and allows using mismatched-dim artifacts.
            let mut padded = raw_features.to_vec();
            padded.resize(self.feature_dim, 0.0);
            eprintln!(
                "[xgb] feature dim mismatch: runtime={} model={} — zero-padding runtime features",
                raw_features.len(),
                self.feature_dim
            );
            padded
        };

        let mut ranked_models: Vec<RankedModelCandidate> = self
            .candidates
            .iter()
            .map(|candidate| RankedModelCandidate {
                name: candidate.name.clone(),
                model_kind: candidate.model_kind,
                predicted_cost: candidate.regressor.predict(&feature_slice),
            })
            .collect();
        ranked_models.sort_by(|left, right| left.predicted_cost.total_cmp(&right.predicted_cost));

        eprintln!(
            "[xgb] all ranked models ({} candidates):",
            ranked_models.len()
        );
        for (i, candidate) in ranked_models.iter().enumerate() {
            eprintln!(
                "  #{} {} — predicted_cost={:.4}",
                i + 1,
                candidate.name,
                candidate.predicted_cost
            );
        }

        Ok(RuntimeModelRecommendation {
            transform_actions,
            ranked_models,
            top_k: self.top_k,
            block_size: self.block_size,
            objective: self.objective.clone(),
            transform_mode: self.transform_mode,
        })
    }
}

fn candidate_name_to_model_kind(name: &str) -> Option<ModelKind> {
    match name {
        "order0" => Some(ModelKind::Order0),
        "order0_adaptive" => Some(ModelKind::Order0Adaptive),
        "order1" => Some(ModelKind::Order1),
        "order2" => Some(ModelKind::Order2),
        "order3" => Some(ModelKind::Order3),
        "ppm_lite" => Some(ModelKind::PpmLite),
        "ppm_z" => Some(ModelKind::PpmZ),
        "fenwick_order0" => Some(ModelKind::FenwickOrder0),
        "fenwick_order1" => Some(ModelKind::FenwickOrder1),
        "fenwick_order2" => Some(ModelKind::FenwickOrder2),
        "ppm_d" => Some(ModelKind::PpmD),
        "ppm_star" => Some(ModelKind::PpmStar),
        "lz77" => Some(ModelKind::Lz77),
        "lz78" => Some(ModelKind::Lz78),
        "cmix" => Some(ModelKind::CMix),
        "fxcmix" => Some(ModelKind::FxCmix),
        "glibc_rand_byte" => Some(ModelKind::GlibcRandByte),
        _ => None,
    }
}

fn transform_sample<'a>(data: &'a [u8], actions: &[TransformAction]) -> Cow<'a, [u8]> {
    if actions.is_empty() {
        return Cow::Borrowed(data);
    }

    let chain = TransformPolicy::new(actions.to_vec()).to_transformations();
    let transform_refs: Vec<&dyn Transformation> = chain.iter().map(|item| item.as_ref()).collect();
    let (transformed, _) = apply_forward_chain(data, &transform_refs);
    Cow::Owned(transformed.into_owned())
}

fn load_latest_empirical_metadata(dir: &Path) -> io::Result<(PathBuf, EmpiricalSelectorMetadata)> {
    let mut best: Option<(SystemTime, PathBuf, EmpiricalSelectorMetadata)> = None;

    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        if !file_name.ends_with("_metadata.json") {
            continue;
        }

        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(metadata) = serde_json::from_str::<EmpiricalSelectorMetadata>(&content) else {
            continue;
        };
        if metadata.mode.as_deref() != Some("empirical-models")
            || metadata.candidate_names.is_empty()
        {
            continue;
        }

        let modified = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        match &best {
            Some((best_time, _, _)) if modified <= *best_time => {}
            _ => best = Some((modified, path.clone(), metadata)),
        }
    }

    let Some((_, path, metadata)) = best else {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "no empirical XGBoost selector metadata found in {}",
                dir.display()
            ),
        ));
    };

    Ok((path, metadata))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_empirical_candidate_names() {
        assert_eq!(
            candidate_name_to_model_kind("order0"),
            Some(ModelKind::Order0)
        );
        assert_eq!(
            candidate_name_to_model_kind("order0_adaptive"),
            Some(ModelKind::Order0Adaptive)
        );
        assert_eq!(candidate_name_to_model_kind("ppm_z"), Some(ModelKind::PpmZ));
        assert_eq!(candidate_name_to_model_kind("unknown"), None);
    }

    #[test]
    fn parses_transform_mode() {
        assert_eq!(
            SelectorTransformMode::from_metadata(Some("raw")),
            SelectorTransformMode::Raw
        );
        assert_eq!(
            SelectorTransformMode::from_metadata(Some("learned-reorder")),
            SelectorTransformMode::LearnedReorder
        );
        assert_eq!(
            SelectorTransformMode::from_metadata(None),
            SelectorTransformMode::LearnedReorder
        );
    }

    #[test]
    fn default_xgb_weights_dir_points_to_repo_weights() {
        let dir = xgb_weights_dir();
        assert!(dir.to_str().unwrap().ends_with("weights/xgb"));
    }

    /// Integration test: load the trained selector and get top-K recommendations for a real file.
    /// Run with: cargo test empirical_selector_topk -- --nocapture --ignored
    #[test]
    #[ignore]
    fn empirical_selector_topk_real_file() {
        let selector = EmpiricalXgbSelector::load()
            .expect("failed to load empirical XGBoost selector from weights/xgb/");

        println!(
            "Loaded selector: {} candidates, top_k={}, feature_dim={}, block_size={}",
            selector.candidate_count(),
            selector.top_k(),
            selector.feature_dim,
            selector.block_size(),
        );

        let test_files = ["train-data/dickens", "train-data/mr", "train-data/webster"];

        for path in &test_files {
            let Ok(data) = std::fs::read(path) else {
                println!("  skipping {path} (not found)");
                continue;
            };
            let sample = &data[..data.len().min(selector.block_size())];
            let rec = selector
                .recommend_for_data(sample)
                .expect("recommend failed");

            println!("\n{path} ({} bytes sampled):", sample.len());
            println!("  transform: {:?}", rec.transform_actions);
            println!("  top-{} shortlist:", rec.top_k);
            for (rank, candidate) in rec.ranked_models.iter().take(rec.top_k).enumerate() {
                println!(
                    "    #{}: {:?} (predicted cost {:.4})",
                    rank + 1,
                    candidate.model_kind,
                    candidate.predicted_cost
                );
            }
        }
    }
}

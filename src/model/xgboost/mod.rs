//! Empirical XGBoost runtime selector for chunk-level model selection.
//!
//! The offline training pipeline can emit either legacy per-candidate regressors
//! or the newer single ranker artifact. This module loads either format and
//! reproduces the same runtime feature construction used during training.

mod types;

pub use types::{
    RankedModelCandidate, RuntimeModelRecommendation, SelectorTransformMode, xgb_weights_dir,
};

use std::{
    borrow::Cow,
    fs, io,
    path::{Path, PathBuf},
    time::SystemTime,
};

use crate::{
    embedded_weights::{XgbWeightAssets, list_embedded_paths, read_embedded_string},
    model::ModelKind,
    transformation::{
        Transformation, apply_forward_chain,
        learned_reorder::{
            REORDER_INPUT_DIM, TransformAction, TransformPolicy, extract_mlp_features,
            select_transformations,
        },
    },
};

use types::{EmpiricalSelectorMetadata, SelectorType, XgbRegressorModel};

#[derive(Debug, Clone)]
struct CandidateSpec {
    name: String,
    model_kind: ModelKind,
    descriptor: Vec<f32>,
}

#[derive(Debug, Clone)]
enum LoadedSelectorModel {
    Regressors(Vec<XgbRegressorModel>),
    Ranker(XgbRegressorModel),
}

#[derive(Debug, Clone)]
pub struct EmpiricalXgbSelector {
    feature_dim: usize,
    context_feature_dim: usize,
    candidate_feature_dim: usize,
    top_k: usize,
    block_size: usize,
    objective: Option<String>,
    transform_mode: SelectorTransformMode,
    selector_type: SelectorType,
    feature_mode: String,
    candidates: Vec<CandidateSpec>,
    model: LoadedSelectorModel,
}

impl EmpiricalXgbSelector {
    pub fn maybe_load() -> Option<Self> {
        match Self::load() {
            Ok(selector) => {
                eprintln!(
                    "[xgb] loaded empirical selector: type={:?}, {} candidates, top_k={}, block_size={}, feature_dim={} (context={} + candidate={}), transform_mode={:?}, feature_mode={}",
                    selector.selector_type,
                    selector.candidates.len(),
                    selector.top_k,
                    selector.block_size,
                    selector.feature_dim,
                    selector.context_feature_dim,
                    selector.candidate_feature_dim,
                    selector.transform_mode,
                    selector.feature_mode,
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
        let maybe_dir = std::env::var("XGB_WEIGHTS_DIR").ok().map(PathBuf::from);
        if let Some(dir) = maybe_dir {
            return Self::load_from_dir(&dir);
        }
        Self::load_from_embedded()
    }

    fn load_from_dir(dir: &Path) -> io::Result<Self> {
        eprintln!("[xgb] loading empirical selector from {}", dir.display());
        let (metadata_path, metadata) = load_latest_empirical_metadata_from_dir(dir)?;
        let selector_type = SelectorType::from_metadata(metadata.selector_type.as_deref());
        let transform_mode =
            SelectorTransformMode::from_metadata(metadata.transform_mode.as_deref());
        let feature_mode = resolve_runtime_feature_mode(&metadata, transform_mode)?;
        let context_feature_dim = metadata.context_feature_dim.unwrap_or(metadata.feature_dim);
        let candidate_feature_dim = metadata.candidate_feature_dim.unwrap_or(0);
        if selector_type == SelectorType::Ranker
            && (candidate_feature_dim == 0 || metadata.feature_dim < context_feature_dim)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid ranker metadata: feature_dim={}, context_feature_dim={}, candidate_feature_dim={}",
                    metadata.feature_dim, context_feature_dim, candidate_feature_dim
                ),
            ));
        }
        let candidates = build_candidate_specs(&metadata.candidate_names, candidate_feature_dim)?;
        eprintln!(
            "[xgb] metadata: {} (type={:?}, feature_dim={}, context_feature_dim={}, candidate_feature_dim={}, {} candidates)",
            metadata_path.display(),
            selector_type,
            metadata.feature_dim,
            context_feature_dim,
            candidate_feature_dim,
            metadata.candidate_names.len()
        );
        if context_feature_dim != REORDER_INPUT_DIM {
            eprintln!(
                "[xgb] WARNING: metadata context_feature_dim={} but runtime produces REORDER_INPUT_DIM={}; \
                 will pad or truncate context features to match trained selector",
                context_feature_dim, REORDER_INPUT_DIM
            );
        }

        let model = match selector_type {
            SelectorType::Regressors => {
                let mut regressors = Vec::with_capacity(metadata.candidate_names.len());
                for name in &metadata.candidate_names {
                    let regressor_path = dir.join(format!("xgb_{name}.json"));
                    regressors.push(XgbRegressorModel::load(&regressor_path)?);
                }
                LoadedSelectorModel::Regressors(regressors)
            }
            SelectorType::Ranker => {
                let model_filename = metadata
                    .model_filename
                    .clone()
                    .unwrap_or_else(|| "xgb_ranker.json".to_string());
                let model_path = dir.join(model_filename);
                LoadedSelectorModel::Ranker(XgbRegressorModel::load(&model_path)?)
            }
        };

        Ok(Self {
            feature_dim: metadata.feature_dim,
            context_feature_dim,
            candidate_feature_dim,
            top_k: metadata.top_k.unwrap_or(3).max(1),
            block_size: metadata.block_size.unwrap_or(65_536).max(1),
            objective: metadata.objective,
            transform_mode,
            selector_type,
            feature_mode,
            candidates,
            model,
        })
    }

    fn load_from_embedded() -> io::Result<Self> {
        eprintln!("[xgb] loading empirical selector from embedded ml/weights/xgb");
        let (metadata_name, metadata) = load_latest_empirical_metadata_from_embedded()?;
        let selector_type = SelectorType::from_metadata(metadata.selector_type.as_deref());
        let transform_mode =
            SelectorTransformMode::from_metadata(metadata.transform_mode.as_deref());
        let feature_mode = resolve_runtime_feature_mode(&metadata, transform_mode)?;
        let context_feature_dim = metadata.context_feature_dim.unwrap_or(metadata.feature_dim);
        let candidate_feature_dim = metadata.candidate_feature_dim.unwrap_or(0);
        if selector_type == SelectorType::Ranker
            && (candidate_feature_dim == 0 || metadata.feature_dim < context_feature_dim)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "invalid ranker metadata: feature_dim={}, context_feature_dim={}, candidate_feature_dim={}",
                    metadata.feature_dim, context_feature_dim, candidate_feature_dim
                ),
            ));
        }
        let candidates = build_candidate_specs(&metadata.candidate_names, candidate_feature_dim)?;
        eprintln!(
            "[xgb] metadata: {} (type={:?}, feature_dim={}, context_feature_dim={}, candidate_feature_dim={}, {} candidates)",
            metadata_name,
            selector_type,
            metadata.feature_dim,
            context_feature_dim,
            candidate_feature_dim,
            metadata.candidate_names.len()
        );
        if context_feature_dim != REORDER_INPUT_DIM {
            eprintln!(
                "[xgb] WARNING: metadata context_feature_dim={} but runtime produces REORDER_INPUT_DIM={}; \
                 will pad or truncate context features to match trained selector",
                context_feature_dim, REORDER_INPUT_DIM
            );
        }

        let model = match selector_type {
            SelectorType::Regressors => {
                let mut regressors = Vec::with_capacity(metadata.candidate_names.len());
                for name in &metadata.candidate_names {
                    let asset_name = format!("xgb_{name}.json");
                    let content = read_embedded_string::<XgbWeightAssets>(&asset_name)?;
                    regressors.push(XgbRegressorModel::load_from_json(&asset_name, &content)?);
                }
                LoadedSelectorModel::Regressors(regressors)
            }
            SelectorType::Ranker => {
                let model_filename = metadata
                    .model_filename
                    .clone()
                    .unwrap_or_else(|| "xgb_ranker.json".to_string());
                let content = read_embedded_string::<XgbWeightAssets>(&model_filename)?;
                LoadedSelectorModel::Ranker(XgbRegressorModel::load_from_json(
                    &model_filename,
                    &content,
                )?)
            }
        };

        Ok(Self {
            feature_dim: metadata.feature_dim,
            context_feature_dim,
            candidate_feature_dim,
            top_k: metadata.top_k.unwrap_or(3).max(1),
            block_size: metadata.block_size.unwrap_or(65_536).max(1),
            objective: metadata.objective,
            transform_mode,
            selector_type,
            feature_mode,
            candidates,
            model,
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

        let raw_features = extract_mlp_features(data).to_vec();
        let transformed = if self.feature_mode == "raw" {
            None
        } else {
            Some(transform_sample(data, &transform_actions))
        };
        let transformed_features = transformed
            .as_ref()
            .map(|bytes| extract_mlp_features(bytes.as_ref()).to_vec());
        let context_features = build_context_features(
            &raw_features,
            transformed_features.as_deref(),
            &self.feature_mode,
            self.context_feature_dim,
        )?;

        let mut ranked_models: Vec<RankedModelCandidate> = match &self.model {
            LoadedSelectorModel::Regressors(regressors) => self
                .candidates
                .iter()
                .zip(regressors.iter())
                .map(|(candidate, regressor)| RankedModelCandidate {
                    name: candidate.name.clone(),
                    model_kind: candidate.model_kind,
                    predicted_cost: regressor.predict(&context_features),
                })
                .collect(),
            LoadedSelectorModel::Ranker(ranker) => self
                .candidates
                .iter()
                .map(|candidate| {
                    let mut row = Vec::with_capacity(self.feature_dim.max(context_features.len()));
                    row.extend_from_slice(&context_features);
                    row.extend_from_slice(&candidate.descriptor);
                    let row = align_feature_len(row, self.feature_dim);
                    let rank_score = ranker.predict(&row);
                    RankedModelCandidate {
                        name: candidate.name.clone(),
                        model_kind: candidate.model_kind,
                        predicted_cost: -rank_score,
                    }
                })
                .collect(),
        };
        ranked_models.sort_by(|left, right| left.predicted_cost.total_cmp(&right.predicted_cost));

        eprintln!(
            "[xgb] all ranked models ({} candidates):",
            ranked_models.len()
        );
        for (i, candidate) in ranked_models.iter().enumerate() {
            eprintln!(
                "  #{} {} — {}={:.4}",
                i + 1,
                candidate.name,
                if self.selector_type == SelectorType::Ranker {
                    "predicted_rank_score"
                } else {
                    "predicted_cost"
                },
                if self.selector_type == SelectorType::Ranker {
                    -candidate.predicted_cost
                } else {
                    candidate.predicted_cost
                }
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

fn resolve_runtime_feature_mode(
    metadata: &EmpiricalSelectorMetadata,
    transform_mode: SelectorTransformMode,
) -> io::Result<String> {
    let feature_mode = metadata
        .feature_mode
        .clone()
        .unwrap_or_else(|| match transform_mode {
            SelectorTransformMode::Raw => "raw".to_string(),
            SelectorTransformMode::LearnedReorder => "selector-transformed".to_string(),
        });

    if feature_mode.contains("oracle") || metadata.chain_source.as_deref() == Some("oracle") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "selector metadata uses oracle-only feature mode '{feature_mode}', which cannot be reproduced at runtime"
            ),
        ));
    }

    match feature_mode.as_str() {
        "raw"
        | "selector-transformed"
        | "raw+selector-transformed"
        | "raw+selector-transformed+delta" => Ok(feature_mode),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported selector feature mode '{feature_mode}'"),
        )),
    }
}

fn build_candidate_specs(
    candidate_names: &[String],
    candidate_feature_dim: usize,
) -> io::Result<Vec<CandidateSpec>> {
    let num_candidates = candidate_names.len();
    candidate_names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let model_kind = candidate_name_to_model_kind(name).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown empirical selector candidate '{name}'"),
                )
            })?;
            Ok(CandidateSpec {
                name: name.clone(),
                model_kind,
                descriptor: align_feature_len(
                    candidate_descriptor(name, index, num_candidates),
                    candidate_feature_dim,
                ),
            })
        })
        .collect()
}

fn build_context_features(
    raw_features: &[f32],
    transformed_features: Option<&[f32]>,
    feature_mode: &str,
    target_dim: usize,
) -> io::Result<Vec<f32>> {
    let features = match feature_mode {
        "raw" => raw_features.to_vec(),
        "selector-transformed" => transformed_features
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "selector-transformed features requested without transformed bytes",
                )
            })?
            .to_vec(),
        "raw+selector-transformed" => {
            let transformed = transformed_features.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "raw+selector-transformed features requested without transformed bytes",
                )
            })?;
            let mut combined = Vec::with_capacity(raw_features.len() + transformed.len());
            combined.extend_from_slice(raw_features);
            combined.extend_from_slice(transformed);
            combined
        }
        "raw+selector-transformed+delta" => {
            let transformed = transformed_features.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "raw+selector-transformed+delta features requested without transformed bytes",
                )
            })?;
            let delta = raw_features
                .iter()
                .zip(transformed.iter())
                .map(|(raw, transformed)| transformed - raw)
                .collect::<Vec<_>>();
            let mut combined =
                Vec::with_capacity(raw_features.len() + transformed.len() + delta.len());
            combined.extend_from_slice(raw_features);
            combined.extend_from_slice(transformed);
            combined.extend_from_slice(&delta);
            combined
        }
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported selector feature mode '{other}'"),
            ));
        }
    };

    Ok(align_feature_len(features, target_dim))
}

fn align_feature_len(mut features: Vec<f32>, target_dim: usize) -> Vec<f32> {
    if features.len() > target_dim {
        features.truncate(target_dim);
    } else if features.len() < target_dim {
        features.resize(target_dim, 0.0);
    }
    features
}

fn candidate_descriptor(model_name: &str, index: usize, num_candidates: usize) -> Vec<f32> {
    let families = ["order", "fenwick", "ppm", "lz", "cmix", "random", "other"];
    let family = model_family_name(model_name);
    let mut one_hot = vec![0.0; num_candidates];
    if index < one_hot.len() {
        one_hot[index] = 1.0;
    }

    let mut family_one_hot = vec![0.0; families.len()];
    if let Some(family_index) = families.iter().position(|value| *value == family) {
        family_one_hot[family_index] = 1.0;
    }

    let (ratio_prior, speed_prior) = candidate_priors(model_name);
    let mut descriptor = Vec::with_capacity(num_candidates + families.len() + 5);
    descriptor.extend(one_hot);
    descriptor.extend(family_one_hot);
    descriptor.extend([
        index as f32 / (num_candidates.saturating_sub(1).max(1) as f32),
        model_order_value(model_name) / 8.0,
        if model_name.contains("adaptive") {
            1.0
        } else {
            0.0
        },
        ratio_prior,
        speed_prior,
    ]);
    descriptor
}

fn model_family_name(model_name: &str) -> &'static str {
    if model_name.starts_with("order") {
        "order"
    } else if model_name.starts_with("fenwick") {
        "fenwick"
    } else if model_name.starts_with("ppm") {
        "ppm"
    } else if model_name.starts_with("lz") {
        "lz"
    } else if model_name == "cmix" || model_name == "fxcmix" {
        "cmix"
    } else if model_name == "glibc_rand_byte" {
        "random"
    } else {
        "other"
    }
}

fn model_order_value(model_name: &str) -> f32 {
    if let Some(tail) = model_name.strip_prefix("order") {
        return tail.replace("_adaptive", "").parse::<f32>().unwrap_or(0.0);
    }
    if let Some(tail) = model_name.strip_prefix("fenwick_order") {
        return tail.parse::<f32>().unwrap_or(0.0);
    }
    0.0
}

fn candidate_priors(model_name: &str) -> (f32, f32) {
    match model_name {
        "order0" => (0.10, 0.95),
        "order0_adaptive" => (0.22, 0.92),
        "order1" => (0.30, 0.84),
        "order2" => (0.36, 0.76),
        "order3" => (0.41, 0.68),
        "ppm_lite" => (0.63, 0.46),
        "ppm_z" => (0.72, 0.32),
        "fenwick_order0" => (0.28, 0.90),
        "fenwick_order1" => (0.40, 0.78),
        "fenwick_order2" => (0.46, 0.66),
        "ppm_d" => (0.68, 0.28),
        "ppm_star" => (0.75, 0.18),
        "lz77" => (0.44, 0.56),
        "lz78" => (0.38, 0.52),
        "cmix" => (0.82, 0.10),
        "fxcmix" => (0.86, 0.08),
        "glibc_rand_byte" => (0.02, 0.99),
        _ => (0.0, 0.0),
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

fn load_latest_empirical_metadata_from_dir(
    dir: &Path,
) -> io::Result<(PathBuf, EmpiricalSelectorMetadata)> {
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
        let Ok(metadata) = parse_empirical_metadata(&path.display().to_string(), &content) else {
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

fn load_latest_empirical_metadata_from_embedded() -> io::Result<(String, EmpiricalSelectorMetadata)>
{
    let mut best: Option<(Option<u64>, String, EmpiricalSelectorMetadata)> = None;

    for path in list_embedded_paths::<XgbWeightAssets>() {
        if !path.ends_with("_metadata.json") {
            continue;
        }

        let Ok(content) = read_embedded_string::<XgbWeightAssets>(&path) else {
            continue;
        };
        let Ok(metadata) = parse_empirical_metadata(&path, &content) else {
            continue;
        };
        if metadata.mode.as_deref() != Some("empirical-models")
            || metadata.candidate_names.is_empty()
        {
            continue;
        }

        let modified = XgbWeightAssets::get(&path).and_then(|file| file.metadata.last_modified());
        match &best {
            Some((best_modified, best_path, _))
                if embedded_candidate_precedes((modified, &path), (*best_modified, best_path)) => {}
            _ => best = Some((modified, path.clone(), metadata)),
        }
    }

    let Some((_, path, metadata)) = best else {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no empirical XGBoost selector metadata found in embedded ml/weights/xgb",
        ));
    };

    Ok((path, metadata))
}

fn parse_empirical_metadata(source: &str, content: &str) -> io::Result<EmpiricalSelectorMetadata> {
    serde_json::from_str::<EmpiricalSelectorMetadata>(content).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to parse selector metadata at {source}: {err}"),
        )
    })
}

fn embedded_candidate_precedes(current: (Option<u64>, &str), best: (Option<u64>, &str)) -> bool {
    match (current.0, best.0) {
        (Some(current_ts), Some(best_ts)) => current_ts < best_ts,
        (Some(_), None) => false,
        (None, Some(_)) => true,
        (None, None) => current.1 <= best.1,
    }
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

use crate::{
    compress::compress_silent,
    model::{ModelKind, xgboost::EmpiricalXgbSelector},
    transformation::{
        Transformation,
        learned_reorder::{TransformAction, TransformPolicy},
    },
};
use rayon::prelude::*;
use std::fs::File;
use std::io::Read;

const FAST_PARALLEL_BLOCK_SIZE: usize = 40_960;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeuristicMode {
    Fast,
    NormalFast,
    NormalAccurate,
    Accurate,
}

impl HeuristicMode {
    pub fn from_str(s: &str) -> HeuristicMode {
        match s {
            "heuristic-fast" | "fast" => HeuristicMode::Fast,
            "heuristic-normal-fast" | "normal-fast" => HeuristicMode::NormalFast,
            "heuristic-normal-accurate" | "normal-accurate" => HeuristicMode::NormalAccurate,
            "heuristic-accurate" | "accurate" => HeuristicMode::Accurate,
            _ => HeuristicMode::NormalFast,
        }
    }

    pub fn parallel_block_size(self) -> Option<usize> {
        match self {
            HeuristicMode::Fast => Some(FAST_PARALLEL_BLOCK_SIZE),
            HeuristicMode::NormalFast | HeuristicMode::NormalAccurate | HeuristicMode::Accurate => {
                None
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferredCompressionPlan {
    pub model: ModelKind,
    pub transform_actions: Option<Vec<TransformAction>>,
    pub shortlist: Vec<ModelKind>,
    pub used_empirical_selector: bool,
    pub parallel_block_size: Option<usize>,
}

pub fn infer_compression_plan(path: &str, mode: HeuristicMode) -> InferredCompressionPlan {
    eprintln!(
        "[heuristic] planning compression for '{}' (mode={:?})",
        path, mode
    );
    if let Some(plan) = infer_with_empirical_selector(path, mode) {
        eprintln!(
            "[heuristic] empirical XGBoost selected model='{}', transform_actions={:?}",
            plan.model.label(),
            plan.transform_actions.as_deref().unwrap_or(&[])
        );
        return plan;
    }

    eprintln!("[heuristic] XGBoost selector unavailable — using default model");
    fallback_plan_for_mode(mode)
}

pub fn infer_model_by_file(path: &str, mode: HeuristicMode) -> ModelKind {
    infer_compression_plan(path, mode).model
}

fn infer_with_empirical_selector(
    path: &str,
    mode: HeuristicMode,
) -> Option<InferredCompressionPlan> {
    let selector = EmpiricalXgbSelector::maybe_load()?;
    let sample_budget = sample_budget_for_mode(&selector, mode);
    eprintln!("[xgb] sampling {} bytes from '{}'", sample_budget, path);
    let sample = read_file_prefix(path, sample_budget).ok()?;
    if sample.is_empty() {
        eprintln!("[xgb] sample is empty — skipping empirical selector");
        return None;
    }
    eprintln!("[xgb] running recommend_for_data on {} bytes", sample.len());

    let recommendation = selector
        .recommend_for_data_with_transform_limit(&sample, transform_candidate_limit_for_mode(mode))
        .ok()?;
    let shortlist_len = shortlist_len_for_mode(&selector, mode);
    let shortlist = recommendation
        .ranked_models
        .iter()
        .take(shortlist_len)
        .map(|candidate| candidate.model_kind)
        .collect::<Vec<_>>();

    eprintln!(
        "[heuristic] shortlist ({} models for mode={:?}): {}",
        shortlist_len,
        mode,
        shortlist
            .iter()
            .map(|m| m.label())
            .collect::<Vec<_>>()
            .join(" | ")
    );

    let ranked_candidates = recommendation
        .ranked_models
        .iter()
        .take(shortlist_len)
        .map(|candidate| (candidate.model_kind, candidate.predicted_cost))
        .collect::<Vec<_>>();

    let (transform_actions, model) = match mode {
        HeuristicMode::Fast | HeuristicMode::NormalFast => (
            recommendation.transform_actions.clone(),
            shortlist.first().copied()?,
        ),
        HeuristicMode::NormalAccurate | HeuristicMode::Accurate => evaluate_shortlist(
            &sample,
            &recommendation.transform_candidates,
            &ranked_candidates_with_overrides(&shortlist, &ranked_candidates),
        )
        .unwrap_or_else(|| {
            (
                recommendation.transform_actions.clone(),
                shortlist.first().copied().unwrap(),
            )
        }),
    };

    Some(InferredCompressionPlan {
        model,
        transform_actions: Some(transform_actions),
        shortlist,
        used_empirical_selector: true,
        parallel_block_size: mode.parallel_block_size(),
    })
}

fn transform_candidate_limit_for_mode(mode: HeuristicMode) -> Option<usize> {
    match mode {
        HeuristicMode::Accurate => Some(3),
        _ => None,
    }
}

fn sample_budget_for_mode(selector: &EmpiricalXgbSelector, mode: HeuristicMode) -> usize {
    sample_budget_from_base(selector.block_size().max(4096), mode)
}

fn sample_budget_from_base(base: usize, mode: HeuristicMode) -> usize {
    match mode {
        HeuristicMode::Fast | HeuristicMode::NormalFast => (base / 4).clamp(4096, 16 * 1024),
        HeuristicMode::NormalAccurate => base.saturating_mul(2).max(64 * 1024),
        HeuristicMode::Accurate => base.saturating_mul(4).max(128 * 1024),
    }
}

fn shortlist_len_for_mode(selector: &EmpiricalXgbSelector, mode: HeuristicMode) -> usize {
    shortlist_len_from_counts(selector.top_k(), selector.candidate_count(), mode)
}

fn shortlist_len_from_counts(top_k: usize, candidate_count: usize, mode: HeuristicMode) -> usize {
    match mode {
        HeuristicMode::Fast | HeuristicMode::NormalFast => 1,
        HeuristicMode::NormalAccurate => top_k.max(3).min(candidate_count),
        HeuristicMode::Accurate => top_k.max(5).min(candidate_count),
    }
}

fn fallback_plan_for_mode(mode: HeuristicMode) -> InferredCompressionPlan {
    let shortlist = fallback_shortlist_for_mode(mode);
    InferredCompressionPlan {
        model: shortlist[0],
        transform_actions: None,
        shortlist,
        used_empirical_selector: false,
        parallel_block_size: mode.parallel_block_size(),
    }
}

fn fallback_shortlist_for_mode(mode: HeuristicMode) -> Vec<ModelKind> {
    match mode {
        HeuristicMode::Fast | HeuristicMode::NormalFast => vec![ModelKind::FenwickOrder1],
        HeuristicMode::NormalAccurate => vec![
            ModelKind::FxCmix,
            ModelKind::PpmZ,
            ModelKind::PpmStar,
            ModelKind::FenwickOrder2,
        ],
        HeuristicMode::Accurate => vec![
            ModelKind::FxCmix,
            ModelKind::PpmZ,
            ModelKind::PpmStar,
            ModelKind::PpmD,
        ],
    }
}

fn ranked_candidates_with_overrides(
    shortlist: &[ModelKind],
    ranked_candidates: &[(ModelKind, f32)],
) -> Vec<(ModelKind, f32)> {
    shortlist
        .iter()
        .map(|model_kind| {
            let predicted_cost = ranked_candidates
                .iter()
                .find_map(|(candidate, predicted_cost)| {
                    (*candidate == *model_kind).then_some(*predicted_cost)
                })
                .unwrap_or(f32::INFINITY);
            (*model_kind, predicted_cost)
        })
        .collect()
}

fn read_file_prefix(path: &str, max_bytes: usize) -> std::io::Result<Vec<u8>> {
    let mut f = File::open(path)?;
    let mut sample = Vec::with_capacity(max_bytes.min(64 * 1024));
    f.by_ref().take(max_bytes as u64).read_to_end(&mut sample)?;
    Ok(sample)
}

fn evaluate_shortlist(
    sample: &[u8],
    transform_candidates: &[Vec<TransformAction>],
    ranked_candidates: &[(ModelKind, f32)],
) -> Option<(Vec<TransformAction>, ModelKind)> {
    let transform_candidates = if transform_candidates.is_empty() {
        vec![Vec::new()]
    } else {
        transform_candidates.to_vec()
    };
    let trials = transform_candidates
        .iter()
        .flat_map(|transform_actions| {
            ranked_candidates
                .iter()
                .map(move |&(model_kind, predicted_cost)| {
                    (transform_actions.clone(), model_kind, predicted_cost)
                })
        })
        .enumerate()
        .collect::<Vec<_>>();

    trials
        .par_iter()
        .filter_map(
            |(trial_index, (transform_actions, model_kind, predicted_cost))| {
                let chain = TransformPolicy::new(transform_actions.clone()).to_transformations();
                let transform_refs: Vec<&dyn Transformation> =
                chain.iter().map(|item| item.as_ref()).collect();
                let compressed = compress_silent(sample, *model_kind, &transform_refs).ok()?;
                println!("[pixa] trial {}: evaluating model='{:?}' \t transform_actions={:?}\t(compress={:.4})",
                    trial_index,
                    model_kind,
                    transform_actions,
                    sample.len() as f32 / compressed.len() as f32
                );
                Some((
                    transform_actions.clone(),
                    *model_kind,
                    compressed.len(),
                    *predicted_cost,
                    *trial_index,
                ))
            },
        )
        .min_by(|left, right| {
            left.2
                .cmp(&right.2)
                .then_with(|| left.3.total_cmp(&right.3))
                .then_with(|| left.4.cmp(&right.4))
        })
        .map(|(transform_actions, model_kind, _, _, _)| (transform_actions, model_kind))
}

#[cfg(test)]
mod tests {
    use super::{
        FAST_PARALLEL_BLOCK_SIZE, HeuristicMode, fallback_shortlist_for_mode,
        sample_budget_from_base, shortlist_len_from_counts,
    };
    use crate::model::ModelKind;

    #[test]
    fn normal_fast_matches_fast_fallbacks() {
        assert_eq!(
            fallback_shortlist_for_mode(HeuristicMode::Fast),
            vec![ModelKind::FenwickOrder1]
        );
        assert_eq!(
            fallback_shortlist_for_mode(HeuristicMode::NormalFast),
            fallback_shortlist_for_mode(HeuristicMode::Fast)
        );
    }

    #[test]
    fn normal_fast_matches_fast_selector_budgets() {
        assert_eq!(
            sample_budget_from_base(65_536, HeuristicMode::NormalFast),
            sample_budget_from_base(65_536, HeuristicMode::Fast)
        );
        assert_eq!(
            shortlist_len_from_counts(4, 8, HeuristicMode::NormalFast),
            shortlist_len_from_counts(4, 8, HeuristicMode::Fast)
        );
    }

    #[test]
    fn only_fast_enables_parallel_blocks() {
        assert_eq!(
            HeuristicMode::Fast.parallel_block_size(),
            Some(FAST_PARALLEL_BLOCK_SIZE)
        );
        assert_eq!(HeuristicMode::NormalFast.parallel_block_size(), None);
        assert_eq!(HeuristicMode::NormalAccurate.parallel_block_size(), None);
        assert_eq!(HeuristicMode::Accurate.parallel_block_size(), None);
    }
}

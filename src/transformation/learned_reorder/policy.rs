//! Transform selection policy combining MLP inference and heuristics.

use std::collections::HashSet;

use crate::transformation::{
    Transformation, apply_forward_chain, bcj::BcjX86Transformation, bwt::BwtM03Transformation,
    byte_plane::BytePlaneTransform, color::ColorTransform, delta::DeltaTransformation,
    mtf::MtfTransformation, predictor::RowPredictorTransformation, repair::RepairTransformation,
    rle::RleTransformation, stereo::StereoMidSideTransform, wavelet::Wavelet53Transformation,
    wfc::WfcTransformation,
};
use crate::{compress::compress_silent, model::ModelKind};

use super::chains::{
    TransformAction, media_chain_recipes, reorder_chain_recipes, text_chain_recipes,
};
use super::compute::{compute_mlp_features, compute_xgb_reorder_features};
use super::detectors::{
    detect_reorder_domain, is_likely_random_or_encrypted, looks_like_precompressed_media_container,
};
use super::features::{BlockFeatures, BlockType};
use super::inference::{select_actions_from_mlp, select_actions_from_xgb};
use super::weights::{
    ReorderDomain, get_media_mlp, get_reorder_mlp, get_text_bin_mlp, get_text_xgb_reorder,
};

const TRANSFORM_REFINE_SAMPLE_BYTES: usize = 65_536;
const TRANSFORM_REFINE_MARGIN: f64 = 0.995;

#[derive(Debug, Clone)]
pub struct TransformPolicy {
    pub actions: Vec<TransformAction>,
}

impl TransformPolicy {
    pub fn new(actions: Vec<TransformAction>) -> Self {
        Self { actions }
    }

    /// Select transforms using the trained MLP if weights are available,
    /// falling back to the heuristic policy otherwise.
    pub fn select(features: &BlockFeatures) -> Self {
        Self::select_heuristic(features)
    }

    pub fn select_candidates_from_data(
        data: &[u8],
        features: &BlockFeatures,
        num_top: Option<usize>,
    ) -> Vec<Self> {
        if looks_like_precompressed_media_container(data) {
            eprintln!("[reorder] precompressed media container detected — using Identity");
            return vec![Self {
                actions: Vec::new(),
            }];
        }

        if is_likely_random_or_encrypted(data) {
            eprintln!(
                "[reorder] near-random / encrypted data detected (entropy>{:.2}) — using Identity",
                features.entropy
            );
            return vec![Self {
                actions: Vec::new(),
            }];
        }

        let mlp_feats = compute_mlp_features(data);
        let domain = detect_reorder_domain(data);
        eprintln!(
            "[reorder] domain={:?}, block_type={:?}, entropy={:.3}, text_ratio={:.3}",
            domain, features.block_type, features.entropy, features.text_ratio
        );

        let domain_actions = match domain {
            ReorderDomain::Media => {
                if let Some(mlp) = get_media_mlp() {
                    let actions =
                        select_actions_from_mlp(&mlp_feats, mlp, media_chain_recipes(), num_top);
                    eprintln!("[reorder] media MLP selected: {:?}", actions);
                    Some(actions)
                } else {
                    eprintln!("[reorder] media MLP weights not found — will try fallback");
                    None
                }
            }
            ReorderDomain::TextBinary => {
                if let Some(xgb) = get_text_xgb_reorder() {
                    let xgb_feats = compute_xgb_reorder_features(data);
                    let actions =
                        select_actions_from_xgb(&xgb_feats, xgb, text_chain_recipes(), num_top);
                    eprintln!("[reorder] text/bin XGBoost selected: {:?}", actions);
                    Some(actions)
                } else if let Some(mlp) = get_text_bin_mlp() {
                    let actions =
                        select_actions_from_mlp(&mlp_feats, mlp, text_chain_recipes(), num_top);
                    eprintln!("[reorder] text/bin MLP selected: {:?}", actions);
                    Some(actions)
                } else {
                    eprintln!("[reorder] text/bin weights not found — will try fallback");
                    None
                }
            }
        };

        let action_candidates = if let Some(actions) = domain_actions {
            actions
        } else if let Some(mlp) = get_reorder_mlp() {
            let actions =
                select_actions_from_mlp(&mlp_feats, mlp, reorder_chain_recipes(), num_top);
            eprintln!("[reorder] generic reorder MLP selected: {:?}", actions);
            actions
        } else {
            eprintln!("[reorder] no MLP weights available — using heuristic fallback");
            vec![Self::select_heuristic_from_data(data, features, domain).actions]
        };

        let heuristic_actions = Self::select_heuristic_from_data(data, features, domain).actions;
        Self::dedup_action_candidates(
            action_candidates
                .into_iter()
                .map(|actions| {
                    Self::prefer_better_scored_chain(data, actions, heuristic_actions.clone())
                })
                .map(|actions| Self::refine_selected_actions(data, actions))
                .flatten()
                .collect(),
        )
        .into_iter()
        .map(Self::new)
        .collect()
    }

    fn select_heuristic_from_data(
        data: &[u8],
        features: &BlockFeatures,
        domain: ReorderDomain,
    ) -> Self {
        if matches!(domain, ReorderDomain::TextBinary) {
            return Self::select_heuristic(features);
        }

        let mut actions = Vec::new();

        if ColorTransform::should_apply(data) {
            actions.push(TransformAction::ColorYCoCg);
            if RowPredictorTransformation::should_apply(data) {
                actions.push(TransformAction::RowPredictor);
            }
            if BytePlaneTransform::should_apply(data) {
                actions.push(TransformAction::BytePlane);
            }
            return Self { actions };
        }

        if StereoMidSideTransform::should_apply(data) {
            actions.push(TransformAction::StereoMidSide);
            if DeltaTransformation::should_apply_first_order(data) {
                actions.push(TransformAction::DeltaFirstOrder);
            }
            if Wavelet53Transformation::should_apply(data) {
                actions.push(TransformAction::Wavelet53);
            }
            if BytePlaneTransform::should_apply(data) {
                actions.push(TransformAction::BytePlane);
            }
            return Self { actions };
        }

        if RowPredictorTransformation::should_apply(data) {
            actions.push(TransformAction::RowPredictor);
            if BytePlaneTransform::should_apply(data) {
                actions.push(TransformAction::BytePlane);
            }
            return Self { actions };
        }

        if Wavelet53Transformation::should_apply(data) {
            actions.push(TransformAction::Wavelet53);
            if BytePlaneTransform::should_apply(data) {
                actions.push(TransformAction::BytePlane);
            }
            return Self { actions };
        }

        Self::select_heuristic(features)
    }

    /// Select transforms using the trained MLP from raw block data.
    pub fn select_from_data(data: &[u8], features: &BlockFeatures) -> Self {
        Self::select_candidates_from_data(data, features, None)
            .into_iter()
            .next()
            .unwrap_or_else(|| Self {
                actions: Vec::new(),
            })
    }

    /// Select transforms using heuristic rules (no trained model).
    pub fn select_heuristic(features: &BlockFeatures) -> Self {
        let mut actions = Vec::new();

        match features.block_type {
            BlockType::Text => {
                actions.push(TransformAction::Bwt);
                actions.push(TransformAction::Mtf);
                if features.run_density > 0.3 {
                    actions.push(TransformAction::Rle);
                }
            }
            BlockType::Binary => {
                if features.bwt_benefit_estimate > 0.3 {
                    actions.push(TransformAction::Bwt);
                    actions.push(TransformAction::Mtf);
                    if features.run_density > 0.4 {
                        actions.push(TransformAction::Rle);
                    }
                }
            }
            BlockType::Numerical => {
                if features.run_density > 0.5 && features.zero_density < 0.3 {
                    actions.push(TransformAction::DeltaFirstOrder);
                }
                actions.push(TransformAction::Bwt);
                actions.push(TransformAction::Mtf);
            }
            BlockType::Repetitive => {
                actions.push(TransformAction::Bwt);
                actions.push(TransformAction::Mtf);
                actions.push(TransformAction::Rle);
            }
            BlockType::Mixed => {
                if features.bwt_benefit_estimate > 0.2 {
                    actions.push(TransformAction::Bwt);
                    actions.push(TransformAction::Mtf);
                }
                if features.run_density > 0.4 {
                    actions.push(TransformAction::Rle);
                }
            }
        }

        Self { actions }
    }

    fn refine_selected_actions(
        data: &[u8],
        actions: Vec<TransformAction>,
    ) -> Vec<Vec<TransformAction>> {
        let actions1 = Self::prepend_bcj_if_beneficial(data, actions.clone());
        let actions2 = Self::insert_mtf_after_bwt_if_beneficial(data, actions.clone());
        let actions3 = Self::swap_mtf_for_wfc_if_beneficial(data, actions);

        vec![actions1, actions2, actions3]
            .into_iter()
            .flatten()
            .collect::<HashSet<_>>()
            .into_iter()
            .collect()
    }

    fn prefer_better_scored_chain(
        data: &[u8],
        selected_actions: Vec<TransformAction>,
        heuristic_actions: Vec<TransformAction>,
    ) -> Vec<TransformAction> {
        if selected_actions == heuristic_actions {
            return selected_actions;
        }

        let selected_score = Self::estimate_bits_after_actions(data, &selected_actions);
        let heuristic_score = Self::estimate_bits_after_actions(data, &heuristic_actions);
        if heuristic_score < selected_score * TRANSFORM_REFINE_MARGIN {
            eprintln!(
                "[reorder] overriding learned chain with heuristic chain after sample estimate improved from {:.1} to {:.1} bits",
                selected_score, heuristic_score
            );
            heuristic_actions
        } else {
            selected_actions
        }
    }

    fn prepend_bcj_if_beneficial(
        data: &[u8],
        actions: Vec<TransformAction>,
    ) -> Vec<Vec<TransformAction>> {
        if actions.contains(&TransformAction::BcjX86) || !BcjX86Transformation::should_apply(data) {
            return vec![actions];
        }

        let mut candidate = Vec::with_capacity(actions.len() + 1);
        candidate.push(TransformAction::BcjX86);
        candidate.extend(actions.iter().copied());

        let base_score = Self::estimate_bits_after_actions(data, &actions);
        let candidate_score = Self::estimate_bits_after_actions(data, &candidate);
        if candidate_score < base_score * TRANSFORM_REFINE_MARGIN {
            eprintln!(
                "[reorder] prepending BcjX86 after sample estimate improved from {:.1} to {:.1} bits",
                base_score, candidate_score
            );
            vec![actions, candidate]
        } else {
            vec![actions]
        }
    }

    fn swap_mtf_for_wfc_if_beneficial(
        data: &[u8],
        actions: Vec<TransformAction>,
    ) -> Vec<Vec<TransformAction>> {
        let Some(mtf_index) = actions
            .iter()
            .position(|action| *action == TransformAction::Mtf)
        else {
            return vec![actions];
        };

        if !actions[..mtf_index].contains(&TransformAction::Bwt) {
            return vec![actions];
        }

        let mut candidate = actions.clone();
        candidate[mtf_index] = TransformAction::Wfc;

        let base_score = Self::estimate_bits_after_actions(data, &actions);
        let candidate_score = Self::estimate_bits_after_actions(data, &candidate);
        if candidate_score < base_score * TRANSFORM_REFINE_MARGIN {
            eprintln!(
                "[reorder] swapping Mtf→Wfc after sample estimate improved from {:.1} to {:.1} bits",
                base_score, candidate_score
            );
            vec![actions, candidate]
        } else {
            vec![actions]
        }
    }

    fn insert_mtf_after_bwt_if_beneficial(
        data: &[u8],
        actions: Vec<TransformAction>,
    ) -> Vec<Vec<TransformAction>> {
        if actions.contains(&TransformAction::Mtf) || actions.contains(&TransformAction::Wfc) {
            return vec![actions];
        }

        let Some(bwt_index) = actions
            .iter()
            .rposition(|action| *action == TransformAction::Bwt)
        else {
            return vec![actions];
        };

        let mut candidate = actions.clone();
        candidate.insert(bwt_index + 1, TransformAction::Mtf);

        let base_score = Self::estimate_bits_after_actions(data, &actions);
        let candidate_score = Self::estimate_bits_after_actions(data, &candidate);
        if candidate_score < base_score * TRANSFORM_REFINE_MARGIN {
            eprintln!(
                "[reorder] inserting Mtf after Bwt after sample estimate improved from {:.1} to {:.1} bits",
                base_score, candidate_score
            );
            vec![actions, candidate]
        } else {
            vec![actions]
        }
    }

    fn estimate_bits_after_actions(data: &[u8], actions: &[TransformAction]) -> f64 {
        let sample = &data[..data.len().min(TRANSFORM_REFINE_SAMPLE_BYTES)];
        if sample.is_empty() {
            return 0.0;
        }

        let transforms = Self::new(actions.to_vec()).to_transformations();
        let refs: Vec<&dyn Transformation> = transforms.iter().map(|item| item.as_ref()).collect();
        match compress_silent(sample, ModelKind::Order0Adaptive, &refs) {
            Ok(compressed) => compressed.len() as f64,
            Err(_) => {
                let (transformed, _) = apply_forward_chain(sample, &refs);
                Self::estimate_zero_order_bits(transformed.as_ref())
            }
        }
    }

    fn estimate_zero_order_bits(data: &[u8]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }

        let mut hist = [0usize; 256];
        for &byte in data {
            hist[byte as usize] += 1;
        }

        let len = data.len() as f64;
        let entropy = hist
            .iter()
            .filter(|&&count| count > 0)
            .map(|&count| {
                let p = count as f64 / len;
                -p * p.log2()
            })
            .sum::<f64>();

        entropy * len
    }

    fn dedup_action_candidates(
        action_candidates: Vec<Vec<TransformAction>>,
    ) -> Vec<Vec<TransformAction>> {
        let mut unique = Vec::with_capacity(action_candidates.len());
        for actions in action_candidates {
            if !unique.contains(&actions) {
                unique.push(actions);
            }
        }
        unique
    }

    pub fn to_transformations(&self) -> Vec<Box<dyn Transformation>> {
        self.actions
            .iter()
            .map(|action| match action {
                TransformAction::Bwt => {
                    Box::new(BwtM03Transformation {}) as Box<dyn Transformation>
                }
                TransformAction::Mtf => Box::new(MtfTransformation {}) as Box<dyn Transformation>,
                TransformAction::Wfc => Box::new(WfcTransformation {}) as Box<dyn Transformation>,
                TransformAction::Rle => Box::new(RleTransformation {}) as Box<dyn Transformation>,
                TransformAction::DeltaFirstOrder => {
                    Box::new(DeltaTransformation::first_order()) as Box<dyn Transformation>
                }
                TransformAction::DeltaSecondOrder => {
                    Box::new(DeltaTransformation::second_order()) as Box<dyn Transformation>
                }
                TransformAction::DeltaXor => {
                    Box::new(DeltaTransformation::xor()) as Box<dyn Transformation>
                }
                TransformAction::Repair => {
                    Box::new(RepairTransformation {}) as Box<dyn Transformation>
                }
                TransformAction::BcjX86 => {
                    Box::new(BcjX86Transformation {}) as Box<dyn Transformation>
                }
                TransformAction::ColorYCoCg => {
                    Box::new(ColorTransform {}) as Box<dyn Transformation>
                }
                TransformAction::RowPredictor => {
                    Box::new(RowPredictorTransformation {}) as Box<dyn Transformation>
                }
                TransformAction::BytePlane => {
                    Box::new(BytePlaneTransform {}) as Box<dyn Transformation>
                }
                TransformAction::StereoMidSide => {
                    Box::new(StereoMidSideTransform {}) as Box<dyn Transformation>
                }
                TransformAction::Wavelet53 => {
                    Box::new(Wavelet53Transformation {}) as Box<dyn Transformation>
                }
            })
            .collect()
    }
}

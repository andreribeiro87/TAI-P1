//! Transform selection policy combining MLP inference and heuristics.

use crate::transformation::{
    Transformation, bwt::BwtM03Transformation, byte_plane::BytePlaneTransform,
    color::ColorTransform, delta::DeltaTransformation, mtf::MtfTransformation,
    predictor::RowPredictorTransformation, repair::RepairTransformation, rle::RleTransformation,
    stereo::StereoMidSideTransform, wavelet::Wavelet53Transformation,
};

use super::chains::{
    TransformAction, media_chain_recipes, reorder_chain_recipes, text_chain_recipes,
};
use super::compute::compute_mlp_features;
use super::detectors::{
    detect_reorder_domain, is_likely_random_or_encrypted, looks_like_precompressed_media_container,
};
use super::features::{BlockFeatures, BlockType};
use super::inference::select_actions_from_mlp;
use super::weights::{ReorderDomain, get_media_mlp, get_reorder_mlp, get_text_bin_mlp};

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

    fn select_heuristic_from_data(data: &[u8], features: &BlockFeatures) -> Self {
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
        if looks_like_precompressed_media_container(data) {
            eprintln!("[reorder] precompressed media container detected — using Identity");
            return Self {
                actions: Vec::new(),
            };
        }

        if is_likely_random_or_encrypted(data) {
            eprintln!(
                "[reorder] near-random / encrypted data detected (entropy>{:.2}) — using Identity",
                features.entropy
            );
            return Self {
                actions: Vec::new(),
            };
        }

        let mlp_feats = compute_mlp_features(data);
        let domain = detect_reorder_domain(data);
        eprintln!(
            "[reorder] domain={:?}, block_type={:?}, entropy={:.3}, text_ratio={:.3}",
            domain, features.block_type, features.entropy, features.text_ratio
        );

        match domain {
            ReorderDomain::Media => {
                if let Some(mlp) = get_media_mlp() {
                    let actions = select_actions_from_mlp(&mlp_feats, mlp, media_chain_recipes());
                    eprintln!("[reorder] media MLP selected: {:?}", actions);
                    return Self { actions };
                }
                eprintln!("[reorder] media MLP weights not found — will try fallback");
            }
            ReorderDomain::TextBinary => {
                if let Some(mlp) = get_text_bin_mlp() {
                    let actions = select_actions_from_mlp(&mlp_feats, mlp, text_chain_recipes());
                    eprintln!("[reorder] text/bin MLP selected: {:?}", actions);
                    return Self { actions };
                }
                eprintln!("[reorder] text/bin MLP weights not found — will try fallback");
            }
        }

        if let Some(mlp) = get_reorder_mlp() {
            let actions = select_actions_from_mlp(&mlp_feats, mlp, reorder_chain_recipes());
            eprintln!("[reorder] generic reorder MLP selected: {:?}", actions);
            return Self { actions };
        }

        eprintln!("[reorder] no MLP weights available — using heuristic fallback");
        Self::select_heuristic_from_data(data, features)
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
                if features.repetition_ratio > 0.3 {
                    actions.push(TransformAction::Repair);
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
                actions.push(TransformAction::Repair);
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

    pub fn to_transformations(&self) -> Vec<Box<dyn Transformation>> {
        self.actions
            .iter()
            .map(|action| match action {
                TransformAction::Bwt => {
                    Box::new(BwtM03Transformation {}) as Box<dyn Transformation>
                }
                TransformAction::Mtf => Box::new(MtfTransformation {}) as Box<dyn Transformation>,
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

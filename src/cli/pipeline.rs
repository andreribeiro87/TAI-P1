use tai_p1::{
    image_frontend::DecodedStillImage,
    model::ModelKind,
    transformation::{
        Transformation,
        bcj::BcjX86Transformation,
        bwt::BwtM03Transformation,
        byte_plane::BytePlaneTransform,
        color::ColorTransform,
        delta::DeltaTransformation,
        image_native::ImageNativeStillTransform,
        learned_reorder::{TransformAction, select_transformations},
        mtf::MtfTransformation,
        predictor::RowPredictorTransformation,
        repair::RepairTransformation,
        rle::RleTransformation,
        stereo::StereoMidSideTransform,
        wavelet::Wavelet53Transformation,
        wfc::WfcTransformation,
    },
};

use super::types::CliTransform;

pub fn action_to_boxed(a: &TransformAction) -> Box<dyn Transformation> {
    match a {
        TransformAction::Bwt => Box::new(BwtM03Transformation {}),
        TransformAction::Mtf => Box::new(MtfTransformation {}),
        TransformAction::Wfc => Box::new(WfcTransformation {}),
        TransformAction::Rle => Box::new(RleTransformation {}),
        TransformAction::DeltaFirstOrder => Box::new(DeltaTransformation::first_order()),
        TransformAction::DeltaSecondOrder => Box::new(DeltaTransformation::second_order()),
        TransformAction::DeltaXor => Box::new(DeltaTransformation::xor()),
        TransformAction::Repair => Box::new(RepairTransformation {}),
        TransformAction::BcjX86 => Box::new(BcjX86Transformation {}),
        TransformAction::ColorYCoCg => Box::new(ColorTransform {}),
        TransformAction::RowPredictor => Box::new(RowPredictorTransformation {}),
        TransformAction::BytePlane => Box::new(BytePlaneTransform {}),
        TransformAction::StereoMidSide => Box::new(StereoMidSideTransform {}),
        TransformAction::Wavelet53 => Box::new(Wavelet53Transformation {}),
    }
}

pub fn cli_transform_to_action(transform: CliTransform) -> Option<TransformAction> {
    match transform {
        CliTransform::Auto | CliTransform::ImageNativeStill | CliTransform::Identity => None,
        CliTransform::BcjX86 => Some(TransformAction::BcjX86),
        CliTransform::BwtM03 => Some(TransformAction::Bwt),
        CliTransform::Mtf => Some(TransformAction::Mtf),
        CliTransform::Wfc => Some(TransformAction::Wfc),
        CliTransform::Rle => Some(TransformAction::Rle),
        CliTransform::Delta1 => Some(TransformAction::DeltaFirstOrder),
        CliTransform::Delta2 => Some(TransformAction::DeltaSecondOrder),
        CliTransform::DeltaXor => Some(TransformAction::DeltaXor),
        CliTransform::Repair => Some(TransformAction::Repair),
        CliTransform::ColorYcocg => Some(TransformAction::ColorYCoCg),
        CliTransform::RowPredictor => Some(TransformAction::RowPredictor),
        CliTransform::BytePlane => Some(TransformAction::BytePlane),
        CliTransform::StereoMidSide => Some(TransformAction::StereoMidSide),
        CliTransform::Wavelet53 => Some(TransformAction::Wavelet53),
    }
}

pub fn auto_transform_pipeline(data: &[u8]) -> (Vec<Box<dyn Transformation>>, Vec<String>) {
    let actions = select_transformations(data);
    let names: Vec<String> = if actions.is_empty() {
        vec!["Identity".to_string()]
    } else {
        actions.iter().map(|a| format!("{a:?}")).collect()
    };
    (actions.iter().map(|a| action_to_boxed(a)).collect(), names)
}

pub fn boxed_transform_pipeline(spec: &[CliTransform]) -> Vec<Box<dyn Transformation>> {
    spec.iter()
        .filter_map(|t| match t {
            CliTransform::Auto | CliTransform::Identity => None,
            CliTransform::BcjX86 => {
                Some(Box::new(BcjX86Transformation {}) as Box<dyn Transformation>)
            }
            CliTransform::BwtM03 => {
                Some(Box::new(BwtM03Transformation {}) as Box<dyn Transformation>)
            }
            CliTransform::Mtf => Some(Box::new(MtfTransformation {}) as Box<dyn Transformation>),
            CliTransform::Wfc => Some(Box::new(WfcTransformation {}) as Box<dyn Transformation>),
            CliTransform::Rle => Some(Box::new(RleTransformation {}) as Box<dyn Transformation>),
            CliTransform::Delta1 => {
                Some(Box::new(DeltaTransformation::first_order()) as Box<dyn Transformation>)
            }
            CliTransform::Delta2 => {
                Some(Box::new(DeltaTransformation::second_order()) as Box<dyn Transformation>)
            }
            CliTransform::DeltaXor => {
                Some(Box::new(DeltaTransformation::xor()) as Box<dyn Transformation>)
            }
            CliTransform::Repair => {
                Some(Box::new(RepairTransformation {}) as Box<dyn Transformation>)
            }
            CliTransform::ColorYcocg => {
                Some(Box::new(ColorTransform {}) as Box<dyn Transformation>)
            }
            CliTransform::ImageNativeStill => {
                Some(Box::new(ImageNativeStillTransform {}) as Box<dyn Transformation>)
            }
            CliTransform::RowPredictor => {
                Some(Box::new(RowPredictorTransformation {}) as Box<dyn Transformation>)
            }
            CliTransform::BytePlane => {
                Some(Box::new(BytePlaneTransform {}) as Box<dyn Transformation>)
            }
            CliTransform::StereoMidSide => {
                Some(Box::new(StereoMidSideTransform {}) as Box<dyn Transformation>)
            }
            CliTransform::Wavelet53 => {
                Some(Box::new(Wavelet53Transformation {}) as Box<dyn Transformation>)
            }
        })
        .collect()
}

pub fn default_transform_pipeline_for_model(
    model: ModelKind,
    data: &[u8],
) -> (Vec<Box<dyn Transformation>>, Vec<String>) {
    if model.prefers_identity_transform() {
        (Vec::new(), vec!["Identity".to_string()])
    } else {
        auto_transform_pipeline(data)
    }
}

pub fn actions_to_pipeline(
    actions: &[TransformAction],
) -> (Vec<Box<dyn Transformation>>, Vec<String>) {
    let names: Vec<String> = if actions.is_empty() {
        vec!["Identity".to_string()]
    } else {
        actions.iter().map(|action| format!("{action:?}")).collect()
    };
    (actions.iter().map(action_to_boxed).collect(), names)
}

pub fn prepend_image_native_transform(
    mut chain: Vec<Box<dyn Transformation>>,
    mut names: Vec<String>,
) -> (Vec<Box<dyn Transformation>>, Vec<String>) {
    let mut prefixed = Vec::with_capacity(chain.len() + 1);
    prefixed.push(Box::new(ImageNativeStillTransform {}) as Box<dyn Transformation>);
    prefixed.append(&mut chain);

    if names.len() == 1 && names[0] == "Identity" {
        names.clear();
    }
    let mut prefixed_names = Vec::with_capacity(names.len() + 1);
    prefixed_names.push("ImageNativeStill".to_string());
    prefixed_names.append(&mut names);
    (prefixed, prefixed_names)
}

pub fn contains_image_native_transform(spec: &[CliTransform]) -> bool {
    spec.iter()
        .any(|t| matches!(t, CliTransform::ImageNativeStill))
}

pub fn shortlist_text(shortlist: &[ModelKind]) -> String {
    shortlist
        .iter()
        .map(|kind| kind.label())
        .collect::<Vec<_>>()
        .join(" | ")
}

pub fn choose_best_image_native_result(
    decoded: &DecodedStillImage,
    candidate_models: &[ModelKind],
    chains: &[&[TransformAction]],
) -> Result<tai_p1::image_frontend::ImageNativeGridResult, String> {
    tai_p1::image_frontend::evaluate_image_native_grid(decoded, candidate_models, chains, false)
        .into_iter()
        .find(|result| result.compressed_len.is_some())
        .ok_or_else(|| {
            "image-native auto mode found no valid model/transform combination".to_string()
        })
}

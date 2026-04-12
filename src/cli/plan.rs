use std::path::PathBuf;

use tai_p1::{
    compress::{compress_parallel, compress_silent},
    heuristic::{HeuristicMode, InferredCompressionPlan, infer_compression_plan},
    image_frontend::decode_still_image_bytes,
    model::ModelKind,
    transformation::{Transformation, learned_reorder::{TransformAction, select_transformations}},
};

use super::pipeline::{
    actions_to_pipeline, choose_best_image_native_result, default_transform_pipeline_for_model,
    boxed_transform_pipeline, prepend_image_native_transform,
};
use super::types::{CliTransform, PlannedCompression};

pub const IMAGE_NATIVE_TRANSFORM_METADATA_SIZE: usize = 9;

pub fn uses_auto_model(requested: Option<ModelKind>) -> bool {
    match requested {
        None => true,
        Some(
            ModelKind::HeuristicFast
            | ModelKind::HeuristicNormalFast
            | ModelKind::HeuristicNormalAccurate
            | ModelKind::HeuristicAccurate,
        ) => true,
        Some(_) => false,
    }
}

pub fn default_image_native_model_shortlist() -> Vec<ModelKind> {
    vec![
        ModelKind::Order0Adaptive,
        ModelKind::FenwickOrder0,
        ModelKind::Order1,
        ModelKind::FenwickOrder1,
        ModelKind::Order2,
        ModelKind::FenwickOrder2,
        ModelKind::Order3,
        ModelKind::PpmLite,
        ModelKind::PpmZ,
    ]
}

pub fn build_image_native_cli_plan(
    requested_model: Option<ModelKind>,
    data: &[u8],
    manual_transforms: &[CliTransform],
    auto_transforms: bool,
) -> Result<PlannedCompression, String> {
    let decoded = decode_still_image_bytes(data)
        .map_err(|err| format!("image-native front end cannot decode input: {err}"))?;

    let candidate_models = if uses_auto_model(requested_model) {
        default_image_native_model_shortlist()
    } else {
        vec![requested_model.expect("non-auto model should be present")]
    };

    let selected_actions: Vec<TransformAction> = if auto_transforms {
        select_transformations(&decoded.pixels)
    } else {
        manual_transforms
            .iter()
            .filter_map(|t| super::pipeline::cli_transform_to_action(*t))
            .collect()
    };

    let best = choose_best_image_native_result(
        &decoded,
        &candidate_models,
        &[selected_actions.as_slice()],
    )?;

    let (chain, names) = actions_to_pipeline(&best.transform_actions);
    let (chain, names) = prepend_image_native_transform(chain, names);
    Ok(PlannedCompression {
        model: best.model,
        shortlist_label: Some(("image-native shortlist", candidate_models)),
        chain,
        transform_names: names,
        estimated_archive_len: best
            .compressed_len_with_extra_metadata(IMAGE_NATIVE_TRANSFORM_METADATA_SIZE),
        parallel_block_size: None,
    })
}

pub fn build_byte_exact_cli_plan(
    requested_model: Option<ModelKind>,
    input: &PathBuf,
    data: &[u8],
    transforms: &[CliTransform],
    auto_transforms: bool,
) -> PlannedCompression {
    let plan = resolve_requested_plan(requested_model, input);
    let model = plan.model;
    let shortlist_label = plan
        .used_empirical_selector
        .then_some(("empirical shortlist", plan.shortlist.clone()));

    let (chain, transform_names) = if auto_transforms {
        if model.prefers_identity_transform() {
            default_transform_pipeline_for_model(model, data)
        } else if let Some(actions) = &plan.transform_actions {
            actions_to_pipeline(actions)
        } else {
            default_transform_pipeline_for_model(model, data)
        }
    } else {
        let chain = boxed_transform_pipeline(transforms);
        let names: Vec<String> = transforms.iter().map(|t| format!("{t:?}")).collect();
        (chain, names)
    };

    PlannedCompression {
        model,
        shortlist_label,
        chain,
        transform_names,
        estimated_archive_len: None,
        parallel_block_size: plan.parallel_block_size,
    }
}

pub fn measure_archive_len(
    data: &[u8],
    model: ModelKind,
    chain: &[Box<dyn Transformation>],
    parallel_block_size: Option<usize>,
) -> Result<usize, String> {
    let refs: Vec<&dyn Transformation> = chain.iter().map(|item| item.as_ref()).collect();
    match parallel_block_size {
        Some(block_size) => compress_parallel(data, model, block_size, &refs),
        None => compress_silent(data, model, &refs),
    }
        .map(|compressed| compressed.len())
        .map_err(|err| format!("compression planning failed: {err}"))
}

pub fn resolve_requested_plan(
    requested: Option<ModelKind>,
    input: &PathBuf,
) -> InferredCompressionPlan {
    let selected = requested.unwrap_or(ModelKind::HeuristicAccurate);

    match selected {
        ModelKind::HeuristicFast => {
            infer_compression_plan(input.to_str().unwrap_or(""), HeuristicMode::Fast)
        }
        ModelKind::HeuristicNormalFast => {
            infer_compression_plan(input.to_str().unwrap_or(""), HeuristicMode::NormalFast)
        }
        ModelKind::HeuristicNormalAccurate => {
            infer_compression_plan(input.to_str().unwrap_or(""), HeuristicMode::NormalAccurate)
        }
        ModelKind::HeuristicAccurate => {
            infer_compression_plan(input.to_str().unwrap_or(""), HeuristicMode::Accurate)
        }
        _ => InferredCompressionPlan {
            model: selected,
            transform_actions: None,
            shortlist: vec![selected],
            used_empirical_selector: false,
            parallel_block_size: None,
        },
    }
}

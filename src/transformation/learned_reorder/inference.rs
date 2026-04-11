//! MLP and XGBoost inference for transform selection.

use super::REORDER_INPUT_DIM;
use super::chains::TransformAction;
use super::weights::ReorderMlpWeights;
use crate::model::xgboost::XgbMulticlassModel;

pub fn mlp_predict(features: &[f32; REORDER_INPUT_DIM], mlp: &ReorderMlpWeights) -> Vec<f32> {
    let mut hidden = vec![0.0f32; mlp.hidden_dim];
    let mut gated = vec![0.0f32; mlp.hidden_dim];

    for row_idx in 0..mlp.hidden_dim {
        let mut input_acc = mlp.input_b[row_idx];
        let mut gate_acc = mlp.gate_b[row_idx];
        let input_row = &mlp.input_w[row_idx * mlp.input_dim..(row_idx + 1) * mlp.input_dim];
        let gate_row = &mlp.gate_w[row_idx * mlp.input_dim..(row_idx + 1) * mlp.input_dim];
        for col_idx in 0..REORDER_INPUT_DIM {
            input_acc += input_row[col_idx] * features[col_idx];
            gate_acc += gate_row[col_idx] * features[col_idx];
        }
        hidden[row_idx] = silu(input_acc);
        gated[row_idx] = hidden[row_idx] * sigmoid(gate_acc);
    }

    for row_idx in 0..mlp.hidden_dim {
        let mut residual_acc = mlp.hidden_b[row_idx];
        let row = &mlp.hidden_w[row_idx * mlp.hidden_dim..(row_idx + 1) * mlp.hidden_dim];
        for col_idx in 0..mlp.hidden_dim {
            residual_acc += row[col_idx] * gated[col_idx];
        }
        gated[row_idx] += silu(residual_acc);
    }

    let num_chains = mlp.output_b.len();
    let mut logits = vec![0.0f32; num_chains];
    for row_idx in 0..num_chains {
        let mut acc = mlp.output_b[row_idx];
        let row = &mlp.output_w[row_idx * mlp.hidden_dim..(row_idx + 1) * mlp.hidden_dim];
        for col_idx in 0..mlp.hidden_dim {
            acc += row[col_idx] * gated[col_idx];
        }
        logits[row_idx] = acc;
    }

    if !mlp.logit_mask.is_empty() {
        for (logit, &mask_val) in logits.iter_mut().zip(mlp.logit_mask.iter()) {
            *logit += mask_val;
        }
    }

    logits
}

pub fn select_actions_from_mlp(
    features: &[f32; REORDER_INPUT_DIM],
    mlp: &ReorderMlpWeights,
    recipes: &'static [&'static [TransformAction]],
    num_top: Option<usize>,
) -> Vec<Vec<TransformAction>> {
    let top_indices = mlp_predict(features, mlp);
    let mut top_indices = top_indices.iter().enumerate().collect::<Vec<_>>();
    top_indices.sort_by(|(_, left), (_, right)| right.total_cmp(left));
    top_indices.truncate(num_top.unwrap_or(1));
    top_indices
        .iter()
        .map(|(index, _)| recipes[*index].to_vec())
        .collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn select_actions_from_xgb(
    features: &[f32],
    model: &XgbMulticlassModel,
    recipes: &'static [&'static [TransformAction]],
    num_top: Option<usize>,
) -> Vec<Vec<TransformAction>> {
    let ranked = model.predict_ranked_indices(features);
    let top_n = num_top.unwrap_or(1).min(ranked.len()).min(recipes.len());
    ranked[..top_n]
        .iter()
        .filter_map(|&idx| recipes.get(idx).map(|r| r.to_vec()))
        .collect()
}

//! MLP weight loading and storage for the transform reorder policy.

use std::{path::Path, sync::OnceLock};

use super::REORDER_INPUT_DIM;
use super::chains::{media_chain_recipes, reorder_chain_recipes, text_chain_recipes};
use crate::embedded_weights::{ReorderWeightAssets, ReorderXgbAssets, read_embedded_bytes, read_embedded_string};
use crate::model::xgboost::XgbMulticlassModel;

pub struct ReorderMlpWeights {
    pub hidden_dim: usize,
    /// Actual input dimension the weights were trained with.
    pub input_dim: usize,
    pub input_w: Vec<f32>,
    pub input_b: Vec<f32>,
    pub gate_w: Vec<f32>,
    pub gate_b: Vec<f32>,
    pub hidden_w: Vec<f32>,
    pub hidden_b: Vec<f32>,
    pub output_w: Vec<f32>,
    pub output_b: Vec<f32>,
    /// Per-class additive mask applied after the output layer.
    /// `0.0` for present classes, `f32::NEG_INFINITY` for absent ones.
    pub logit_mask: Vec<f32>,
}

static REORDER_MLP: OnceLock<Option<ReorderMlpWeights>> = OnceLock::new();
static TEXT_BIN_MLP: OnceLock<Option<ReorderMlpWeights>> = OnceLock::new();
static MEDIA_MLP: OnceLock<Option<ReorderMlpWeights>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReorderDomain {
    TextBinary,
    Media,
}

pub fn get_reorder_mlp() -> &'static Option<ReorderMlpWeights> {
    REORDER_MLP.get_or_init(init_reorder_mlp)
}

pub fn get_text_bin_mlp() -> &'static Option<ReorderMlpWeights> {
    TEXT_BIN_MLP.get_or_init(|| {
        let source = reorder_weights_source();
        let result = init_named_domain_mlp(
            &[
                (
                    "text_bin_reorder_layer",
                    Some("text_bin_reorder_present_classes"),
                ),
                ("text_reorder_layer", Some("text_reorder_present_classes")),
            ],
            text_chain_recipes().len(),
        );
        match &result {
            Some(_) => eprintln!("[reorder] text/bin MLP loaded from '{source}'"),
            None => eprintln!("[reorder] text/bin MLP not found in '{source}'"),
        }
        result
    })
}

pub fn get_media_mlp() -> &'static Option<ReorderMlpWeights> {
    MEDIA_MLP.get_or_init(|| {
        let source = reorder_weights_source();
        let result = init_named_domain_mlp(
            &[
                ("media_reorder_layer", Some("media_reorder_present_classes")),
                ("image_reorder_layer", Some("image_reorder_present_classes")),
            ],
            media_chain_recipes().len(),
        );
        match &result {
            Some(_) => eprintln!("[reorder] media MLP loaded from '{source}'"),
            None => eprintln!("[reorder] media MLP not found in '{source}'"),
        }
        result
    })
}

fn reorder_weights_override_dir() -> Option<String> {
    std::env::var("REORDER_WEIGHTS_DIR").ok()
}

fn reorder_weights_source() -> String {
    reorder_weights_override_dir().unwrap_or_else(|| "embedded ml/weights/reorder/bin".to_string())
}

fn init_reorder_mlp() -> Option<ReorderMlpWeights> {
    let num_chains = reorder_chain_recipes().len();
    let source = reorder_weights_source();
    let result = try_load_mlp_from_stem("reorder_layer", None, num_chains)
        .or_else(|| try_load_mlp_from_stem("learned_reorder_layer", None, num_chains));
    match &result {
        Some(_) => eprintln!("[reorder] generic reorder MLP loaded from '{source}'"),
        None => eprintln!("[reorder] generic reorder MLP not found in '{source}'"),
    }
    result
}

fn init_named_domain_mlp(
    stems: &[(&str, Option<&str>)],
    num_chains: usize,
) -> Option<ReorderMlpWeights> {
    stems
        .iter()
        .find_map(|(stem, mask_stem)| try_load_mlp_from_stem(stem, *mask_stem, num_chains))
}

fn try_load_mlp_from_stem(
    stem: &str,
    mask_stem: Option<&str>,
    num_chains: usize,
) -> Option<ReorderMlpWeights> {
    let base = match reorder_weights_override_dir() {
        Some(dir) => format!("{dir}/{stem}"),
        None => stem.to_string(),
    };
    let l1w_path = format!("{base}1_weight.bin");
    if !weight_exists(&l1w_path) {
        return None;
    }

    let mut weights = load_mlp_weights(&base, num_chains)?;
    if let Some(mask_stem) = mask_stem {
        let mask_path = match reorder_weights_override_dir() {
            Some(dir) => format!("{dir}/{mask_stem}.bin"),
            None => format!("{mask_stem}.bin"),
        };
        weights.logit_mask = load_present_class_mask(&mask_path, num_chains);
    }
    Some(weights)
}

fn load_mlp_weights(base: &str, num_chains: usize) -> Option<ReorderMlpWeights> {
    let input_w = load_f32_bin(&format!("{base}1_weight.bin"));
    let input_b = load_f32_bin(&format!("{base}1_bias.bin"));
    let gate_w = load_f32_bin(&format!("{base}2_weight.bin"));
    let gate_b = load_f32_bin(&format!("{base}2_bias.bin"));
    let hidden_w = load_f32_bin(&format!("{base}3_weight.bin"));
    let hidden_b = load_f32_bin(&format!("{base}3_bias.bin"));
    let output_w = load_f32_bin(&format!("{base}4_weight.bin"));
    let output_b = load_f32_bin(&format!("{base}4_bias.bin"));

    let hidden_dim = input_b.len();
    if hidden_dim == 0 {
        return None;
    }

    let input_dim = if input_w.len() % hidden_dim == 0 {
        input_w.len() / hidden_dim
    } else {
        return None;
    };

    if input_dim < REORDER_INPUT_DIM {
        eprintln!(
            "[reorder] WARNING: weight input_dim={input_dim} < REORDER_INPUT_DIM={REORDER_INPUT_DIM} — cannot load"
        );
        return None;
    }
    if input_dim != REORDER_INPUT_DIM {
        eprintln!(
            "[reorder] WARNING: weight input_dim={input_dim} != REORDER_INPUT_DIM={REORDER_INPUT_DIM} — will zero-pad runtime features"
        );
    }

    let weights = ReorderMlpWeights {
        hidden_dim,
        input_dim,
        input_w,
        input_b,
        gate_w,
        gate_b,
        hidden_w,
        hidden_b,
        output_w,
        output_b,
        logit_mask: Vec::new(),
    };

    if weights.gate_w.len() != hidden_dim * input_dim
        || weights.gate_b.len() != hidden_dim
        || weights.hidden_w.len() != hidden_dim * hidden_dim
        || weights.hidden_b.len() != hidden_dim
        || weights.output_w.len() != num_chains * hidden_dim
        || weights.output_b.len() != num_chains
    {
        return None;
    }

    Some(weights)
}

fn load_present_class_mask(path: &str, num_chains: usize) -> Vec<f32> {
    let bytes = match load_weight_bytes(path) {
        Some(bytes) => bytes,
        None => return Vec::new(),
    };
    if bytes.len() < 4 {
        return Vec::new();
    }
    let n_present = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let mut mask = vec![f32::NEG_INFINITY; num_chains];
    for i in 0..n_present {
        let offset = 4 + i * 4;
        if offset + 4 <= bytes.len() {
            let idx = u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            if idx < num_chains {
                mask[idx] = 0.0;
            }
        }
    }
    mask
}

fn load_f32_bin(path: &str) -> Vec<f32> {
    let bytes = load_weight_bytes(path).unwrap_or_else(|| panic!("Cannot read {path}"));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn load_weight_bytes(path: &str) -> Option<Vec<u8>> {
    if is_filesystem_path(path) {
        std::fs::read(path).ok()
    } else {
        read_embedded_bytes::<ReorderWeightAssets>(path).ok()
    }
}

fn weight_exists(path: &str) -> bool {
    if is_filesystem_path(path) {
        Path::new(path).exists()
    } else {
        ReorderWeightAssets::get(path).is_some()
    }
}

fn is_filesystem_path(path: &str) -> bool {
    Path::new(path).is_absolute() || path.contains(std::path::MAIN_SEPARATOR)
}

static TEXT_XGB_REORDER: OnceLock<Option<XgbMulticlassModel>> = OnceLock::new();

pub fn get_text_xgb_reorder() -> &'static Option<XgbMulticlassModel> {
    TEXT_XGB_REORDER.get_or_init(|| {
        let result = load_xgb_reorder_model("text");
        match &result {
            Some(m) => eprintln!(
                "[reorder] XGBoost text reorder loaded ({} classes)",
                m.num_classes()
            ),
            None => eprintln!("[reorder] XGBoost text reorder not found"),
        }
        result
    })
}

fn load_xgb_reorder_model(domain: &str) -> Option<XgbMulticlassModel> {
    let json_name = format!("xgb_reorder_{domain}.json");

    if let Some(dir) = reorder_weights_override_dir() {
        let path = Path::new(&dir).parent()?.join(&json_name);
        if path.exists() {
            return XgbMulticlassModel::load(&path).ok();
        }
    }

    let content = read_embedded_string::<ReorderXgbAssets>(&json_name).ok()?;
    XgbMulticlassModel::load_from_json(&json_name, &content).ok()
}

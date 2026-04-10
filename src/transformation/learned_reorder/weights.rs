//! MLP weight loading and storage for the transform reorder policy.

use std::{path::Path, sync::OnceLock};

use super::REORDER_INPUT_DIM;
use super::chains::{media_chain_recipes, reorder_chain_recipes, text_chain_recipes};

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
        let dir = reorder_weights_dir();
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
            Some(_) => eprintln!("[reorder] text/bin MLP loaded from '{dir}'"),
            None => eprintln!("[reorder] text/bin MLP not found in '{dir}'"),
        }
        result
    })
}

pub fn get_media_mlp() -> &'static Option<ReorderMlpWeights> {
    MEDIA_MLP.get_or_init(|| {
        let dir = reorder_weights_dir();
        let result = init_named_domain_mlp(
            &[
                ("media_reorder_layer", Some("media_reorder_present_classes")),
                ("image_reorder_layer", Some("image_reorder_present_classes")),
            ],
            media_chain_recipes().len(),
        );
        match &result {
            Some(_) => eprintln!("[reorder] media MLP loaded from '{dir}'"),
            None => eprintln!("[reorder] media MLP not found in '{dir}'"),
        }
        result
    })
}

fn reorder_weights_dir() -> String {
    std::env::var("REORDER_WEIGHTS_DIR").unwrap_or_else(|_| {
        let cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|_| ".".to_string());
        format!("{cwd}/ml/weights/reorder/bin")
    })
}

fn init_reorder_mlp() -> Option<ReorderMlpWeights> {
    let num_chains = reorder_chain_recipes().len();
    let dir = reorder_weights_dir();
    let result = try_load_mlp_from_stem("reorder_layer", None, num_chains)
        .or_else(|| try_load_mlp_from_stem("learned_reorder_layer", None, num_chains));
    match &result {
        Some(_) => eprintln!("[reorder] generic reorder MLP loaded from '{dir}'"),
        None => eprintln!("[reorder] generic reorder MLP not found in '{dir}'"),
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
    let dir = reorder_weights_dir();
    let base = format!("{dir}/{stem}");
    let l1w_path = format!("{base}1_weight.bin");
    if !Path::new(&l1w_path).exists() {
        return None;
    }

    let mut weights = load_mlp_weights(&base, num_chains)?;
    if let Some(mask_stem) = mask_stem {
        let mask_path = format!("{dir}/{mask_stem}.bin");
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
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return Vec::new(),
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
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("Cannot read {path}: {e}"));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

//! RWKV (Receptance Weighted Key Value) recurrent neural model for compression.
//!
//! RWKV is a recurrent architecture with transformer-level performance but O(1)
//! inference per token. It uses a time-mixing mechanism with linear attention,
//! making it suitable for very long streams.
//!
//! ## Architecture
//!
//! - RWKV-tiny: d_model=128, 2 layers
//! - Time-mixing: WKV attention with learnable per-channel decay
//! - Channel-mixing: Feed-forward with gating (ReLU²)
//! - Output: logits over 256 byte values
//!
//! ## Training
//!
//! Weights are trained offline in Python (PyTorch) and exported as flat f32
//! arrays. Time-decay vectors can be updated online during compression.

use std::path::PathBuf;
use std::sync::OnceLock;

pub(super) const D_MODEL: usize = 128;
pub(super) const VOCAB_SIZE: usize = 256;
pub(super) const NUM_LAYERS: usize = 2;
pub(super) const HIDDEN_FACTOR: usize = 4;

static RWKV_WEIGHTS_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn rwkv_weights_dir() -> PathBuf {
    RWKV_WEIGHTS_DIR
        .get_or_init(|| {
            std::env::var("RWKV_WEIGHTS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("weights/rwkv"))
        })
        .clone()
}

#[inline]
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn relu(x: f32) -> f32 {
    x.max(0.0)
}

pub(super) struct LayerNorm {
    pub(super) weight: [f32; D_MODEL],
    pub(super) bias: [f32; D_MODEL],
    pub(super) eps: f32,
}

impl LayerNorm {
    pub(super) fn new() -> Self {
        Self {
            weight: [1.0; D_MODEL],
            bias: [0.0; D_MODEL],
            eps: 1e-5,
        }
    }

    pub(super) fn forward(&self, x: &[f32; D_MODEL]) -> [f32; D_MODEL] {
        let mut mean = 0.0f32;
        for &v in x.iter() {
            mean += v;
        }
        mean /= D_MODEL as f32;

        let mut var = 0.0f32;
        for &v in x.iter() {
            let d = v - mean;
            var += d * d;
        }
        var /= D_MODEL as f32;

        let inv_std = 1.0 / (var + self.eps).sqrt();
        let mut out = [0.0f32; D_MODEL];
        for i in 0..D_MODEL {
            out[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
        out
    }

    pub(super) fn load(weights: &[f32], bias: &[f32]) -> Self {
        let mut ln = Self::new();
        for i in 0..D_MODEL {
            ln.weight[i] = weights[i];
            ln.bias[i] = bias[i];
        }
        ln
    }
}

pub(super) struct Linear {
    pub(super) weight: Vec<Vec<f32>>,
    pub(super) bias: Option<Vec<f32>>,
    pub(super) in_dim: usize,
    pub(super) out_dim: usize,
}

impl Linear {
    pub(super) fn new(in_dim: usize, out_dim: usize, bias: bool) -> Self {
        Self {
            weight: vec![vec![0.0; in_dim]; out_dim],
            bias: if bias { Some(vec![0.0; out_dim]) } else { None },
            in_dim,
            out_dim,
        }
    }

    pub(super) fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        for i in 0..self.out_dim {
            let mut sum = 0.0f32;
            for j in 0..self.in_dim {
                sum += self.weight[i][j] * x[j];
            }
            if let Some(ref b) = self.bias {
                sum += b[i];
            }
            out[i] = sum;
        }
        out
    }

    pub(super) fn load_weights(
        weight_data: &[f32],
        bias_data: Option<&[f32]>,
        in_dim: usize,
        out_dim: usize,
    ) -> Self {
        let mut layer = Self::new(in_dim, out_dim, bias_data.is_some());
        for i in 0..out_dim {
            for j in 0..in_dim {
                layer.weight[i][j] = weight_data[i * in_dim + j];
            }
        }
        if let (Some(bd), Some(b)) = (bias_data, &mut layer.bias) {
            for i in 0..out_dim {
                b[i] = bd[i];
            }
        }
        layer
    }
}

/// Time-mixing state for RWKV layer.
#[derive(Debug, Clone)]
pub struct RwkvTimeState {
    pub numerator: [f32; D_MODEL],
    pub denominator: [f32; D_MODEL],
}

impl Default for RwkvTimeState {
    fn default() -> Self {
        Self::new()
    }
}

impl RwkvTimeState {
    pub fn new() -> Self {
        Self {
            numerator: [0.0; D_MODEL],
            denominator: [0.0; D_MODEL],
        }
    }
}

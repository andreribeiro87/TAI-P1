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

const D_MODEL: usize = 128;
const VOCAB_SIZE: usize = 256;
const NUM_LAYERS: usize = 2;
const HIDDEN_FACTOR: usize = 4;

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

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn relu(x: f32) -> f32 {
    x.max(0.0)
}

/// LayerNorm for f32 arrays.
struct LayerNorm {
    weight: [f32; D_MODEL],
    bias: [f32; D_MODEL],
    eps: f32,
}

impl LayerNorm {
    fn new() -> Self {
        Self {
            weight: [1.0; D_MODEL],
            bias: [0.0; D_MODEL],
            eps: 1e-5,
        }
    }

    fn forward(&self, x: &[f32; D_MODEL]) -> [f32; D_MODEL] {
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

    fn load(weights: &[f32], bias: &[f32]) -> Self {
        let mut ln = Self::new();
        for i in 0..D_MODEL {
            ln.weight[i] = weights[i];
            ln.bias[i] = bias[i];
        }
        ln
    }
}

/// Linear layer for f32 arrays.
struct Linear {
    weight: Vec<Vec<f32>>,
    bias: Option<Vec<f32>>,
    in_dim: usize,
    out_dim: usize,
}

impl Linear {
    fn new(in_dim: usize, out_dim: usize, bias: bool) -> Self {
        Self {
            weight: vec![vec![0.0; in_dim]; out_dim],
            bias: if bias { Some(vec![0.0; out_dim]) } else { None },
            in_dim,
            out_dim,
        }
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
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

    fn load_weights(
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

/// RWKV Time-Mixing block.
///
/// Implements the WKV (Weighted Key-Value) attention with learnable
/// per-channel time decay. O(1) per token during inference.
///
/// Formula:
///   decay = exp(-exp(time_decay))
///   u = sigmoid(time_first)
///   wkv = numerator / (denominator + eps)
///   output = sigmoid(receptance) * output_proj(wkv)
struct RwkvTimeMix {
    time_decay: [f32; D_MODEL],
    time_first: [f32; D_MODEL],
    key: Linear,
    value: Linear,
    receptance: Linear,
    output: Linear,
}

impl RwkvTimeMix {
    fn new() -> Self {
        Self {
            time_decay: [-2.0; D_MODEL],
            time_first: [3.0; D_MODEL],
            key: Linear::new(D_MODEL, D_MODEL, false),
            value: Linear::new(D_MODEL, D_MODEL, false),
            receptance: Linear::new(D_MODEL, D_MODEL, false),
            output: Linear::new(D_MODEL, D_MODEL, false),
        }
    }

    fn forward(
        &self,
        x: &[f32; D_MODEL],
        state: &RwkvTimeState,
    ) -> ([f32; D_MODEL], RwkvTimeState) {
        let k = self.key.forward(x);
        let v = self.value.forward(x);
        let r = {
            let raw = self.receptance.forward(x);
            let mut out = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                out[i] = sigmoid(raw[i]);
            }
            out
        };

        let decay = {
            let mut d = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                d[i] = (-(-self.time_decay[i]).exp()).exp();
            }
            d
        };

        let u = {
            let mut uf = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                uf[i] = sigmoid(self.time_first[i]);
            }
            uf
        };

        let kv_u = {
            let mut kv = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                kv[i] = u[i] * k[i] * v[i];
            }
            kv
        };

        let k_u = {
            let mut ku = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                ku[i] = u[i] * k[i];
            }
            ku
        };

        let wkv = {
            let mut w = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                w[i] = state.numerator[i] / (state.denominator[i] + 1e-8);
            }
            w
        };

        let out = {
            let raw = self.output.forward(&wkv);
            let mut o = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                o[i] = r[i] * raw[i];
            }
            o
        };

        let new_state = RwkvTimeState {
            numerator: {
                let mut n = [0.0f32; D_MODEL];
                for i in 0..D_MODEL {
                    n[i] = decay[i] * state.numerator[i] + kv_u[i];
                }
                n
            },
            denominator: {
                let mut d = [0.0f32; D_MODEL];
                for i in 0..D_MODEL {
                    d[i] = decay[i] * state.denominator[i] + k_u[i];
                }
                d
            },
        };

        (out, new_state)
    }

    fn load_from_arrays(
        time_decay: &[f32],
        time_first: &[f32],
        key_w: &[f32],
        value_w: &[f32],
        receptance_w: &[f32],
        output_w: &[f32],
    ) -> Self {
        let mut tm = Self::new();
        for i in 0..D_MODEL {
            tm.time_decay[i] = time_decay[i];
            tm.time_first[i] = time_first[i];
        }
        tm.key = Linear::load_weights(key_w, None, D_MODEL, D_MODEL);
        tm.value = Linear::load_weights(value_w, None, D_MODEL, D_MODEL);
        tm.receptance = Linear::load_weights(receptance_w, None, D_MODEL, D_MODEL);
        tm.output = Linear::load_weights(output_w, None, D_MODEL, D_MODEL);
        tm
    }
}

/// RWKV Channel-Mixing block.
///
/// Feed-forward with gating: k = ReLU²(key(x)), v = value(k), r = sigmoid(receptance(x))
/// output = r * v
struct RwkvChannelMix {
    key: Linear,
    value: Linear,
    receptance: Linear,
}

impl RwkvChannelMix {
    fn new() -> Self {
        let hidden = D_MODEL * HIDDEN_FACTOR;
        Self {
            key: Linear::new(D_MODEL, hidden, false),
            value: Linear::new(hidden, D_MODEL, false),
            receptance: Linear::new(D_MODEL, D_MODEL, false),
        }
    }

    fn forward(&self, x: &[f32; D_MODEL]) -> [f32; D_MODEL] {
        let k_raw = self.key.forward(x);
        let k: Vec<f32> = k_raw.iter().map(|&v| relu(v) * relu(v)).collect();
        let v = self.value.forward(&k);
        let r = {
            let raw = self.receptance.forward(x);
            let mut out = [0.0f32; D_MODEL];
            for i in 0..D_MODEL {
                out[i] = sigmoid(raw[i]);
            }
            out
        };

        let mut out = [0.0f32; D_MODEL];
        for i in 0..D_MODEL {
            out[i] = r[i] * v[i];
        }
        out
    }

    fn load_from_arrays(key_w: &[f32], value_w: &[f32], receptance_w: &[f32]) -> Self {
        let hidden = D_MODEL * HIDDEN_FACTOR;
        Self {
            key: Linear::load_weights(key_w, None, D_MODEL, hidden),
            value: Linear::load_weights(value_w, None, hidden, D_MODEL),
            receptance: Linear::load_weights(receptance_w, None, D_MODEL, D_MODEL),
        }
    }
}

/// Single RWKV layer with time-mixing and channel-mixing.
struct RwkvLayer {
    ln1: LayerNorm,
    time_mix: RwkvTimeMix,
    ln2: LayerNorm,
    channel_mix: RwkvChannelMix,
}

impl RwkvLayer {
    fn new() -> Self {
        Self {
            ln1: LayerNorm::new(),
            time_mix: RwkvTimeMix::new(),
            ln2: LayerNorm::new(),
            channel_mix: RwkvChannelMix::new(),
        }
    }

    fn forward(
        &self,
        x: &[f32; D_MODEL],
        state: &RwkvTimeState,
    ) -> ([f32; D_MODEL], RwkvTimeState) {
        let x_norm = self.ln1.forward(x);
        let (time_out, new_state) = self.time_mix.forward(&x_norm, state);

        let mut x_after_time = [0.0f32; D_MODEL];
        for i in 0..D_MODEL {
            x_after_time[i] = x[i] + time_out[i];
        }

        let x_norm2 = self.ln2.forward(&x_after_time);
        let channel_out = self.channel_mix.forward(&x_norm2);

        let mut out = [0.0f32; D_MODEL];
        for i in 0..D_MODEL {
            out[i] = x_after_time[i] + channel_out[i];
        }

        (out, new_state)
    }
}

/// RWKV recurrent model for byte-level compression.
///
/// Architecture matches the Python RWKVTiny:
/// - d_model = 128
/// - 2 layers
/// - Embedding from byte to d_model
/// - LayerNorm output
/// - Linear head to 256 logits
pub struct RwkvModel {
    embedding: Vec<[f32; D_MODEL]>,
    layers: Vec<RwkvLayer>,
    ln_out: LayerNorm,
    head: Linear,
    states: Vec<RwkvTimeState>,
}

impl RwkvModel {
    pub fn new() -> Self {
        let mut embedding = Vec::with_capacity(VOCAB_SIZE);
        for _ in 0..VOCAB_SIZE {
            embedding.push([0.0; D_MODEL]);
        }

        let layers: Vec<RwkvLayer> = (0..NUM_LAYERS).map(|_| RwkvLayer::new()).collect();
        let states: Vec<RwkvTimeState> = (0..NUM_LAYERS).map(|_| RwkvTimeState::new()).collect();

        Self {
            embedding,
            layers,
            ln_out: LayerNorm::new(),
            head: Linear::new(D_MODEL, VOCAB_SIZE, false),
            states,
        }
    }

    pub fn predict_next(&mut self, byte_val: u8) -> [f32; VOCAB_SIZE] {
        let mut x = self.embedding[byte_val as usize];

        for (i, layer) in self.layers.iter().enumerate() {
            let (new_x, new_state) = layer.forward(&x, &self.states[i]);
            x = new_x;
            self.states[i] = new_state;
        }

        x = self.ln_out.forward(&x);
        let logits = self.head.forward(&x);

        let mut out = [0.0f32; VOCAB_SIZE];
        for i in 0..VOCAB_SIZE {
            out[i] = logits[i];
        }
        out
    }

    pub fn reset_state(&mut self) {
        for state in &mut self.states {
            *state = RwkvTimeState::new();
        }
    }

    pub fn load_weights_from_f32(
        &mut self,
        embedding_w: &[f32],
        layer_params: &[(
            &[f32],
            &[f32],
            &[f32],
            &[f32],
            &[f32],
            &[f32],
            &[f32],
            &[f32],
        )],
        ln_out_w: &[f32],
        ln_out_b: &[f32],
        head_w: &[f32],
    ) {
        for i in 0..VOCAB_SIZE {
            for j in 0..D_MODEL {
                self.embedding[i][j] = embedding_w[i * D_MODEL + j];
            }
        }

        for (layer, params) in self.layers.iter_mut().zip(layer_params.iter()) {
            layer.ln1 = LayerNorm::load(params.0, params.1);
            layer.time_mix = RwkvTimeMix::load_from_arrays(
                params.2, // time_decay
                params.3, // time_first
                params.4, // key_w
                params.5, // value_w
                params.6, // receptance_w
                params.7, // output_w
            );
        }

        self.ln_out = LayerNorm::load(ln_out_w, ln_out_b);
        self.head = Linear::load_weights(head_w, None, D_MODEL, VOCAB_SIZE);
    }

    /// Update time-decay parameters online (MAML fine-tuning).
    pub fn update_time_decay(&mut self, layer_idx: usize, gradients: &[f32; D_MODEL], lr: f32) {
        if layer_idx < self.layers.len() {
            for i in 0..D_MODEL {
                self.layers[layer_idx].time_mix.time_decay[i] -= lr * gradients[i];
            }
        }
    }

    pub fn get_states(&self) -> &[RwkvTimeState] {
        &self.states
    }

    pub fn set_states(&mut self, states: Vec<RwkvTimeState>) {
        self.states = states;
    }
}

impl Default for RwkvModel {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rwkv_model_creation() {
        let model = RwkvModel::new();
        assert_eq!(model.embedding.len(), VOCAB_SIZE);
        assert_eq!(model.layers.len(), NUM_LAYERS);
        assert_eq!(model.states.len(), NUM_LAYERS);
    }

    #[test]
    fn test_rwkv_predict_next() {
        let mut model = RwkvModel::new();
        let logits = model.predict_next(b'h');
        assert_eq!(logits.len(), VOCAB_SIZE);
        for &logit in &logits {
            assert!(logit.is_finite());
        }
    }

    #[test]
    fn test_rwkv_predict_sequence() {
        let mut model = RwkvModel::new();
        let data = b"hello world";

        for &byte in data {
            let logits = model.predict_next(byte);
            assert_eq!(logits.len(), VOCAB_SIZE);
        }
    }

    #[test]
    fn test_rwkv_reset_state() {
        let mut model = RwkvModel::new();
        model.predict_next(b'a');
        model.predict_next(b'b');

        model.reset_state();
        for state in &model.states {
            for &n in &state.numerator {
                assert_eq!(n, 0.0);
            }
            for &d in &state.denominator {
                assert_eq!(d, 0.0);
            }
        }
    }

    #[test]
    fn test_time_mix_basic() {
        let tm = RwkvTimeMix::new();
        let x = [0.1f32; D_MODEL];
        let state = RwkvTimeState::new();

        let (out, new_state) = tm.forward(&x, &state);
        assert_eq!(out.len(), D_MODEL);
        for &v in &out {
            assert!(v.is_finite());
        }
        for &v in &new_state.numerator {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_channel_mix_basic() {
        let cm = RwkvChannelMix::new();
        let x = [0.1f32; D_MODEL];
        let out = cm.forward(&x);
        assert_eq!(out.len(), D_MODEL);
        for &v in &out {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(10.0) > 0.99);
        assert!(sigmoid(-10.0) < 0.01);
    }

    #[test]
    fn test_layer_norm() {
        let ln = LayerNorm::new();
        let x = [1.0, 2.0, 3.0, 4.0];
        let mut x_arr = [0.0f32; D_MODEL];
        for i in 0..4 {
            x_arr[i] = x[i];
        }
        let out = ln.forward(&x_arr);
        let mut mean = 0.0f32;
        for &v in &out {
            mean += v;
        }
        mean /= D_MODEL as f32;
        assert!(mean.abs() < 1e-4);
    }
}

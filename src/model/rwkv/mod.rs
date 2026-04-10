mod blocks;
mod primitives;

pub use primitives::{RwkvTimeState, rwkv_weights_dir};

use blocks::{RwkvChannelMix, RwkvLayer, RwkvTimeMix};
use primitives::{D_MODEL, LayerNorm, Linear, NUM_LAYERS, VOCAB_SIZE};

/// RWKV recurrent model for byte-level compression.
///
/// Architecture matches the Python RWKVTiny:
/// - d_model = 128, 2 layers
/// - Embedding from byte to d_model
/// - LayerNorm output, linear head to 256 logits
pub struct RwkvModel {
    embedding: Vec<[f32; D_MODEL]>,
    layers: Vec<RwkvLayer>,
    ln_out: LayerNorm,
    head: Linear,
    states: Vec<RwkvTimeState>,
}

impl RwkvModel {
    pub fn new() -> Self {
        let embedding = (0..VOCAB_SIZE).map(|_| [0.0; D_MODEL]).collect();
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
        for i in 0..VOCAB_SIZE { out[i] = logits[i]; }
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
            &[f32], &[f32], &[f32], &[f32], &[f32], &[f32], &[f32], &[f32],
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
                params.2, params.3, params.4, params.5, params.6, params.7,
            );
            _ = RwkvChannelMix::new(); // channel_mix stays default (not in params tuple)
        }
        self.ln_out = LayerNorm::load(ln_out_w, ln_out_b);
        self.head = Linear::load_weights(head_w, None, D_MODEL, VOCAB_SIZE);
    }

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
    use primitives::{D_MODEL, VOCAB_SIZE, LayerNorm, sigmoid, relu};
    use blocks::{RwkvTimeMix, RwkvChannelMix};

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
        for &logit in &logits { assert!(logit.is_finite()); }
    }

    #[test]
    fn test_rwkv_predict_sequence() {
        let mut model = RwkvModel::new();
        for &byte in b"hello world" {
            let logits = model.predict_next(byte);
            assert_eq!(logits.len(), VOCAB_SIZE);
        }
    }

    #[test]
    fn test_rwkv_reset_state() {
        let mut model = RwkvModel::new();
        model.predict_next(b'a');
        model.reset_state();
        for state in &model.states {
            for &n in &state.numerator { assert_eq!(n, 0.0); }
            for &d in &state.denominator { assert_eq!(d, 0.0); }
        }
    }

    #[test]
    fn test_time_mix_basic() {
        let tm = RwkvTimeMix::new();
        let x = [0.1f32; D_MODEL];
        let state = RwkvTimeState::new();
        let (out, new_state) = tm.forward(&x, &state);
        assert_eq!(out.len(), D_MODEL);
        for &v in &out { assert!(v.is_finite()); }
        for &v in &new_state.numerator { assert!(v.is_finite()); }
    }

    #[test]
    fn test_channel_mix_basic() {
        let cm = RwkvChannelMix::new();
        let x = [0.1f32; D_MODEL];
        let out = cm.forward(&x);
        assert_eq!(out.len(), D_MODEL);
        for &v in &out { assert!(v.is_finite()); }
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
        let mut x_arr = [0.0f32; D_MODEL];
        for (i, v) in [1.0, 2.0, 3.0, 4.0f32].iter().enumerate() { x_arr[i] = *v; }
        let out = ln.forward(&x_arr);
        let mean: f32 = out.iter().sum::<f32>() / D_MODEL as f32;
        assert!(mean.abs() < 1e-4);
    }

    #[test]
    fn test_relu() {
        assert_eq!(relu(-1.0), 0.0);
        assert_eq!(relu(1.0), 1.0);
    }
}

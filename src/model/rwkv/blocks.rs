use super::primitives::{
    D_MODEL, HIDDEN_FACTOR, LayerNorm, Linear, RwkvTimeState, relu, sigmoid,
};

/// RWKV Time-Mixing block.
///
/// Implements the WKV (Weighted Key-Value) attention with learnable
/// per-channel time decay. O(1) per token during inference.
pub(super) struct RwkvTimeMix {
    pub(super) time_decay: [f32; D_MODEL],
    pub(super) time_first: [f32; D_MODEL],
    key: Linear,
    value: Linear,
    receptance: Linear,
    output: Linear,
}

impl RwkvTimeMix {
    pub(super) fn new() -> Self {
        Self {
            time_decay: [-2.0; D_MODEL],
            time_first: [3.0; D_MODEL],
            key: Linear::new(D_MODEL, D_MODEL, false),
            value: Linear::new(D_MODEL, D_MODEL, false),
            receptance: Linear::new(D_MODEL, D_MODEL, false),
            output: Linear::new(D_MODEL, D_MODEL, false),
        }
    }

    pub(super) fn forward(
        &self,
        x: &[f32; D_MODEL],
        state: &RwkvTimeState,
    ) -> ([f32; D_MODEL], RwkvTimeState) {
        let k = self.key.forward(x);
        let v = self.value.forward(x);
        let r = {
            let raw = self.receptance.forward(x);
            let mut out = [0.0f32; D_MODEL];
            for i in 0..D_MODEL { out[i] = sigmoid(raw[i]); }
            out
        };
        let decay = {
            let mut d = [0.0f32; D_MODEL];
            for i in 0..D_MODEL { d[i] = (-(-self.time_decay[i]).exp()).exp(); }
            d
        };
        let u = {
            let mut uf = [0.0f32; D_MODEL];
            for i in 0..D_MODEL { uf[i] = sigmoid(self.time_first[i]); }
            uf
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
            for i in 0..D_MODEL { o[i] = r[i] * raw[i]; }
            o
        };
        let new_state = RwkvTimeState {
            numerator: {
                let mut n = [0.0f32; D_MODEL];
                for i in 0..D_MODEL { n[i] = decay[i] * state.numerator[i] + u[i] * k[i] * v[i]; }
                n
            },
            denominator: {
                let mut d = [0.0f32; D_MODEL];
                for i in 0..D_MODEL { d[i] = decay[i] * state.denominator[i] + u[i] * k[i]; }
                d
            },
        };
        (out, new_state)
    }

    pub(super) fn load_from_arrays(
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
pub(super) struct RwkvChannelMix {
    key: Linear,
    value: Linear,
    receptance: Linear,
}

impl RwkvChannelMix {
    pub(super) fn new() -> Self {
        let hidden = D_MODEL * HIDDEN_FACTOR;
        Self {
            key: Linear::new(D_MODEL, hidden, false),
            value: Linear::new(hidden, D_MODEL, false),
            receptance: Linear::new(D_MODEL, D_MODEL, false),
        }
    }

    pub(super) fn forward(&self, x: &[f32; D_MODEL]) -> [f32; D_MODEL] {
        let k_raw = self.key.forward(x);
        let k: Vec<f32> = k_raw.iter().map(|&v| relu(v) * relu(v)).collect();
        let v = self.value.forward(&k);
        let r = {
            let raw = self.receptance.forward(x);
            let mut out = [0.0f32; D_MODEL];
            for i in 0..D_MODEL { out[i] = sigmoid(raw[i]); }
            out
        };
        let mut out = [0.0f32; D_MODEL];
        for i in 0..D_MODEL { out[i] = r[i] * v[i]; }
        out
    }

    pub(super) fn load_from_arrays(key_w: &[f32], value_w: &[f32], receptance_w: &[f32]) -> Self {
        let hidden = D_MODEL * HIDDEN_FACTOR;
        Self {
            key: Linear::load_weights(key_w, None, D_MODEL, hidden),
            value: Linear::load_weights(value_w, None, hidden, D_MODEL),
            receptance: Linear::load_weights(receptance_w, None, D_MODEL, D_MODEL),
        }
    }
}

/// Single RWKV layer with time-mixing and channel-mixing.
pub(super) struct RwkvLayer {
    pub(super) ln1: LayerNorm,
    pub(super) time_mix: RwkvTimeMix,
    pub(super) ln2: LayerNorm,
    pub(super) channel_mix: RwkvChannelMix,
}

impl RwkvLayer {
    pub(super) fn new() -> Self {
        Self {
            ln1: LayerNorm::new(),
            time_mix: RwkvTimeMix::new(),
            ln2: LayerNorm::new(),
            channel_mix: RwkvChannelMix::new(),
        }
    }

    pub(super) fn forward(
        &self,
        x: &[f32; D_MODEL],
        state: &RwkvTimeState,
    ) -> ([f32; D_MODEL], RwkvTimeState) {
        let x_norm = self.ln1.forward(x);
        let (time_out, new_state) = self.time_mix.forward(&x_norm, state);

        let mut x_after_time = [0.0f32; D_MODEL];
        for i in 0..D_MODEL { x_after_time[i] = x[i] + time_out[i]; }

        let x_norm2 = self.ln2.forward(&x_after_time);
        let channel_out = self.channel_mix.forward(&x_norm2);

        let mut out = [0.0f32; D_MODEL];
        for i in 0..D_MODEL { out[i] = x_after_time[i] + channel_out[i]; }

        (out, new_state)
    }
}

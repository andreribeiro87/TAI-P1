//! Gated MLP Mixer for combining model predictions.
//!
//! The mixer is the central arbiter of the compression system. It takes
//! M model predictions (logit-stretched probabilities) and learns online
//! how to optimally combine them for the current context.
//!
//! ## Architecture
//!
//! ```text
//! Input: z ∈ R^M (model logits)
//! Layer 1: h = SiLU(W1 · z + b1)         h ∈ R^64
//! Gate:    g = σ(Wg · z + bg)            g ∈ R^64
//! Gated:   h' = h ⊙ g                    h' ∈ R^64
//! Layer 2: out = W2 · h' + b2            out ∈ R^256
//! ```
//!
//! ## Online SGD
//!
//! After observing the true byte y, cross-entropy loss is backpropagated
//! through the mixer. Learning rate: η = 1e-3 (cosine-annealed).
//!
//! ## Drift Handling
//!
//! When drift is detected by the Mondrian Forest, the learning rate is
//! spiked by 5× and decays back over 1024 bytes.

mod impl_gated_mlp;

use std::path::PathBuf;
use std::sync::OnceLock;

const DEFAULT_HIDDEN_DIM: usize = 64;
const VOCAB_SIZE: usize = 256;

static MIXER_WEIGHTS_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn mixer_weights_dir() -> PathBuf {
    MIXER_WEIGHTS_DIR
        .get_or_init(|| {
            std::env::var("MIXER_WEIGHTS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("weights/mixer"))
        })
        .clone()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Dense matrix-vector multiply: out = W * x + b
fn matvec_add_bias(out: &mut [f32], w: &[Vec<f32>], x: &[f32], b: &[f32]) {
    for i in 0..out.len() {
        let mut sum = b[i];
        for j in 0..x.len() {
            sum += w[i][j] * x[j];
        }
        out[i] = sum;
    }
}

/// Gated MLP Mixer.
///
/// Combines M model logit vectors into a single 256-dimensional logit
/// output using a context-dependent gating mechanism.
pub struct GatedMlpMixer {
    pub(self) num_models: usize,
    pub(self) hidden_dim: usize,

    /// W1: (hidden_dim × num_models)
    pub(self) w1: Vec<Vec<f32>>,
    /// b1: (hidden_dim,)
    pub(self) b1: Vec<f32>,

    /// Wg: (hidden_dim × num_models)
    pub(self) wg: Vec<Vec<f32>>,
    /// bg: (hidden_dim,)
    pub(self) bg: Vec<f32>,

    /// W2: (vocab_size × hidden_dim)
    pub(self) w2: Vec<Vec<f32>>,
    /// b2: (vocab_size,)
    pub(self) b2: Vec<f32>,

    /// Base learning rate for online SGD.
    pub(self) base_learning_rate: f32,
    /// Current learning rate (may be spiked during drift).
    pub(self) current_learning_rate: f32,
    /// Factor by which LR is spiked during drift.
    pub(self) drift_spike_factor: f32,
    /// Steps over which LR decays back to base after drift.
    pub(self) drift_decay_steps: usize,
    /// Counter for LR decay.
    pub(self) lr_decay_counter: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mixer_creation() {
        let mixer = GatedMlpMixer::new(12);
        assert_eq!(mixer.num_models(), 12);
        assert_eq!(mixer.hidden_dim(), DEFAULT_HIDDEN_DIM);
    }

    #[test]
    fn test_mixer_forward() {
        let mixer = GatedMlpMixer::new(12);
        let model_logits = vec![0.0f32; 12];
        let out = mixer.forward(&model_logits);
        assert_eq!(out.len(), VOCAB_SIZE);
        for &v in &out {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_mixer_forward_probs() {
        let mixer = GatedMlpMixer::new(12);
        let model_logits = vec![0.5f32; 12];
        let probs = mixer.forward_probs(&model_logits);
        assert_eq!(probs.len(), VOCAB_SIZE);

        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);

        for &p in &probs {
            assert!(p >= 0.0 && p <= 1.0);
        }
    }

    #[test]
    fn test_mixer_backprop_update() {
        let mut mixer = GatedMlpMixer::new(12);
        let model_logits = vec![0.1f32; 12];

        let loss = mixer.backprop_update(&model_logits, b'a');
        assert!(loss.is_finite());
        assert!(loss >= 0.0);
    }

    #[test]
    fn test_mixer_learning_rate_decay() {
        let mut mixer = GatedMlpMixer::with_params(12, 64, 256, 1e-3, 5.0, 10);

        mixer.spike_learning_rate(Some(5.0), Some(10));
        assert!((mixer.get_learning_rate() - 5e-3).abs() < 1e-6);

        let model_logits = vec![0.1f32; 12];
        for _ in 0..10 {
            mixer.backprop_update(&model_logits, b'a');
        }

        assert!(mixer.get_learning_rate() < 5e-3);
    }

    #[test]
    fn test_mixer_single_logit() {
        let mixer = GatedMlpMixer::new(12);
        let model_logits = vec![0.0f32; 12];
        let logit_a = mixer.forward_single_logit(&model_logits, b'a');
        let logit_b = mixer.forward_single_logit(&model_logits, b'b');
        assert!(logit_a.is_finite());
        assert!(logit_b.is_finite());
    }

    #[test]
    fn test_mixer_multiple_updates() {
        let mut mixer = GatedMlpMixer::new(12);
        let model_logits = vec![0.2f32; 12];

        let mut losses = Vec::new();
        for &byte in b"hello world" {
            let loss = mixer.backprop_update(&model_logits, byte);
            losses.push(loss);
        }

        for &loss in &losses {
            assert!(loss.is_finite());
            assert!(loss >= 0.0);
        }
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(10.0) > 0.99);
        assert!(sigmoid(-10.0) < 0.01);
    }

    #[test]
    fn test_silu() {
        assert!((silu(0.0)).abs() < 1e-6);
        assert!(silu(1.0) > 0.0);
        assert!(silu(-1.0) < 0.0);
    }
}

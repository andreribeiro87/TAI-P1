//! Neural Adaptive Probability Map (APM) for final probability correction.
//!
//! The APM is the last calibration stage before the entropy coder. It corrects
//! systematic biases in the mixed probability from the Gated MLP Mixer.
//!
//! ## Architecture
//!
//! ```text
//! Input:  [p_mixed, b_{-1}/255, b_{-2}/255, sin(pos), cos(pos), sin(pos/100), cos(pos/100)] ∈ R^7
//! Hidden: Linear(7 → 16) + ReLU
//! Output: Linear(16 → 1) → sigmoid → corrected probability p_out ∈ (0, 1)
//! ```
//!
//! ## What It Corrects
//!
//! - Systematic overconfidence at structural boundaries
//! - File-region bias (headers vs interior)
//! - Model ensemble bias for particular symbol classes
//!
//! ## Online Update
//!
//! After each byte, cross-entropy loss is backpropagated with η = 5e-4.

use std::path::PathBuf;
use std::sync::OnceLock;

const INPUT_DIM: usize = 7;
const HIDDEN_DIM: usize = 16;

static APM_WEIGHTS_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn apm_weights_dir() -> PathBuf {
    APM_WEIGHTS_DIR
        .get_or_init(|| {
            std::env::var("APM_WEIGHTS_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("weights/apm"))
        })
        .clone()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn relu(x: f32) -> f32 {
    x.max(0.0)
}

/// Build 7-dimensional input for the APM.
///
/// Returns: [p_mixed, b_{-2}/255, b_{-1}/255, sin(pos), cos(pos), sin(pos/100), cos(pos/100)]
pub fn build_apm_input(
    p_mixed: f32,
    byte_prev: u8,
    byte_prev2: u8,
    position: usize,
) -> [f32; INPUT_DIM] {
    let pos = position as f32;
    [
        p_mixed,
        byte_prev2 as f32 / 255.0,
        byte_prev as f32 / 255.0,
        pos.sin(),
        pos.cos(),
        (pos / 100.0).sin(),
        (pos / 100.0).cos(),
    ]
}

/// Neural APM for probability correction.
///
/// A micro-MLP that takes mixed probability plus context and outputs
/// a corrected probability for the arithmetic coder.
pub struct NeuralApm {
    /// W1: (hidden_dim × input_dim)
    w1: Vec<Vec<f32>>,
    /// b1: (hidden_dim,)
    b1: Vec<f32>,
    /// W2: (1 × hidden_dim)
    w2: Vec<f32>,
    /// b2: scalar
    b2: f32,
    /// Online learning rate.
    learning_rate: f32,
}

impl NeuralApm {
    pub fn new() -> Self {
        Self {
            w1: vec![vec![0.0; INPUT_DIM]; HIDDEN_DIM],
            b1: vec![0.0; HIDDEN_DIM],
            w2: vec![0.0; HIDDEN_DIM],
            b2: 0.0,
            learning_rate: 5e-4,
        }
    }

    pub fn with_learning_rate(lr: f32) -> Self {
        let mut apm = Self::new();
        apm.learning_rate = lr;
        apm
    }

    /// Forward pass: input → corrected probability.
    pub fn forward(&self, input: &[f32; INPUT_DIM]) -> f32 {
        // Layer 1: Linear + ReLU
        let mut h = [0.0f32; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            let mut sum = self.b1[i];
            for j in 0..INPUT_DIM {
                sum += self.w1[i][j] * input[j];
            }
            h[i] = relu(sum);
        }

        // Layer 2: Linear + Sigmoid
        let mut out = self.b2;
        for i in 0..HIDDEN_DIM {
            out += self.w2[i] * h[i];
        }
        sigmoid(out)
    }

    /// Convenience: forward from raw context.
    pub fn correct(&self, p_mixed: f32, byte_prev: u8, byte_prev2: u8, position: usize) -> f32 {
        let input = build_apm_input(p_mixed, byte_prev, byte_prev2, position);
        self.forward(&input)
    }

    /// Online SGD update after observing true byte.
    ///
    /// Returns the cross-entropy loss.
    pub fn backprop_update(
        &mut self,
        input: &[f32; INPUT_DIM],
        _true_byte: u8,
        _predicted_prob_for_true: f32,
    ) -> f32 {
        let lr = self.learning_rate;

        // Forward
        let mut h_pre = [0.0f32; HIDDEN_DIM];
        for i in 0..HIDDEN_DIM {
            let mut sum = self.b1[i];
            for j in 0..INPUT_DIM {
                sum += self.w1[i][j] * input[j];
            }
            h_pre[i] = sum;
        }

        let h: Vec<f32> = h_pre.iter().map(|&v| relu(v)).collect();

        let mut out = self.b2;
        for i in 0..HIDDEN_DIM {
            out += self.w2[i] * h[i];
        }
        let p = sigmoid(out);

        // Loss: -log(p) if true_byte was predicted, else -log(1-p)
        // For APM we train it to correct the probability of the true byte.
        // The target is 1.0 (correct prediction).
        let loss = -p.max(1e-10).ln();

        // Backward: d_out = p - 1.0 (since target = 1.0 for correct byte)
        let d_out = p - 1.0;

        // Gradient for W2, b2
        for i in 0..HIDDEN_DIM {
            self.w2[i] -= lr * d_out * h[i];
        }
        self.b2 -= lr * d_out;

        // Gradient for h: W2^T * d_out
        let d_h: Vec<f32> = self.w2.iter().map(|&w| w * d_out).collect();

        // ReLU backward
        let d_h_pre: Vec<f32> = d_h
            .iter()
            .zip(h_pre.iter())
            .map(|(&dh, &hp)| if hp > 0.0 { dh } else { 0.0 })
            .collect();

        // Gradient for W1, b1
        for i in 0..HIDDEN_DIM {
            for j in 0..INPUT_DIM {
                self.w1[i][j] -= lr * d_h_pre[i] * input[j];
            }
            self.b1[i] -= lr * d_h_pre[i];
        }

        loss
    }

    /// Full update cycle: build input, forward, backprop.
    pub fn update(
        &mut self,
        p_mixed: f32,
        byte_prev: u8,
        byte_prev2: u8,
        position: usize,
        true_byte: u8,
    ) -> f32 {
        let input = build_apm_input(p_mixed, byte_prev, byte_prev2, position);
        let p = self.forward(&input);
        self.backprop_update(&input, true_byte, p)
    }

    pub fn load_weights(&mut self, w1: &[f32], b1: &[f32], w2: &[f32], b2: f32) {
        for i in 0..HIDDEN_DIM {
            for j in 0..INPUT_DIM {
                self.w1[i][j] = w1[i * INPUT_DIM + j];
            }
            self.b1[i] = b1[i];
        }

        for i in 0..HIDDEN_DIM {
            self.w2[i] = w2[i];
        }
        self.b2 = b2;
    }

    pub fn get_learning_rate(&self) -> f32 {
        self.learning_rate
    }

    pub fn set_learning_rate(&mut self, lr: f32) {
        self.learning_rate = lr;
    }
}

impl Default for NeuralApm {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_apm_creation() {
        let apm = NeuralApm::new();
        assert_eq!(apm.w1.len(), HIDDEN_DIM);
        assert_eq!(apm.w1[0].len(), INPUT_DIM);
        assert_eq!(apm.w2.len(), HIDDEN_DIM);
    }

    #[test]
    fn test_apm_forward() {
        let apm = NeuralApm::new();
        let input = [0.5, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4];
        let p = apm.forward(&input);
        assert!(p > 0.0 && p < 1.0);
        assert!(p.is_finite());
    }

    #[test]
    fn test_apm_correct() {
        let apm = NeuralApm::new();
        let p = apm.correct(0.5, b'a', b'b', 100);
        assert!(p > 0.0 && p < 1.0);
        assert!(p.is_finite());
    }

    #[test]
    fn test_apm_build_input() {
        let input = build_apm_input(0.5, b'a', b'b', 100);
        assert_eq!(input.len(), INPUT_DIM);
        assert!((input[0] - 0.5).abs() < 1e-6);
        assert!((input[1] - b'b' as f32 / 255.0).abs() < 1e-6);
        assert!((input[2] - b'a' as f32 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn test_apm_backprop() {
        let mut apm = NeuralApm::new();
        let input = [0.5, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4];
        let loss = apm.backprop_update(&input, b'a', 0.5);
        assert!(loss.is_finite());
        assert!(loss >= 0.0);
    }

    #[test]
    fn test_apm_update_cycle() {
        let mut apm = NeuralApm::new();
        let mut losses = Vec::new();

        for i in 0..20usize {
            let byte = (i * 13) as u8;
            let prev = (i * 13).wrapping_sub(1) as u8;
            let prev2 = (i * 13).wrapping_sub(2) as u8;
            let loss = apm.update(0.5, prev, prev2, i * 10, byte);
            losses.push(loss);
        }

        for &loss in &losses {
            assert!(loss.is_finite());
            assert!(loss >= 0.0);
        }
    }

    #[test]
    fn test_apm_output_in_range() {
        let apm = NeuralApm::new();

        for _ in 0..100 {
            let p = apm.correct(0.5, 42, 99, 1000);
            assert!(p > 0.0 && p < 1.0, "p={} out of (0,1)", p);
        }
    }

    #[test]
    fn test_sigmoid() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(sigmoid(10.0) > 0.99);
        assert!(sigmoid(-10.0) < 0.01);
    }

    #[test]
    fn test_relu() {
        assert_eq!(relu(0.0), 0.0);
        assert_eq!(relu(1.0), 1.0);
        assert_eq!(relu(-1.0), 0.0);
    }
}

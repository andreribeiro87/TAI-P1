use super::{matvec_add_bias, sigmoid, silu, GatedMlpMixer, VOCAB_SIZE};

impl GatedMlpMixer {
    pub fn new(num_models: usize) -> Self {
        Self::with_params(num_models, super::DEFAULT_HIDDEN_DIM, VOCAB_SIZE, 1e-3, 5.0, 1024)
    }

    pub fn with_params(
        num_models: usize,
        hidden_dim: usize,
        vocab_size: usize,
        base_lr: f32,
        drift_spike_factor: f32,
        drift_decay_steps: usize,
    ) -> Self {
        Self {
            num_models,
            hidden_dim,
            w1: vec![vec![0.0; num_models]; hidden_dim],
            b1: vec![0.0; hidden_dim],
            wg: vec![vec![0.0; num_models]; hidden_dim],
            bg: vec![0.0; hidden_dim],
            w2: vec![vec![0.0; hidden_dim]; vocab_size],
            b2: vec![0.0; vocab_size],
            base_learning_rate: base_lr,
            current_learning_rate: base_lr,
            drift_spike_factor,
            drift_decay_steps,
            lr_decay_counter: 0,
        }
    }

    /// Forward pass: model_logits → mixed logits over 256 symbols.
    ///
    /// `model_logits`: length M input vector of logit-stretched probabilities.
    /// Returns: 256-dimensional logit vector.
    pub fn forward(&self, model_logits: &[f32]) -> [f32; VOCAB_SIZE] {
        assert_eq!(model_logits.len(), self.num_models);

        let mut h1 = vec![0.0f32; self.hidden_dim];
        matvec_add_bias(&mut h1, &self.w1, model_logits, &self.b1);
        for v in h1.iter_mut() {
            *v = silu(*v);
        }

        let mut gate = vec![0.0f32; self.hidden_dim];
        matvec_add_bias(&mut gate, &self.wg, model_logits, &self.bg);
        for v in gate.iter_mut() {
            *v = sigmoid(*v);
        }

        let gated: Vec<f32> = h1.iter().zip(gate.iter()).map(|(&h, &g)| h * g).collect();

        let mut out = [0.0f32; VOCAB_SIZE];
        matvec_add_bias(&mut out, &self.w2, &gated, &self.b2);

        out
    }

    /// Forward pass returning probability distribution.
    pub fn forward_probs(&self, model_logits: &[f32]) -> [f32; VOCAB_SIZE] {
        let logits = self.forward(model_logits);

        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = [0.0f32; VOCAB_SIZE];
        let mut sum = 0.0f32;
        for i in 0..VOCAB_SIZE {
            probs[i] = (logits[i] - max_logit).exp();
            sum += probs[i];
        }
        for p in probs.iter_mut() {
            *p /= sum;
        }
        probs
    }

    /// Get logit for a single target byte.
    pub fn forward_single_logit(&self, model_logits: &[f32], target_byte: u8) -> f32 {
        let logits = self.forward(model_logits);
        logits[target_byte as usize]
    }

    /// Online SGD update after observing true byte.
    ///
    /// Computes cross-entropy loss and backpropagates through the mixer.
    pub fn backprop_update(&mut self, model_logits: &[f32], true_byte: u8) -> f32 {
        let hidden_dim = self.hidden_dim;
        let lr = self.current_learning_rate;

        // Forward pass (reuse intermediate values)
        let mut h1_pre = vec![0.0f32; hidden_dim];
        matvec_add_bias(&mut h1_pre, &self.w1, model_logits, &self.b1);
        let h1: Vec<f32> = h1_pre.iter().map(|&v| silu(v)).collect();

        let mut gate_pre = vec![0.0f32; hidden_dim];
        matvec_add_bias(&mut gate_pre, &self.wg, model_logits, &self.bg);
        let gate: Vec<f32> = gate_pre.iter().map(|&v| sigmoid(v)).collect();

        let gated: Vec<f32> = h1.iter().zip(gate.iter()).map(|(&h, &g)| h * g).collect();

        let mut out_logits = [0.0f32; VOCAB_SIZE];
        matvec_add_bias(&mut out_logits, &self.w2, &gated, &self.b2);

        // Softmax
        let max_logit = out_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = [0.0f32; VOCAB_SIZE];
        let mut sum = 0.0f32;
        for i in 0..VOCAB_SIZE {
            probs[i] = (out_logits[i] - max_logit).exp();
            sum += probs[i];
        }
        for p in probs.iter_mut() {
            *p /= sum;
        }

        // Loss: -log p[true_byte]
        let loss = -probs[true_byte as usize].max(1e-10).ln();

        // Backward: d_out = probs - one_hot(true_byte)
        let mut d_out = probs;
        d_out[true_byte as usize] -= 1.0;

        // Gradient for gated: W2^T * d_out
        let mut d_gated = vec![0.0f32; hidden_dim];
        for j in 0..hidden_dim {
            for i in 0..VOCAB_SIZE {
                d_gated[j] += self.w2[i][j] * d_out[i];
            }
        }

        // Gradient for W2, b2: d_out * gated^T
        for i in 0..VOCAB_SIZE {
            for j in 0..hidden_dim {
                self.w2[i][j] -= lr * d_out[i] * gated[j];
            }
            self.b2[i] -= lr * d_out[i];
        }

        // Split into d_h1 and d_gate
        let d_h1: Vec<f32> = d_gated
            .iter()
            .zip(gate.iter())
            .map(|(&dg, &g)| dg * g)
            .collect();
        let d_gate: Vec<f32> = d_gated
            .iter()
            .zip(h1.iter())
            .map(|(&dg, &h)| dg * h)
            .collect();

        // SiLU backward: d_silu(x) = silu(x) + x * sigmoid(x) * (1 - sigmoid(x))
        let d_h1_pre: Vec<f32> = d_h1
            .iter()
            .zip(h1_pre.iter())
            .map(|(&dh, &x)| {
                let s = sigmoid(x);
                dh * (s + x * s * (1.0 - s))
            })
            .collect();

        // Sigmoid backward: d_sigmoid(x) = sigmoid(x) * (1 - sigmoid(x))
        let d_gate_pre: Vec<f32> = d_gate
            .iter()
            .zip(gate_pre.iter())
            .map(|(&dg, &x)| {
                let s = sigmoid(x);
                dg * s * (1.0 - s)
            })
            .collect();

        // Gradient for W1, b1
        for i in 0..hidden_dim {
            for j in 0..self.num_models {
                self.w1[i][j] -= lr * d_h1_pre[i] * model_logits[j];
            }
            self.b1[i] -= lr * d_h1_pre[i];
        }

        // Gradient for Wg, bg
        for i in 0..hidden_dim {
            for j in 0..self.num_models {
                self.wg[i][j] -= lr * d_gate_pre[i] * model_logits[j];
            }
            self.bg[i] -= lr * d_gate_pre[i];
        }

        self.decay_learning_rate();

        loss
    }

    /// Spike learning rate for drift adaptation.
    pub fn spike_learning_rate(&mut self, factor: Option<f32>, steps: Option<usize>) {
        let f = factor.unwrap_or(self.drift_spike_factor);
        let s = steps.unwrap_or(self.drift_decay_steps);
        self.current_learning_rate = self.base_learning_rate * f;
        self.lr_decay_counter = s;
    }

    fn decay_learning_rate(&mut self) {
        if self.lr_decay_counter > 0 {
            self.lr_decay_counter -= 1;
            let progress = 1.0 - (self.lr_decay_counter as f32 / self.drift_decay_steps as f32);
            let boosted_lr = self.base_learning_rate * self.drift_spike_factor;
            self.current_learning_rate =
                boosted_lr * (1.0 - progress) + self.base_learning_rate * progress;
        } else {
            self.current_learning_rate = self.base_learning_rate;
        }
    }

    pub fn get_learning_rate(&self) -> f32 {
        self.current_learning_rate
    }

    pub fn reset_drift_state(&mut self) {
        self.lr_decay_counter = 0;
        self.current_learning_rate = self.base_learning_rate;
    }

    pub fn num_models(&self) -> usize {
        self.num_models
    }

    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    /// Load weights from flat f32 arrays.
    pub fn load_weights(
        &mut self,
        w1: &[f32],
        b1: &[f32],
        wg: &[f32],
        bg: &[f32],
        w2: &[f32],
        b2: &[f32],
    ) {
        let nm = self.num_models;
        let hd = self.hidden_dim;
        let vs = VOCAB_SIZE;

        for i in 0..hd {
            for j in 0..nm {
                self.w1[i][j] = w1[i * nm + j];
            }
            self.b1[i] = b1[i];
        }

        for i in 0..hd {
            for j in 0..nm {
                self.wg[i][j] = wg[i * nm + j];
            }
            self.bg[i] = bg[i];
        }

        for i in 0..vs {
            for j in 0..hd {
                self.w2[i][j] = w2[i * hd + j];
            }
            self.b2[i] = b2[i];
        }
    }
}

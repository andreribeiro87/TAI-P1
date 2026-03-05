//! LSTM probability model for arithmetic coding.
//!
//! Implements a single-layer Long Short-Term Memory network trained
//! **online** (one gradient step per symbol) and used directly as a
//! probability model for the arithmetic coder.  Every parameter is a
//! plain `f32`; no external ML library is used.
//!
//! ## Architecture
//!
//! ```text
//!  prev_byte (one-hot, 256-d)
//!         │
//!         ▼
//!  ┌─────────────────────────────────────────────┐
//!  │  LSTM cell  (hidden size H = 64)            │
//!  │                                             │
//!  │  gates = Wx·x + Wh·h + b     (4H pre-acts) │
//!  │  i = σ(gates[0:H])           input gate    │
//!  │  f = σ(gates[H:2H])          forget gate   │
//!  │  g = tanh(gates[2H:3H])      cell gate     │
//!  │  o = σ(gates[3H:4H])         output gate   │
//!  │  c' = f⊙c + i⊙g                            │
//!  │  h' = o⊙tanh(c')                           │
//!  └──────────────────┬──────────────────────────┘
//!                     │ h'
//!                     ▼
//!           Wout·h' + bout   →  softmax  →  P(symbol)
//! ```
//!
//! ## Online training
//!
//! After each symbol is arithmetically coded/decoded, [`Model::update`] is
//! called with the true symbol.  A single backward pass computes gradients
//! via automatic differentiation (chain rule), then an **Adam** step
//! adjusts the parameters.  Both encoder and decoder call the same
//! sequence of operations on the same symbols, keeping their states in
//! perfect sync.
//!
//! ## Single-step backprop
//!
//! BPTT through time is not used.  The previous hidden state `h` and cell
//! state `c` are treated as constants during the gradient computation.
//! This is the standard approach for online compression models and avoids
//! storing long backprop graphs.
//!
//! ## Memory layout
//!
//! | Structure            | Size (N = 256 active bytes)   |
//! |----------------------|-------------------------------|
//! | Wx transposed        | 256 × 256 × 4 B = **256 KB**  |
//! | Wh (recurrent)       | 256 × 64 × 4 B = **64 KB**   |
//! | Wout                 | 257 × 64 × 4 B = **65 KB**   |
//! | Biases               | (256 + 257) × 4 B ≈ 2 KB     |
//! | Adam moments (×2×5)  | 2 × 5 × (above) ≈ **772 KB** |
//! | State + cache        | 10 × 64 × 4 B ≈ **3 KB**     |
//! | Gradient buffers     | (256 + 257) × 64 × 4 B ≈ **130 KB** |
//! | **Total**            | ≈ **1.3 MB**                  |
//!
//! ## Credit
//!
//! Range-coding stage: `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.
//! LSTM: Hochreiter & Schmidhuber (1997).
//! Adam optimiser: Kingma & Ba (2014).

use std::ops::Range;

use arithmetic_coding::Model;

use super::{ALPHABET_SIZE, NUM_SLOTS};

// ── Hyper-parameters ──────────────────────────────────────────────────────────

/// LSTM hidden dimension.
///
/// Kept small (16) so that per-symbol work is bounded:
/// forward + backward together cost O(4H² + N×H) ≈ 5 000 FLOPs, making the
/// model viable for files in the MB range.
pub const H: usize = 16;

/// Number of LSTM gates × hidden size (4 gates: i, f, g, o).
const GATES: usize = 4 * H;

/// Input dimension: one-hot over raw byte values.
///
/// The LSTM input representation is decoupled from the active-byte alphabet,
/// so the recurrent weights (`wx`, `wh`) have a fixed size regardless of
/// which bytes appear in the file being compressed.
const INPUT_DIM: usize = ALPHABET_SIZE;

/// Total elements in the transposed input weight matrix `wx_t`.
///
/// `wx_t` is stored as `[INPUT_DIM, GATES]` (one row per input byte) so
/// that the one-hot matrix–vector product reduces to a single row copy.
const WX_T_SIZE: usize = INPUT_DIM * GATES;

/// Total elements in the recurrent weight matrix `wh` (row-major).
const WH_SIZE: usize = GATES * H;

/// Adam learning rate.
const LR: f32 = 0.005;

/// Adam first-moment decay coefficient.
const BETA1: f32 = 0.9;

/// Adam second-moment decay coefficient.
const BETA2: f32 = 0.999;

/// Adam numerical stability constant.
const ADAM_EPS: f32 = 1e-8;

/// Maximum L2 norm for `d_gates` before gradient clipping is applied.
const GRAD_CLIP_NORM: f32 = 1.0;

/// Number of symbols between consecutive Adam update steps.
///
/// Gradients are accumulated across `UPDATE_EVERY` symbols then divided by
/// `UPDATE_EVERY` before the Adam step.  Both encoder and decoder apply this
/// rule identically (using the same symbol sequence), so their weight vectors
/// remain in perfect sync.  A value of 8 reduces Adam overhead to ≈ 1/8 of
/// what it would be with per-symbol updates.
const UPDATE_EVERY: usize = 8;

/// Strength of uniform blending applied to LSTM output probabilities.
///
/// After softmax the output is blended toward the uniform distribution to
/// ensure every slot receives a strictly positive probability:
/// `p' = (1 − α) × p_lstm + α / num_slots`.
const LAPLACE_ALPHA: f32 = 0.005;

/// Denominator cap shared with all models.
pub const MAX_DENOM: u32 = 1 << 14;

// ── Active-alphabet helpers ──────────────────────────────────────────────────

/// Returns a `[bool; ALPHABET_SIZE]` presence mask; `mask[b]` is `true` iff byte `b`
/// appears at least once in `data`.
pub fn active_mask_from_data(data: &[u8]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for &b in data {
        mask[b as usize] = true;
    }
    mask
}

/// Encodes an active-byte mask as a `[u32; ALPHABET_SIZE]` header table.
pub fn mask_to_freq(mask: &[bool; ALPHABET_SIZE]) -> [u32; ALPHABET_SIZE] {
    let mut freq = [0u32; ALPHABET_SIZE];
    for (i, &active) in mask.iter().enumerate() {
        freq[i] = active as u32;
    }
    freq
}

/// Reconstructs an active-byte mask from a header frequency table.
pub fn freq_to_mask(freq: &[u32; ALPHABET_SIZE]) -> [bool; ALPHABET_SIZE] {
    let mut mask = [false; ALPHABET_SIZE];
    for (i, &f) in freq.iter().enumerate() {
        mask[i] = f != 0;
    }
    mask
}

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Logistic sigmoid, numerically stable for large negative inputs.
#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Deterministic LCG for weight initialisation.
///
/// Uses the same multiplier as the PCG family.  Both the encoder and the
/// decoder call `new_with_active` with the same seed, producing identical
/// initial weights and therefore a guaranteed-synchronised starting state.
#[inline]
fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = (*state >> 33) as u32;
    (bits as f32) * (2.0 / (1u64 << 32) as f32) - 1.0 // uniform in [-1, 1)
}

// ── LSTM model ───────────────────────────────────────────────────────────────

/// Single-layer LSTM probability model with online Adam training.
///
/// Both the encoder and decoder construct identical models via
/// [`LstmModel::new_with_active`] then call [`Model::update`] after every
/// symbol, keeping their parameter and state vectors in perfect lockstep.
///
/// The LSTM input is always the raw preceding byte value as a 256-d one-hot
/// vector (decoupled from the active-byte alphabet), while the output layer
/// maps the hidden state to `num_slots` (active bytes + EOF sentinel).
pub struct LstmModel {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` = inactive.
    byte_to_slot: [u16; ALPHABET_SIZE],
    /// Maps slot index → raw byte value (length = `num_slots − 1`).
    slot_to_byte: Vec<u8>,

    // ── LSTM weights ──────────────────────────────────────────────────────────
    //
    // wx_t  stored as [INPUT_DIM, GATES] row-major.
    // For one-hot input x at index k, the gate pre-activations from Wx are
    // simply row k: `wx_t[k * GATES .. (k+1) * GATES]`.  This avoids the
    // full matrix–vector product (O(INPUT_DIM × GATES)) and replaces it with
    // a single row copy (O(GATES)).
    //
    // wh stored as [GATES, H] row-major.  Gate pre-activation from Wh:
    // `(wh @ h)[k] = Σ_j wh[k*H + j] * h[j]`.
    /// Input weight matrix, transposed for cache-friendly one-hot access.
    wx_t: Vec<f32>,
    /// Recurrent weight matrix `[GATES, H]`.
    wh: Vec<f32>,
    /// Gate bias vector (length `GATES`).
    b: Vec<f32>,
    /// Output weight matrix `[num_slots, H]`.
    wout: Vec<f32>,
    /// Output bias vector (length `num_slots`).
    bout: Vec<f32>,

    // ── Adam first moments (m) ────────────────────────────────────────────────
    m_wx_t: Vec<f32>,
    m_wh: Vec<f32>,
    m_b: Vec<f32>,
    m_wout: Vec<f32>,
    m_bout: Vec<f32>,

    // ── Adam second moments (v) ───────────────────────────────────────────────
    v_wx_t: Vec<f32>,
    v_wh: Vec<f32>,
    v_b: Vec<f32>,
    v_wout: Vec<f32>,
    v_bout: Vec<f32>,

    /// Running product β₁ᵗ for Adam bias correction (starts at 1.0).
    beta1_t: f32,
    /// Running product β₂ᵗ for Adam bias correction (starts at 1.0).
    beta2_t: f32,

    // ── Recurrent state ───────────────────────────────────────────────────────
    /// Hidden state `h` from the previous step (length `H`).
    h: Vec<f32>,
    /// Cell state `c` from the previous step (length `H`).
    c: Vec<f32>,
    /// Byte value fed as input to the LSTM at the current step.
    prev_byte: u8,

    // ── Forward-pass cache (kept for single-step backprop) ────────────────────
    /// Input index used in the last forward pass.
    cx_idx: usize,
    /// Hidden state at the start of the last forward pass.
    ch_prev: Vec<f32>,
    /// Cell state at the start of the last forward pass.
    cc_prev: Vec<f32>,
    /// Input gate activations `i`.
    ci: Vec<f32>,
    /// Forget gate activations `f`.
    cf: Vec<f32>,
    /// Cell gate activations `g = tanh(...)`.
    cg: Vec<f32>,
    /// Output gate activations `o`.
    co: Vec<f32>,
    /// Updated cell state `c'`.
    cc_new: Vec<f32>,
    /// Updated hidden state `h'`.
    ch_new: Vec<f32>,
    /// Smoothed output probabilities (post-softmax + Laplace blend).
    c_probs: Vec<f32>,

    // ── Gradient accumulation buffers (reset every UPDATE_EVERY steps) ────────
    /// Accumulated gradient of loss w.r.t. `wx_t` row for `cx_idx`.
    /// Shape: `[GATES]`; all other rows are zero so only this row is stored.
    grad_wx_t_row: Vec<f32>,
    /// Index of the `wx_t` row being accumulated (matches `cx_idx` at
    /// accumulation start).
    grad_wx_t_idx: usize,
    /// Accumulated gradient of loss w.r.t. `wh`, shape `[GATES, H]`.
    grad_wh: Vec<f32>,
    /// Accumulated gradient of loss w.r.t. `b`, shape `[GATES]`.
    grad_b: Vec<f32>,
    /// Accumulated gradient of loss w.r.t. `wout`, shape `[num_slots, H]`.
    grad_wout: Vec<f32>,
    /// Accumulated gradient of loss w.r.t. `bout`, shape `[num_slots]`.
    grad_bout: Vec<f32>,

    /// Number of symbols processed since the last Adam step.
    accum_count: usize,

    /// Cached cumulative distribution for the current step.
    cumul: Vec<u32>,
}

impl LstmModel {
    /// Constructs a model covering only the bytes flagged `true` in `active`
    /// plus the EOF sentinel.
    ///
    /// Both the compressor and decompressor must be constructed with the same
    /// mask so their parameter and state vectors evolve identically.  The
    /// weight initialisation uses a fixed LCG seed, guaranteeing that both
    /// sides start from the same weights without any side-channel.
    pub fn new_with_active(active: &[bool; ALPHABET_SIZE]) -> Self {
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::new();
        for (b, &is_active) in active.iter().enumerate() {
            if is_active {
                byte_to_slot[b] = slot_to_byte.len() as u16;
                slot_to_byte.push(b as u8);
            }
        }
        let num_slots = slot_to_byte.len() + 1;

        // Glorot / Xavier uniform initialisation: scale = sqrt(6 / (fan_in + fan_out))
        let mut rng: u64 = 0xCAFE_DEAD_BEEF_1337;
        let scale_wx = (6.0_f32 / (INPUT_DIM + GATES) as f32).sqrt();
        let scale_wh = (6.0_f32 / (H + GATES) as f32).sqrt();
        let scale_out = (6.0_f32 / (H + num_slots) as f32).sqrt();

        let wx_t: Vec<f32> = (0..WX_T_SIZE)
            .map(|_| lcg_f32(&mut rng) * scale_wx)
            .collect();
        let wh: Vec<f32> = (0..WH_SIZE).map(|_| lcg_f32(&mut rng) * scale_wh).collect();
        let b: Vec<f32> = vec![0.0; GATES];
        let wout: Vec<f32> = (0..num_slots * H)
            .map(|_| lcg_f32(&mut rng) * scale_out)
            .collect();
        let bout: Vec<f32> = vec![0.0; num_slots];

        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,

            wx_t,
            wh,
            b,
            wout,
            bout,

            m_wx_t: vec![0.0; WX_T_SIZE],
            m_wh: vec![0.0; WH_SIZE],
            m_b: vec![0.0; GATES],
            m_wout: vec![0.0; num_slots * H],
            m_bout: vec![0.0; num_slots],

            v_wx_t: vec![0.0; WX_T_SIZE],
            v_wh: vec![0.0; WH_SIZE],
            v_b: vec![0.0; GATES],
            v_wout: vec![0.0; num_slots * H],
            v_bout: vec![0.0; num_slots],

            beta1_t: 1.0,
            beta2_t: 1.0,

            h: vec![0.0; H],
            c: vec![0.0; H],
            prev_byte: 0,

            cx_idx: 0,
            ch_prev: vec![0.0; H],
            cc_prev: vec![0.0; H],
            ci: vec![0.0; H],
            cf: vec![0.0; H],
            cg: vec![0.0; H],
            co: vec![0.0; H],
            cc_new: vec![0.0; H],
            ch_new: vec![0.0; H],
            c_probs: vec![0.0; num_slots],

            grad_wx_t_row: vec![0.0; GATES],
            grad_wx_t_idx: 0,
            grad_wh: vec![0.0; WH_SIZE],
            grad_b: vec![0.0; GATES],
            grad_wout: vec![0.0; num_slots * H],
            grad_bout: vec![0.0; num_slots],

            accum_count: 0,

            cumul: vec![0; num_slots + 1],
        };
        model.forward_pass();
        model
    }

    /// Constructs a model covering all 256 byte values plus EOF.
    ///
    /// Intended for unit tests.  For compression / decompression use
    /// [`new_with_active`](Self::new_with_active).
    pub fn new() -> Self {
        Self::new_with_active(&[true; ALPHABET_SIZE])
    }

    // ── Forward pass ──────────────────────────────────────────────────────────

    /// Runs one LSTM forward step, caches all intermediate values, and
    /// rebuilds `cumul`.
    ///
    /// Input is `prev_byte` (already stored in `self`).
    /// After this call `cumul` is ready for `probability()`.
    fn forward_pass(&mut self) {
        let x_idx = self.prev_byte as usize;
        let ns = self.num_slots;

        self.cx_idx = x_idx;
        self.ch_prev.copy_from_slice(&self.h);
        self.cc_prev.copy_from_slice(&self.c);

        // Gate pre-activations: gates[k] = wx_t[x_idx, k] + Σ_j wh[k,j]·h[j] + b[k]
        //
        // The input is one-hot at x_idx, so wx_t contribution is one row copy.
        let mut gates = [0.0f32; GATES];
        let wx_row = x_idx * GATES;
        for k in 0..GATES {
            // Include bias and the input-weight contribution in one pass.
            gates[k] = self.wx_t[wx_row + k] + self.b[k];
        }
        // Add recurrent contribution: wh @ h.
        for k in 0..GATES {
            let wh_row = k * H;
            let mut acc = 0.0f32;
            for j in 0..H {
                acc += self.wh[wh_row + j] * self.h[j];
            }
            gates[k] += acc;
        }

        // Gate activations: split into i / f / g / o, each of length H.
        for j in 0..H {
            self.ci[j] = sigmoid(gates[j]);
            self.cf[j] = sigmoid(gates[H + j]);
            self.cg[j] = gates[2 * H + j].tanh();
            self.co[j] = sigmoid(gates[3 * H + j]);
        }

        // State update.
        for j in 0..H {
            self.cc_new[j] = self.cf[j] * self.cc_prev[j] + self.ci[j] * self.cg[j];
            self.ch_new[j] = self.co[j] * self.cc_new[j].tanh();
        }

        // Output logits: logits[s] = Σ_j wout[s,j]·h'[j] + bout[s]
        let mut max_logit = f32::NEG_INFINITY;
        let mut logits = [0.0f32; NUM_SLOTS]; // stack-allocated; ns ≤ NUM_SLOTS
        for s in 0..ns {
            let wout_row = s * H;
            let mut v = self.bout[s];
            for j in 0..H {
                v += self.wout[wout_row + j] * self.ch_new[j];
            }
            logits[s] = v;
            if v > max_logit {
                max_logit = v;
            }
        }

        // Softmax with max subtraction for numerical stability.
        let mut sum_exp = 0.0f32;
        for s in 0..ns {
            self.c_probs[s] = (logits[s] - max_logit).exp();
            sum_exp += self.c_probs[s];
        }
        let inv_sum = 1.0 / sum_exp;
        for s in 0..ns {
            self.c_probs[s] *= inv_sum;
        }

        // Laplace smoothing: blend toward uniform 1/ns to ensure p > 0 everywhere.
        let uniform = 1.0 / ns as f32;
        let scale = 1.0 - LAPLACE_ALPHA;
        let add = LAPLACE_ALPHA * uniform;
        for s in 0..ns {
            self.c_probs[s] = self.c_probs[s] * scale + add;
        }

        // Build the integer cumulative distribution.
        // Each slot gets at least 1; the remainder (budget) is distributed
        // proportionally to the smoothed probabilities.
        let budget = (MAX_DENOM - ns as u32) as f32;
        self.cumul[0] = 0;
        for s in 0..ns {
            let count = 1 + (self.c_probs[s] * budget) as u32;
            self.cumul[s + 1] = self.cumul[s] + count;
        }

        // Trim any rounding excess so the denominator stays within MAX_DENOM.
        let mut excess = self.cumul[ns].saturating_sub(MAX_DENOM);
        if excess > 0 {
            for s in (0..ns).rev() {
                if excess == 0 {
                    break;
                }
                let slot_count = self.cumul[s + 1] - self.cumul[s];
                if slot_count > 1 {
                    let trim = excess.min(slot_count - 1);
                    for k in s + 1..=ns {
                        self.cumul[k] -= trim;
                    }
                    excess -= trim;
                }
            }
        }

        debug_assert!(
            self.cumul[ns] <= MAX_DENOM,
            "lstm: denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM,
        );
    }

    // ── Backward pass + gradient accumulation ────────────────────────────────

    /// Computes the cross-entropy gradient for one symbol and **accumulates**
    /// it into the gradient buffers.
    ///
    /// An Adam parameter update is applied only every [`UPDATE_EVERY`] calls.
    /// Both encoder and decoder count symbols identically, so their weight
    /// vectors remain in perfect sync.
    fn backward_and_update(&mut self, slot: usize) {
        let ns = self.num_slots;

        // Cross-entropy gradient: ∂L/∂logits[s] = c_probs[s] − δ(s, slot).
        let mut d_logits = [0.0f32; NUM_SLOTS];
        d_logits[..ns].copy_from_slice(&self.c_probs[..ns]);
        d_logits[slot] -= 1.0;

        // ∂L/∂h' and grad_wout accumulation.
        let mut d_h_new = [0.0f32; H];
        for s in 0..ns {
            let dl = d_logits[s];
            let wout_row = s * H;
            for j in 0..H {
                d_h_new[j] += dl * self.wout[wout_row + j];
                self.grad_wout[wout_row + j] += dl * self.ch_new[j];
            }
        }

        // Backprop through h' = o ⊙ tanh(c').
        let mut d_o = [0.0f32; H];
        let mut d_c_new = [0.0f32; H];
        for j in 0..H {
            let tanh_c = self.cc_new[j].tanh();
            d_o[j] = d_h_new[j] * tanh_c;
            d_c_new[j] = d_h_new[j] * self.co[j] * (1.0 - tanh_c * tanh_c);
        }

        // Backprop through c' = f ⊙ c_prev + i ⊙ g.
        let mut d_i = [0.0f32; H];
        let mut d_f = [0.0f32; H];
        let mut d_g = [0.0f32; H];
        for j in 0..H {
            d_f[j] = d_c_new[j] * self.cc_prev[j];
            d_i[j] = d_c_new[j] * self.cg[j];
            d_g[j] = d_c_new[j] * self.ci[j];
        }

        // Backprop through gate activations.
        let mut d_gates = [0.0f32; GATES];
        for j in 0..H {
            d_gates[j] = d_i[j] * self.ci[j] * (1.0 - self.ci[j]);
            d_gates[H + j] = d_f[j] * self.cf[j] * (1.0 - self.cf[j]);
            d_gates[2 * H + j] = d_g[j] * (1.0 - self.cg[j] * self.cg[j]);
            d_gates[3 * H + j] = d_o[j] * self.co[j] * (1.0 - self.co[j]);
        }

        // Gradient clipping by global L2 norm of d_gates.
        let gnorm_sq: f32 = d_gates.iter().map(|x| x * x).sum();
        if gnorm_sq > GRAD_CLIP_NORM * GRAD_CLIP_NORM {
            let inv_norm = GRAD_CLIP_NORM / gnorm_sq.sqrt();
            for g in d_gates.iter_mut() {
                *g *= inv_norm;
            }
        }

        // Accumulate into gradient buffers.
        //
        // wx_t: only the row for the first input in the accumulation window is
        // tracked.  For the gradient to be meaningful the input index is
        // recorded on the first accumulation step and kept for the update.
        if self.accum_count == 0 {
            self.grad_wx_t_idx = self.cx_idx;
            for k in 0..GATES {
                self.grad_wx_t_row[k] = d_gates[k];
            }
        } else if self.cx_idx == self.grad_wx_t_idx {
            for k in 0..GATES {
                self.grad_wx_t_row[k] += d_gates[k];
            }
        }
        // else: a different input byte — wx_t gradient for this step is dropped
        // (acceptable sparsification; only same-context steps are merged).

        for k in 0..GATES {
            let dg = d_gates[k];
            let base = k * H;
            for j in 0..H {
                self.grad_wh[base + j] += dg * self.ch_prev[j];
            }
            self.grad_b[k] += dg;
        }

        for s in 0..ns {
            self.grad_bout[s] += d_logits[s];
        }

        self.accum_count += 1;

        // ── Adam step every UPDATE_EVERY symbols ─────────────────────────────
        if self.accum_count < UPDATE_EVERY {
            return;
        }

        let n_inv = 1.0 / UPDATE_EVERY as f32;

        self.beta1_t *= BETA1;
        self.beta2_t *= BETA2;
        let lr_t = LR * (1.0 - self.beta2_t).sqrt() / (1.0 - self.beta1_t);

        // wx_t — sparse: only the accumulated row.
        {
            let base = self.grad_wx_t_idx * GATES;
            for k in 0..GATES {
                let g = self.grad_wx_t_row[k] * n_inv;
                let i = base + k;
                let m = BETA1 * self.m_wx_t[i] + (1.0 - BETA1) * g;
                let v = BETA2 * self.v_wx_t[i] + (1.0 - BETA2) * g * g;
                self.m_wx_t[i] = m;
                self.v_wx_t[i] = v;
                self.wx_t[i] -= lr_t * m / (v.sqrt() + ADAM_EPS);
                self.grad_wx_t_row[k] = 0.0;
            }
        }

        // wh — dense.
        for i in 0..WH_SIZE {
            let g = self.grad_wh[i] * n_inv;
            let m = BETA1 * self.m_wh[i] + (1.0 - BETA1) * g;
            let v = BETA2 * self.v_wh[i] + (1.0 - BETA2) * g * g;
            self.m_wh[i] = m;
            self.v_wh[i] = v;
            self.wh[i] -= lr_t * m / (v.sqrt() + ADAM_EPS);
            self.grad_wh[i] = 0.0;
        }

        // b — gate biases.
        for k in 0..GATES {
            let g = self.grad_b[k] * n_inv;
            let m = BETA1 * self.m_b[k] + (1.0 - BETA1) * g;
            let v = BETA2 * self.v_b[k] + (1.0 - BETA2) * g * g;
            self.m_b[k] = m;
            self.v_b[k] = v;
            self.b[k] -= lr_t * m / (v.sqrt() + ADAM_EPS);
            self.grad_b[k] = 0.0;
        }

        // wout — dense.
        for i in 0..ns * H {
            let g = self.grad_wout[i] * n_inv;
            let m = BETA1 * self.m_wout[i] + (1.0 - BETA1) * g;
            let v = BETA2 * self.v_wout[i] + (1.0 - BETA2) * g * g;
            self.m_wout[i] = m;
            self.v_wout[i] = v;
            self.wout[i] -= lr_t * m / (v.sqrt() + ADAM_EPS);
            self.grad_wout[i] = 0.0;
        }

        // bout — output biases.
        for s in 0..ns {
            let g = self.grad_bout[s] * n_inv;
            let m = BETA1 * self.m_bout[s] + (1.0 - BETA1) * g;
            let v = BETA2 * self.v_bout[s] + (1.0 - BETA2) * g * g;
            self.m_bout[s] = m;
            self.v_bout[s] = v;
            self.bout[s] -= lr_t * m / (v.sqrt() + ADAM_EPS);
            self.grad_bout[s] = 0.0;
        }

        self.accum_count = 0;
    }

    // ── Combined update step ──────────────────────────────────────────────────

    /// Runs backprop and Adam, commits the new LSTM state, then runs a
    /// forward pass for the next symbol.
    fn update_step(&mut self, symbol: Option<&u8>) {
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };

        self.backward_and_update(slot);

        // Commit the new LSTM state computed during the last forward pass.
        self.h.copy_from_slice(&self.ch_new);
        self.c.copy_from_slice(&self.cc_new);

        // Advance the input for the next step.
        self.prev_byte = symbol.copied().unwrap_or(0);

        // Forward pass to build `cumul` for the next symbol.
        self.forward_pass();
    }
}

impl Default for LstmModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for LstmModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let slot = match symbol {
            None => self.num_slots - 1,
            Some(&b) => self.byte_to_slot[b as usize] as usize,
        };
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let idx = self
            .cumul
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        if idx < self.num_slots - 1 {
            Some(self.slot_to_byte[idx])
        } else {
            None
        }
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn update(&mut self, symbol: Option<&u8>) {
        self.update_step(symbol);
    }
}

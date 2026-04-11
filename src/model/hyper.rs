//! HyperMega model: a heavyweight byte-level ensemble over the strongest
//! existing runtime models.
//!
//! The goal is not to replace every submodel with a new neural stack in one
//! step, but to exploit the best predictors already present in the codebase
//! and combine them more aggressively.
//!
//! Expert set:
//! - [`PpmzModel`] for strong text / structured contexts
//! - [`PpmStarModel`] for long deterministic contexts
//! - [`FxCmixModel`] for PAQ-style sparse + match context mixing
//! - [`FenwickOrder2Model`] for a cheap adaptive low-order fallback
//! - [`Lz77Model`] for direct match-byte pressure
//!
//! The mixer is a context-dependent geometric ensemble with online
//! multiplicative-weight updates. Mixer rows are keyed by
//! `(predicted_regime, previous_byte)` using the online Mondrian forest that
//! already exists elsewhere in the project.

use std::{collections::HashMap, ops::Range};

use arithmetic_coding::Model;

use super::{
    ALPHABET_SIZE, MAX_DENOM,
    cm::{FxCmixModel, blend_f64_to_cumul, build_alphabet, normalize_log_weights, softmax_into},
    fenwick::FenwickOrder2Model,
    lz::Lz77Model,
    mondrian_forest::{MondrianForest, REGIME_COUNT, RegimeType},
    ppm::{PpmStarModel, PpmzModel},
};

const EXPERT_COUNT: usize = 5;
const MIX_CONTEXTS: usize = ALPHABET_SIZE * REGIME_COUNT;
const ETA: f64 = 0.10;
const DRIFT_ETA_MULTIPLIER: f64 = 4.0;
const DRIFT_BOOST_STEPS: usize = 1024;
const SKIP_THRESHOLD: f64 = 1e-4;
const MIN_PROB: f64 = 1.0 / (MAX_DENOM as f64 * 4.0);
const MONDRIAN_FALLBACK_TREES: usize = 5;

pub struct HyperMegaModel {
    num_slots: usize,
    slot_to_byte: Vec<u8>,
    byte_to_slot: [u16; ALPHABET_SIZE],

    ppmz: PpmzModel,
    ppmstar: PpmStarModel,
    fxcmix: FxCmixModel,
    fenwick2: FenwickOrder2Model,
    lz77: Lz77Model,

    log_alpha: Box<[[f64; EXPERT_COUNT]]>,
    mixer_ctx: usize,
    position: u32,
    last_byte: u8,
    regime_bucket: usize,

    mondrian: MondrianForest,
    drift_boost_remaining: usize,
    cumul: Vec<u32>,
}

impl HyperMegaModel {
    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_alphabet(alphabet);
        let mut model = Self {
            num_slots,
            slot_to_byte,
            byte_to_slot,
            ppmz: PpmzModel::new_with_alphabet(alphabet),
            ppmstar: PpmStarModel::new_with_alphabet(alphabet),
            fxcmix: FxCmixModel::new_with_alphabet(alphabet),
            fenwick2: FenwickOrder2Model::new_with_alphabet(alphabet),
            lz77: Lz77Model::new_with_alphabet(alphabet),
            log_alpha: vec![[0.0; EXPERT_COUNT]; MIX_CONTEXTS].into_boxed_slice(),
            mixer_ctx: RegimeType::Binary.as_usize() * ALPHABET_SIZE,
            position: 0,
            last_byte: 0,
            regime_bucket: RegimeType::Binary.as_usize(),
            mondrian: load_mondrian(),
            drift_boost_remaining: 0,
            cumul: vec![0; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }

    #[inline]
    fn mix_context(&self) -> usize {
        self.regime_bucket * ALPHABET_SIZE + self.last_byte as usize
    }

    #[inline]
    fn mixer_eta(&self) -> f64 {
        if self.drift_boost_remaining > 0 {
            ETA * DRIFT_ETA_MULTIPLIER
        } else {
            ETA
        }
    }

    fn rebuild_cumul(&mut self) {
        self.mixer_ctx = self.mix_context();

        let mut alpha = [0.0f64; EXPERT_COUNT];
        softmax_into(&self.log_alpha[self.mixer_ctx], &mut alpha);

        let alphabet = self.slot_to_byte.clone();
        let position = self.position;

        let mut expert_probs = [[0.0f64; ALPHABET_SIZE]; EXPERT_COUNT];
        fill_distribution(&mut self.ppmz, position, &alphabet, &mut expert_probs[0]);
        fill_distribution(&mut self.ppmstar, position, &alphabet, &mut expert_probs[1]);
        fill_distribution(&mut self.fxcmix, position, &alphabet, &mut expert_probs[2]);
        fill_distribution(&mut self.fenwick2, position, &alphabet, &mut expert_probs[3]);
        fill_distribution(&mut self.lz77, position, &alphabet, &mut expert_probs[4]);

        let mut blend = [0.0f64; ALPHABET_SIZE];
        let mut max_logp = f64::NEG_INFINITY;

        for slot in 0..self.num_slots {
            let mut logp = 0.0;
            for expert_idx in 0..EXPERT_COUNT {
                logp += alpha[expert_idx] * expert_probs[expert_idx][slot].max(MIN_PROB).ln();
            }
            blend[slot] = logp;
            max_logp = max_logp.max(logp);
        }

        if !max_logp.is_finite() {
            let uniform = 1.0 / self.num_slots.max(1) as f64;
            for slot in 0..self.num_slots {
                blend[slot] = uniform;
            }
            blend_f64_to_cumul(&blend[..self.num_slots], &mut self.cumul);
            return;
        }

        let mut total = 0.0;
        for slot in 0..self.num_slots {
            let value = (blend[slot] - max_logp).exp();
            blend[slot] = value;
            total += value;
        }

        if !total.is_finite() || total <= 0.0 {
            let uniform = 1.0 / self.num_slots.max(1) as f64;
            for slot in 0..self.num_slots {
                blend[slot] = uniform;
            }
        } else {
            let inv_total = 1.0 / total;
            for slot in 0..self.num_slots {
                blend[slot] *= inv_total;
            }
        }

        blend_f64_to_cumul(&blend[..self.num_slots], &mut self.cumul);
    }

    fn update_mixer(&mut self, byte: u8, slot: usize) {
        let denom = self.cumul[self.num_slots] as f64;
        if denom > 0.0 {
            let mix_prob = (self.cumul[slot + 1] - self.cumul[slot]) as f64 / denom;
            if mix_prob >= 1.0 - SKIP_THRESHOLD {
                return;
            }
        }

        let position = self.position;
        let ctx = self.mixer_ctx;
        let eta = self.mixer_eta();

        let expert_true_probs = [
            symbol_probability(&mut self.ppmz, position, byte),
            symbol_probability(&mut self.ppmstar, position, byte),
            symbol_probability(&mut self.fxcmix, position, byte),
            symbol_probability(&mut self.fenwick2, position, byte),
            symbol_probability(&mut self.lz77, position, byte),
        ];

        for (expert_idx, p) in expert_true_probs.iter().enumerate() {
            self.log_alpha[ctx][expert_idx] += eta * p.max(MIN_PROB).ln();
        }
        normalize_log_weights(&mut self.log_alpha[ctx]);
    }

    fn update_experts(&mut self, byte: u8, index: u32) {
        self.ppmz.update(Some(&byte), index);
        self.ppmstar.update(Some(&byte), index);
        self.fxcmix.update(Some(&byte), index);
        self.fenwick2.update(Some(&byte), index);
        self.lz77.update(Some(&byte), index);
    }

    fn update_regime_tracking(&mut self, byte: u8) {
        let regime = self.mondrian.predict_and_update(byte);
        self.regime_bucket = regime
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(idx, _)| idx)
            .unwrap_or(RegimeType::Binary.as_usize());
        self.last_byte = byte;
        self.apply_drift_update();
    }

    fn apply_drift_update(&mut self) {
        let (drift_detected, _) = self.mondrian.get_drift_signal();
        if drift_detected {
            self.drift_boost_remaining = DRIFT_BOOST_STEPS;
            self.mondrian.reset_drift_signal();
        } else if self.drift_boost_remaining > 0 {
            self.drift_boost_remaining -= 1;
        }
    }
}

impl Default for HyperMegaModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for HyperMegaModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(
        &mut self,
        symbol: Option<&u8>,
        _index: u32,
    ) -> Result<Range<u32>, Self::ValueError> {
        let slot = symbol
            .map(|&b| {
                let slot = self.byte_to_slot[b as usize];
                if slot == u16::MAX {
                    panic!("inactive byte in HyperMegaModel::probability");
                }
                slot as usize
            })
            .expect("EOF not supported");
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        let slot = self.cumul[..=self.num_slots]
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        Some(self.slot_to_byte[slot])
    }

    fn max_denominator(&mut self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&mut self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn update(&mut self, symbol: Option<&u8>, _index: u32) {
        let byte = *symbol.expect("EOF not supported");
        let slot = self.byte_to_slot[byte as usize] as usize;

        self.update_mixer(byte, slot);
        let index = self.position;
        self.update_experts(byte, index);
        self.position = self.position.wrapping_add(1);
        self.update_regime_tracking(byte);
        self.rebuild_cumul();
    }

    fn alphabet(&mut self) -> Vec<u8> {
        self.slot_to_byte.clone()
    }

    fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

    fn alphabet_additions(&mut self) -> HashMap<u32, u8> {
        HashMap::new()
    }
}

fn load_mondrian() -> MondrianForest {
    MondrianForest::load_default().unwrap_or_else(|_| MondrianForest::new(MONDRIAN_FALLBACK_TREES))
}

fn fill_distribution<M>(model: &mut M, index: u32, alphabet: &[u8], out: &mut [f64])
where
    M: Model<B = u32, Symbol = u8, ValueError = std::convert::Infallible>,
{
    out.fill(0.0);
    let denom = model.denominator().max(1) as f64;
    for (slot, &byte) in alphabet.iter().enumerate() {
        let range = model
            .probability(Some(&byte), index)
            .expect("infallible expert probability");
        let mass = (range.end - range.start).max(1) as f64;
        out[slot] = mass / denom;
    }
}

fn symbol_probability<M>(model: &mut M, index: u32, byte: u8) -> f64
where
    M: Model<B = u32, Symbol = u8, ValueError = std::convert::Infallible>,
{
    let denom = model.denominator().max(1) as f64;
    let range = model
        .probability(Some(&byte), index)
        .expect("infallible expert probability");
    (range.end - range.start).max(1) as f64 / denom
}

#[cfg(test)]
mod tests {
    use arithmetic_coding::Model;

    use super::HyperMegaModel;

    #[test]
    fn hyper_mega_starts_with_valid_distribution() {
        let mut model = HyperMegaModel::new();
        let denom = model.denominator();
        assert!(denom > 0);

        let range = model.probability(Some(&b'a'), 0).unwrap();
        assert!(range.start < range.end);
    }

    #[test]
    fn hyper_mega_updates_without_panicking() {
        let mut model = HyperMegaModel::new();
        for (index, &byte) in b"hello hyper mega".iter().enumerate() {
            let range = model.probability(Some(&byte), index as u32).unwrap();
            assert!(range.start < range.end);
            model.update(Some(&byte), index as u32);
        }
    }
}
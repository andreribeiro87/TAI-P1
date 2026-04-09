//! Shared infrastructure for all PPM-family probability models.

pub mod ppm;
pub mod ppmd;
pub mod ppmstar;
pub mod ppmz;

pub use ppm::PpmModel;
pub use ppmd::PpmdModel;
pub use ppmstar::PpmStarModel;
pub use ppmz::PpmzModel;

pub(crate) use super::{ALPHABET_SIZE, MAX_DENOM};

// ── Laplace-initialised frequency entry ──────────────────────────────────────

#[derive(Clone)]
pub(crate) struct LaplaceEntry {
    pub(crate) counts: Vec<u16>,
    pub(crate) total: u32,
}

impl LaplaceEntry {
    pub(crate) fn new(num_slots: usize) -> Self {
        Self {
            counts: vec![1u16; num_slots],
            total: num_slots as u32,
        }
    }

    pub(crate) fn update(&mut self, slot: usize) {
        if self.total >= MAX_DENOM {
            for c in self.counts.iter_mut() {
                *c = (*c / 2).max(1);
            }
            self.total = self.counts.iter().map(|&c| c as u32).sum();
        }
        self.counts[slot] += 1;
        self.total += 1;
    }
}

// ── Raw per-context frequency entry ──────────────────────────────────────────

#[derive(Clone)]
pub(crate) struct ContextEntry {
    pub(crate) counts: Box<[u16]>,
    pub(crate) unique: u16,
    pub(crate) total: u32,
}

impl ContextEntry {
    pub(crate) fn new_empty(num_slots: usize) -> Self {
        Self {
            counts: vec![0u16; num_slots].into_boxed_slice(),
            unique: 0,
            total: 0,
        }
    }

    pub(crate) fn update(&mut self, slot: usize) {
        if self.total >= MAX_DENOM {
            for c in self.counts.iter_mut() {
                if *c > 0 {
                    *c = (*c / 2).max(1);
                }
            }
            self.total = self.counts.iter().map(|&c| c as u32).sum();
        }
        if self.counts[slot] == 0 {
            self.unique += 1;
        }
        self.counts[slot] += 1;
        self.total += 1;
    }
}

// ── Alphabet construction ─────────────────────────────────────────────────────

pub(crate) fn build_alphabet(
    alphabet: &[u8],
) -> ([u16; ALPHABET_SIZE], Vec<u8>, usize) {
    let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
    let slot_to_byte: Vec<u8> = alphabet.to_vec();
    let num_slots = alphabet.len();
    for (i, &b) in alphabet.iter().enumerate() {
        byte_to_slot[b as usize] = i as u16;
    }
    (byte_to_slot, slot_to_byte, num_slots)
}

// ── Blend-to-cumulative scaling ───────────────────────────────────────────────

pub(crate) fn scale_blend_to_cumul(blend: &[u64], cumul: &mut [u32]) {
    let ns = blend.len();
    let blend_total: u64 = blend.iter().sum();
    let budget = MAX_DENOM as u64 - ns as u64;

    cumul[0] = 0;
    for i in 0..ns {
        let scaled = if blend_total > 0 {
            1 + ((blend[i] * budget) / blend_total) as u32
        } else {
            1
        };
        cumul[i + 1] = cumul[i] + scaled;
    }

    debug_assert!(
        cumul[ns] <= MAX_DENOM,
        "ppm_common: blended denominator {} exceeded MAX_DENOM {}",
        cumul[ns],
        MAX_DENOM,
    );
}

// ── Model trait boilerplate macro ─────────────────────────────────────────────

#[doc(hidden)]
#[macro_export]
macro_rules! impl_ppm_model_trait {
    ($Model:ty) => {
        impl arithmetic_coding::Model for $Model {
            type B = u32;
            type Symbol = u8;
            type ValueError = std::convert::Infallible;

            fn probability(
                &mut self,
                symbol: Option<&u8>,
                _index: u32,
            ) -> Result<std::ops::Range<u32>, Self::ValueError> {
                let slot = symbol
                    .map(|&b| self.byte_to_slot[b as usize] as usize)
                    .expect("EOF not supported");
                Ok(self.cumul[slot]..self.cumul[slot + 1])
            }

            fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
                let idx = self
                    .cumul
                    .partition_point(|&c| c <= value)
                    .saturating_sub(1);
                Some(self.slot_to_byte[idx])
            }

            fn max_denominator(&mut self) -> u32 {
                $crate::model::MAX_DENOM
            }

            fn denominator(&mut self) -> u32 {
                self.cumul[self.num_slots]
            }

            fn update(&mut self, symbol: Option<&u8>, _index: u32) {
                self.update_tables_and_advance(symbol);
                self.rebuild_cumul();
            }

            fn alphabet(&mut self) -> Vec<u8> {
                self.slot_to_byte.clone()
            }

            fn add_symbol_to_alphabet(&mut self, _symbol: u8, _index: u32) {}

            fn alphabet_additions(&mut self) -> std::collections::HashMap<u32, u8> {
                std::collections::HashMap::new()
            }
        }
    };
}

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

use super::{CMixModel, ETA, K};
use super::super::{
    blend_f64_to_cumul, normalize_log_weights, softmax_into, SubEntry, ALPHABET_SIZE, MAX_DENOM,
    MAX_O3, MAX_O4,
};

impl CMixModel {
    #[inline]
    fn mixing_weights(&self) -> [f64; K] {
        let mut alpha = [0f64; K];
        softmax_into(&self.log_alpha, &mut alpha);
        alpha
    }

    #[inline]
    fn sub_entry(&self, k: usize) -> (&[u16], u32) {
        match k {
            0 => (&self.e0.counts, self.e0.total),
            1 => {
                let e = &self.e1[self.ctx1 as usize];
                (&e.counts, e.total)
            }
            2 => self
                .e2
                .get(&self.ctx2)
                .map(|e| (e.counts.as_slice(), e.total))
                .unwrap_or((&[], 0)),
            3 => self
                .e3
                .get(&self.ctx3)
                .map(|e| (e.counts.as_slice(), e.total))
                .unwrap_or((&[], 0)),
            4 => self
                .e4
                .get(&self.ctx4)
                .map(|e| (e.counts.as_slice(), e.total))
                .unwrap_or((&[], 0)),
            _ => unreachable!(),
        }
    }

    pub(super) fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0f64; ALPHABET_SIZE];
        let blend = &mut blend_arr[..ns];

        let alpha = self.mixing_weights();

        for k in 0..K {
            if k > self.seen {
                continue;
            }
            let (counts, total) = self.sub_entry(k);
            if total == 0 {
                let contrib = alpha[k] / ns as f64;
                for b in blend.iter_mut() {
                    *b += contrib;
                }
            } else {
                let inv = alpha[k] / total as f64;
                for s in 0..ns {
                    blend[s] += counts[s] as f64 * inv;
                }
            }
        }

        blend_f64_to_cumul(blend, &mut self.cumul);
    }

    fn update_sub_models(&mut self, slot: usize) {
        self.e0.observe(slot);

        self.e1[self.ctx1 as usize].observe(slot);

        self.e2
            .entry(self.ctx2)
            .or_insert_with(|| SubEntry::new_laplace(self.num_slots))
            .observe(slot);

        if let Some(e) = self.e3.get_mut(&self.ctx3) {
            e.observe(slot);
        } else if self.e3_count < MAX_O3 {
            let ns = self.num_slots;
            let mut e = SubEntry::new_laplace(ns);
            e.observe(slot);
            self.e3.insert(self.ctx3, e);
            self.e3_count += 1;
        }

        if let Some(e) = self.e4.get_mut(&self.ctx4) {
            e.observe(slot);
        } else if self.e4_count < MAX_O4 {
            let ns = self.num_slots;
            let mut e = SubEntry::new_laplace(ns);
            e.observe(slot);
            self.e4.insert(self.ctx4, e);
            self.e4_count += 1;
        }
    }

    fn update_mixer(&mut self, slot: usize) {
        for k in 0..K {
            if k > self.seen {
                continue;
            }
            let (counts, total) = self.sub_entry(k);
            let p_k = if total == 0 {
                1.0 / self.num_slots as f64
            } else {
                counts[slot] as f64 / total as f64
            };
            self.log_alpha[k] += ETA * p_k.ln();
        }

        normalize_log_weights(&mut self.log_alpha);
    }

    #[inline]
    fn advance_contexts(&mut self, b: u8) {
        self.ctx1 = b;
        self.ctx2 = (self.ctx2 << 8) | b as u16;
        self.ctx3 = ((self.ctx3 << 8) | b as u32) & 0x00FF_FFFF;
        self.ctx4 = self.ctx4.wrapping_mul(0x0104_3C47).wrapping_add(b as u32);
        self.seen = self.seen.saturating_add(1).min(K - 1);
    }
}

impl Model for CMixModel {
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
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    panic!("inactive byte in CMixModel::probability");
                }
                s as usize
            })
            .expect("EOF not supported");
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&mut self, value: u32, _index: u32) -> Option<u8> {
        let ns = self.num_slots;
        let slot = self.cumul[..=ns]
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
        let slot = symbol
            .map(|&b| {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    panic!("inactive byte in CMixModel::update");
                }
                s as usize
            })
            .expect("EOF not supported");

        self.update_mixer(slot);
        self.update_sub_models(slot);

        if let Some(&b) = symbol {
            self.advance_contexts(b);
        }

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

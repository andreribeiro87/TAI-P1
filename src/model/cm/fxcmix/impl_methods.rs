use super::model::{
    DRIFT_BOOST_STEPS, DRIFT_ETA_MULTIPLIER, ETA, K, MATCH_BOOST, MATCH_TABLE_SIZE,
    SKIP_THRESHOLD, FxCmixModel, mixing_weights_for, normalize_row,
};
use super::super::{MAX_O3, MAX_O4, SubEntry, blend_f64_to_cumul};

impl FxCmixModel {
    #[inline]
    fn sp1_key(&self) -> u16 {
        let b3 = self.hist[self.hist_pos.wrapping_sub(3) & 7];
        ((self.ctx1 as u16) << 8) | b3 as u16
    }

    #[inline]
    fn sp2_key(&self) -> u16 {
        let b5 = self.hist[self.hist_pos.wrapping_sub(5) & 7];
        ((self.ctx1 as u16) << 8) | b5 as u16
    }

    #[inline]
    fn match_hash(&self) -> usize {
        let h = self.ctx3.wrapping_mul(0x9E37_79B9);
        (h as usize) & (MATCH_TABLE_SIZE - 1)
    }

    #[inline]
    fn match_prediction(&self) -> Option<usize> {
        if self.seen < 3 {
            return None;
        }
        let entry = self.match_table[self.match_hash()];
        if entry == 0 {
            return None;
        }
        let b = (entry - 1) as u8;
        let s = self.byte_to_slot[b as usize];
        if s == u16::MAX { None } else { Some(s as usize) }
    }

    #[inline]
    fn mixer_eta(&self) -> f64 {
        if self.drift_boost_remaining > 0 { ETA * DRIFT_ETA_MULTIPLIER } else { ETA }
    }

    #[inline]
    fn sub_entry(&self, k: usize) -> (&[u16], u32) {
        match k {
            0 => (&self.e0.counts, self.e0.total),
            1 => {
                let e = &self.e1[self.ctx1 as usize];
                (&e.counts, e.total)
            }
            2 => self.e2.get(&self.ctx2).map(|e| (e.counts.as_slice(), e.total)).unwrap_or((&[], 0)),
            3 => self.e3.get(&self.ctx3).map(|e| (e.counts.as_slice(), e.total)).unwrap_or((&[], 0)),
            4 => self.e4.get(&self.ctx4).map(|e| (e.counts.as_slice(), e.total)).unwrap_or((&[], 0)),
            5 => self.esp1.get(&self.sp1_key()).map(|e| (e.counts.as_slice(), e.total)).unwrap_or((&[], 0)),
            6 => self.esp2.get(&self.sp2_key()).map(|e| (e.counts.as_slice(), e.total)).unwrap_or((&[], 0)),
            _ => unreachable!(),
        }
    }

    pub(super) fn rebuild_cumul(&mut self) {
        self.mixer_ctx = self.ctx1;
        let ns = self.num_slots;
        let alpha = mixing_weights_for(&self.log_alpha[self.ctx1 as usize]);

        let mut blend_arr = [0f64; 256];
        let blend = &mut blend_arr[..ns];

        for k in 0..K {
            let min_seen = match k {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 => 3,
                6 => 5,
                7 => 3,
                _ => unreachable!(),
            };
            if self.seen < min_seen {
                continue;
            }

            if k == 7 {
                let total_f = (ns as u32 + MATCH_BOOST) as f64;
                let base = alpha[k] / total_f;
                for b in blend.iter_mut() {
                    *b += base;
                }
                if let Some(ms) = self.match_prediction() {
                    blend[ms] += alpha[k] * MATCH_BOOST as f64 / total_f;
                }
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

    pub(super) fn update_sub_models(&mut self, slot: usize) {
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

        if self.seen >= 3 {
            let k1 = self.sp1_key();
            self.esp1
                .entry(k1)
                .or_insert_with(|| SubEntry::new_laplace(self.num_slots))
                .observe(slot);
        }

        if self.seen >= 5 {
            let k2 = self.sp2_key();
            self.esp2
                .entry(k2)
                .or_insert_with(|| SubEntry::new_laplace(self.num_slots))
                .observe(slot);
        }
    }

    #[inline]
    pub(super) fn update_match_table(&mut self, b: u8) {
        if self.seen >= 3 {
            let h = self.match_hash();
            self.match_table[h] = b as u16 + 1;
        }
    }

    pub(super) fn update_mixer(&mut self, slot: usize) {
        let denom = self.cumul[self.num_slots];
        if denom > 0 {
            let slot_weight = self.cumul[slot + 1] - self.cumul[slot];
            let frac = slot_weight as f64 / denom as f64;
            if frac >= 1.0 - SKIP_THRESHOLD {
                return;
            }
        }

        let ctx = self.mixer_ctx as usize;
        let eta = self.mixer_eta();

        for k in 0..K {
            let min_seen = match k {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 => 3,
                6 => 5,
                7 => 3,
                _ => unreachable!(),
            };
            if self.seen < min_seen {
                continue;
            }

            let p_k = if k == 7 {
                match self.match_prediction() {
                    Some(ms) => {
                        let total = self.num_slots as f64 + MATCH_BOOST as f64;
                        if ms == slot { (1.0 + MATCH_BOOST as f64) / total } else { 1.0 / total }
                    }
                    None => 1.0 / self.num_slots as f64,
                }
            } else {
                let (counts, total) = self.sub_entry(k);
                if total == 0 { 1.0 / self.num_slots as f64 } else { counts[slot] as f64 / total as f64 }
            };

            self.log_alpha[ctx][k] += eta * p_k.ln();
        }

        normalize_row(&mut self.log_alpha[ctx].try_into().unwrap());
    }

    #[inline]
    pub(super) fn advance_contexts(&mut self, b: u8) {
        self.hist[self.hist_pos & 7] = b;
        self.hist_pos = self.hist_pos.wrapping_add(1);
        self.ctx1 = b;
        self.ctx2 = (self.ctx2 << 8) | b as u16;
        self.ctx3 = ((self.ctx3 << 8) | b as u32) & 0x00FF_FFFF;
        self.ctx4 = self.ctx4.wrapping_mul(0x0104_3C47).wrapping_add(b as u32);
        self.seen = self.seen.saturating_add(1).min(8);
    }

    pub(super) fn apply_drift_update(&mut self) {
        let (drift_detected, _) = self.mondrian.get_drift_signal();
        if drift_detected {
            self.drift_boost_remaining = DRIFT_BOOST_STEPS;
            self.mondrian.reset_drift_signal();
        } else if self.drift_boost_remaining > 0 {
            self.drift_boost_remaining -= 1;
        }
    }
}

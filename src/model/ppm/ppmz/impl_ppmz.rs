use std::collections::hash_map::Entry;

use super::{
    see_index, FP_BITS, FP_ONE, MAX_CONTEXTS_ORDER3, MAX_DENOM, MAX_ORDER, ALPHABET_SIZE,
    PpmzModel,
};
use super::super::{scale_blend_to_cumul, ContextEntry};

impl PpmzModel {
    pub(super) fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; ALPHABET_SIZE];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; ALPHABET_SIZE];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        // ── Order 3 ─────────────────────────────────────────────────────────
        if self.seen >= 3 {
            if let Some(e) = self.entries3.get(&self.ctx3) {
                let (active_unique, active_total) = count_active(e, excl, ns);
                if active_unique > 0 {
                    let (u, r) = see_index(active_unique, active_total);
                    let esc_fp = self.see[2][u][r].escape_prob_fp();
                    let match_w = (weight * (FP_ONE - esc_fp)) >> FP_BITS;
                    let at = active_total as u64;
                    for s in 0..ns {
                        if !excl[s] && e.counts[s] > 0 {
                            blend[s] += match_w * e.counts[s] as u64 / at;
                            excl[s] = true;
                        }
                    }
                    weight = (weight * esc_fp) >> FP_BITS;
                }
            }
        }

        // ── Order 2 ─────────────────────────────────────────────────────────
        if self.seen >= 2 {
            if let Some(e) = self.entries2.get(&self.ctx2) {
                let (active_unique, active_total) = count_active(e, excl, ns);
                if active_unique > 0 {
                    let (u, r) = see_index(active_unique, active_total);
                    let esc_fp = self.see[1][u][r].escape_prob_fp();
                    let match_w = (weight * (FP_ONE - esc_fp)) >> FP_BITS;
                    let at = active_total as u64;
                    for s in 0..ns {
                        if !excl[s] && e.counts[s] > 0 {
                            blend[s] += match_w * e.counts[s] as u64 / at;
                            excl[s] = true;
                        }
                    }
                    weight = (weight * esc_fp) >> FP_BITS;
                }
            }
        }

        // ── Order 1 ─────────────────────────────────────────────────────────
        if self.seen >= 1 {
            let e = &self.entries1[self.ctx1 as usize];
            let (active_unique, active_total) = count_active(e, excl, ns);
            if active_unique > 0 {
                let (u, r) = see_index(active_unique, active_total);
                let esc_fp = self.see[0][u][r].escape_prob_fp();
                let match_w = (weight * (FP_ONE - esc_fp)) >> FP_BITS;
                let at = active_total as u64;
                for s in 0..ns {
                    if !excl[s] && e.counts[s] > 0 {
                        blend[s] += match_w * e.counts[s] as u64 / at;
                        excl[s] = true;
                    }
                }
                weight = (weight * esc_fp) >> FP_BITS;
            }
        }

        // ── Order 0 (Laplace fallback) ───────────────────────────────────────
        {
            let mut active_total_0: u64 = 0;
            for s in 0..ns {
                if !excl[s] {
                    active_total_0 += self.entry0.counts[s] as u64;
                }
            }
            if active_total_0 > 0 && weight > 0 {
                for s in 0..ns {
                    if !excl[s] {
                        blend[s] += weight * self.entry0.counts[s] as u64 / active_total_0;
                    }
                }
            } else if weight > 0 {
                let per_slot = weight / ns as u64;
                for b in blend[..ns].iter_mut() {
                    *b += per_slot;
                }
            }
        }

        scale_blend_to_cumul(blend, &mut self.cumul);

        debug_assert!(
            self.cumul[ns] <= MAX_DENOM,
            "ppmz: blended denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM
        );
    }

    pub(super) fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        let b = *symbol.expect("EOF not supported");
        let slot = self.byte_to_slot[b as usize] as usize;

        if self.seen >= 3 {
            if let Some(e) = self.entries3.get(&self.ctx3) {
                let found = e.counts[slot] > 0;
                let unique = e.unique;
                let total = e.total;
                let (u, r) = see_index(unique, total);
                if found {
                    self.see[2][u][r].hits = self.see[2][u][r].hits.saturating_add(1);
                } else {
                    self.see[2][u][r].escapes = self.see[2][u][r].escapes.saturating_add(1);
                }
            }
        }

        if self.seen >= 2 {
            if let Some(e) = self.entries2.get(&self.ctx2) {
                let found = e.counts[slot] > 0;
                let unique = e.unique;
                let total = e.total;
                let (u, r) = see_index(unique, total);
                if found {
                    self.see[1][u][r].hits = self.see[1][u][r].hits.saturating_add(1);
                } else {
                    self.see[1][u][r].escapes = self.see[1][u][r].escapes.saturating_add(1);
                }
            }
        }

        if self.seen >= 1 {
            let e = &self.entries1[self.ctx1 as usize];
            let found = e.counts[slot] > 0;
            let unique = e.unique;
            let total = e.total;
            let (u, r) = see_index(unique, total);
            if found {
                self.see[0][u][r].hits = self.see[0][u][r].hits.saturating_add(1);
            } else {
                self.see[0][u][r].escapes = self.see[0][u][r].escapes.saturating_add(1);
            }
        }

        self.entry0.update(slot);

        if self.seen >= 1 {
            self.entries1[self.ctx1 as usize].update(slot);
        }

        if self.seen >= 2 {
            self.entries2
                .entry(self.ctx2)
                .or_insert_with(|| ContextEntry::new_empty(self.num_slots))
                .update(slot);
        }

        if self.seen >= 3 {
            let at_cap = self.entries3.len() >= MAX_CONTEXTS_ORDER3;
            match self.entries3.entry(self.ctx3) {
                Entry::Occupied(mut occ) => {
                    occ.get_mut().update(slot);
                }
                Entry::Vacant(vac) if !at_cap => {
                    let mut e = ContextEntry::new_empty(self.num_slots);
                    e.update(slot);
                    vac.insert(e);
                }
                _ => {}
            }
        }

        self.ctx3 = (self.ctx3 << 8) | b as u32;
        self.ctx2 = (self.ctx2 << 8) | b as u16;
        self.ctx1 = b;
        self.seen = (self.seen + 1).min(MAX_ORDER);
    }
}

#[inline]
fn count_active(entry: &ContextEntry, excl: &[bool], ns: usize) -> (u16, u32) {
    let mut unique: u16 = 0;
    let mut total: u32 = 0;
    for s in 0..ns {
        if !excl[s] && entry.counts[s] > 0 {
            unique += 1;
            total += entry.counts[s] as u32;
        }
    }
    (unique, total)
}

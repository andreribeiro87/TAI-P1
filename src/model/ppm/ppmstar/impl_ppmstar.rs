use std::collections::hash_map::Entry;

use super::{
    FP_BITS, FP_ONE, MAX_CONTEXTS, MAX_DENOM, MAX_ORDER, MIN_TOTAL_DETERMINISTIC, PpmStarModel,
};
use super::super::{scale_blend_to_cumul, ContextEntry, ALPHABET_SIZE};

impl PpmStarModel {
    pub(super) fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; ALPHABET_SIZE];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; ALPHABET_SIZE];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        let ctx_buf = self.ctx_buf;
        let ctx_buf_hi = self.ctx_buf_hi;
        let active_orders = self.seen.min(MAX_ORDER);

        for k in (1..=active_orders).rev() {
            if weight == 0 {
                break;
            }

            if k == 1 {
                let idx = (ctx_buf & 0xFF) as usize;
                let base = idx * ns;
                apply_order(
                    &self.entries1_counts[base..base + ns],
                    self.entries1_unique[idx],
                    self.entries1_total[idx],
                    excl,
                    ns,
                    &mut weight,
                    blend,
                );
            } else {
                let key = Self::ctx_key(ctx_buf, ctx_buf_hi, k);
                if let Some(e) = self.entries_high[k - 2].get(&key) {
                    apply_order(&e.counts, e.unique, e.total, excl, ns, &mut weight, blend);
                }
            }
        }

        if weight > 0 {
            let mut active_total_0: u64 = 0;
            for s in 0..ns {
                if !excl[s] {
                    active_total_0 += self.entry0.counts[s] as u64;
                }
            }
            if active_total_0 > 0 {
                for s in 0..ns {
                    if !excl[s] {
                        blend[s] += weight * self.entry0.counts[s] as u64 / active_total_0;
                    }
                }
            } else {
                let per_slot = weight / ns as u64;
                for b in &mut blend[..ns] {
                    *b += per_slot;
                }
            }
        }

        scale_blend_to_cumul(blend, &mut self.cumul);

        debug_assert!(
            self.cumul[ns] <= MAX_DENOM,
            "ppmstar: blended denominator {} exceeded MAX_DENOM {}",
            self.cumul[ns],
            MAX_DENOM,
        );
    }

    pub(super) fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        let b = *symbol.expect("EOF not supported");
        let slot = self.byte_to_slot[b as usize] as usize;

        self.entry0.update(slot);

        if self.seen >= 1 {
            let idx = (self.ctx_buf & 0xFF) as usize;
            self.update_e1(idx, slot);
        }

        for k in 2..=self.seen.min(MAX_ORDER) {
            let key = Self::ctx_key(self.ctx_buf, self.ctx_buf_hi, k);
            let at_cap = self.entries_high[k - 2].len() >= MAX_CONTEXTS[k - 2];
            match self.entries_high[k - 2].entry(key) {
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

        self.ctx_buf_hi = (self.ctx_buf_hi << 8) | (self.ctx_buf >> 56);
        self.ctx_buf = (self.ctx_buf << 8) | b as u64;
        self.seen = (self.seen + 1).min(MAX_ORDER);
    }
}

/// Applies one order's contribution to the blend, with the PPM* deterministic
/// shortcut and Method D escape for non-deterministic contexts.
#[inline]
fn apply_order(
    counts: &[u16],
    entry_unique: u16,
    entry_total: u32,
    excl: &mut [bool],
    ns: usize,
    weight: &mut u64,
    blend: &mut [u64],
) {
    let mut active_unique: u16 = 0;
    let mut active_total: u32 = 0;
    for s in 0..ns {
        if !excl[s] && counts[s] > 0 {
            active_unique += 1;
            active_total += counts[s] as u32;
        }
    }
    if active_unique == 0 {
        return;
    }

    let deterministic =
        active_unique == 1 && entry_unique == 1 && entry_total >= MIN_TOTAL_DETERMINISTIC;

    let (match_w, new_weight) = if deterministic {
        (*weight, 0u64)
    } else {
        let esc_fp = (active_unique as u64 * FP_ONE) / (active_total as u64 + 1);
        let mw = (*weight * (FP_ONE - esc_fp)) >> FP_BITS;
        let nw = (*weight * esc_fp) >> FP_BITS;
        (mw, nw)
    };

    let at = active_total as u64;
    for s in 0..ns {
        if !excl[s] && counts[s] > 0 {
            blend[s] += match_w * counts[s] as u64 / at;
            excl[s] = true;
        }
    }
    *weight = new_weight;
}

use std::collections::hash_map::Entry;

use super::{
    ContextEntry, Lz77Model, HASH3_MASK, MAX_CHAIN_DEPTH, MAX_LZ_CONTEXTS, NO_POS, WINDOW_MASK,
};
use super::super::{apply_method_d, scale_blend_to_cumul, ALPHABET_SIZE, FP_ONE, MAX_DENOM};

impl Lz77Model {
    // ── Hash helpers ─────────────────────────────────────────────────────────

    /// Increments `slot` in the level-1 table for context `ctx`,
    /// rescaling first if the total has reached [`MAX_DENOM`].
    #[inline]
    pub(super) fn update_e1(&mut self, ctx: usize, slot: usize) {
        if self.entries1_total[ctx] >= MAX_DENOM {
            let base = ctx * self.num_slots;
            let ns = self.num_slots;
            let mut new_total = 0u32;
            for i in 0..ns {
                let c = &mut self.entries1_counts[base + i];
                if *c > 0 {
                    *c = (*c / 2).max(1);
                    new_total += *c as u32;
                }
            }
            self.entries1_total[ctx] = new_total;
        }
        let c = &mut self.entries1_counts[ctx * self.num_slots + slot];
        if *c == 0 {
            self.entries1_unique[ctx] += 1;
        }
        *c += 1;
        self.entries1_total[ctx] += 1;
    }

    /// Computes a 3-byte rolling hash from bytes `(a, b, c)`.
    ///
    /// Uses a multiply-shift hash with a large prime multiplier for low
    /// collision probability.
    #[inline]
    pub(super) fn hash3(a: u8, b: u8, c: u8) -> usize {
        let v = (a as u32) | ((b as u32) << 8) | ((c as u32) << 16);
        (v.wrapping_mul(0x9E37_79B9) >> 16) as usize & HASH3_MASK
    }

    /// Computes a 2-byte hash from bytes `(a, b)`.
    #[inline]
    pub(super) fn hash2(a: u8, b: u8) -> usize {
        (a as usize) << 8 | (b as usize)
    }

    // ── Match finder ──────────────────────────────────────────────────────────

    /// Finds the match byte for the current stream position.
    ///
    /// Walks the 3-byte hash chain (fallback: 2-byte hash) to find the most
    /// recently seen identical context.  The byte immediately *after* that
    /// context in the history is returned as `(match_byte, true)`.
    ///
    /// Returns `(0, false)` when the window contains fewer than 2 bytes or no
    /// matching context is found within [`MAX_CHAIN_DEPTH`] steps.
    pub(super) fn find_match_byte(&self) -> (u8, bool) {
        if self.window_fill < 2 {
            return (0, false);
        }

        let cur = self.window_pos; // position where the NEXT byte will land

        // ── 3-byte hash ──────────────────────────────────────────────────────
        if self.window_fill >= 3 {
            let b0 = self.window[(cur.wrapping_sub(3)) & WINDOW_MASK];
            let b1 = self.window[(cur.wrapping_sub(2)) & WINDOW_MASK];
            let b2 = self.window[(cur.wrapping_sub(1)) & WINDOW_MASK];
            let h = Self::hash3(b0, b1, b2);

            let mut candidate = self.hash3_head[h];
            let mut depth = 0usize;

            while candidate != NO_POS && depth < MAX_CHAIN_DEPTH {
                let cpos = candidate as usize & WINDOW_MASK;
                // Verify the 3-byte context actually matches.
                let cb0 = self.window[(cpos.wrapping_sub(3)) & WINDOW_MASK];
                let cb1 = self.window[(cpos.wrapping_sub(2)) & WINDOW_MASK];
                let cb2 = self.window[(cpos.wrapping_sub(1)) & WINDOW_MASK];
                if cb0 == b0 && cb1 == b1 && cb2 == b2 {
                    // The byte that followed is the one written at `cpos`.
                    return (self.window[cpos], true);
                }
                candidate = self.hash3_chain[cpos];
                depth += 1;
            }
        }

        // ── 2-byte hash fallback ─────────────────────────────────────────────
        let b0 = self.window[(cur.wrapping_sub(2)) & WINDOW_MASK];
        let b1 = self.window[(cur.wrapping_sub(1)) & WINDOW_MASK];
        let h2 = Self::hash2(b0, b1);
        let candidate2 = self.hash2_head[h2] as usize;

        if candidate2 != NO_POS as usize {
            return (self.window[candidate2 & WINDOW_MASK], true);
        }

        (0, false)
    }

    // ── Cumulative distribution ───────────────────────────────────────────────

    /// Rebuilds `cumul` using a three-level Method-D cascade with full exclusion.
    pub(super) fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        let mut blend_arr = [0u64; ALPHABET_SIZE];
        let blend = &mut blend_arr[..ns];

        let mut excl_arr = [false; ALPHABET_SIZE];
        let excl = &mut excl_arr[..ns];

        let mut weight: u64 = FP_ONE;

        // ── Level 2: (match_byte, prev_byte) context ─────────────────────────
        if self.has_match {
            let lz_key = (self.match_byte as u16) << 8 | self.prev_byte as u16;
            if let Some(e) = self.entries_lz.get(&lz_key) {
                apply_method_d(&e.counts, excl, ns, &mut weight, blend);
            }
        }

        // ── Level 1: prev_byte context ───────────────────────────────────────
        if weight > 0 {
            let ctx = self.prev_byte as usize;
            let base = ctx * ns;
            apply_method_d(
                &self.entries1_counts[base..base + ns],
                excl,
                ns,
                &mut weight,
                blend,
            );
        }

        // ── Level 0: Laplace global fallback ─────────────────────────────────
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

        // ── Scale to integers ─────────────────────────────────────────────────
        scale_blend_to_cumul(&blend[..ns], &mut self.cumul);
    }

    // ── Update ────────────────────────────────────────────────────────────────

    /// Updates frequency tables, advances the window, and refreshes the hash chain.
    pub(super) fn update_tables_and_advance(&mut self, symbol: Option<&u8>) {
        let b = *symbol.expect("EOF not supported");
        let slot = self.byte_to_slot[b as usize] as usize;

        // Update frequency tables.
        self.entry0.update(slot);
        self.update_e1(self.prev_byte as usize, slot);

        if self.has_match {
            let lz_key = (self.match_byte as u16) << 8 | self.prev_byte as u16;
            let at_cap = self.entries_lz.len() >= MAX_LZ_CONTEXTS;
            match self.entries_lz.entry(lz_key) {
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

        // Advance the window and update hash chains.
        {
            let wpos = self.window_pos;

            // 3-byte hash: the context ending here is (buf[wpos-2], buf[wpos-1], b).
            if self.window_fill >= 2 {
                let b0 = self.window[(wpos.wrapping_sub(2)) & WINDOW_MASK];
                let b1 = self.window[(wpos.wrapping_sub(1)) & WINDOW_MASK];
                let h3 = Self::hash3(b0, b1, b);
                // Prepend wpos to the chain.
                self.hash3_chain[wpos & WINDOW_MASK] = self.hash3_head[h3];
                self.hash3_head[h3] = wpos as u32;
            }

            // 2-byte hash: context (buf[wpos-1], b).
            if self.window_fill >= 1 {
                let b_prev = self.window[(wpos.wrapping_sub(1)) & WINDOW_MASK];
                let h2 = Self::hash2(b_prev, b);
                self.hash2_head[h2] = wpos as u32;
            }

            // Write b into the window.
            self.window[wpos & WINDOW_MASK] = b;
            self.window_pos = (wpos + 1) & WINDOW_MASK;
            self.window_fill = (self.window_fill + 1).min(super::WINDOW_SIZE);

            self.prev_byte = b;
            self.stream_pos += 1;

            // Find the match byte for the *next* symbol.
            let (mb, found) = self.find_match_byte();
            self.match_byte = mb;
            self.has_match = found;
        }
    }
}

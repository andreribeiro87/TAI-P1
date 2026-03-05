//! Context-Mixing (CMix) probability model for arithmetic coding.
//!
//! Inspired by the PAQ / cmix family of compressors, this model maintains
//! **five independent context sub-models** (orders 0 – 4) and blends their
//! predictions online using **exponential-weight averaging** — the theoretically
//! optimal online mixture from Vovk (1990) and Cesa-Bianchi et al. (1997).
//!
//! ## Architecture
//!
//! ```text
//!  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
//!  │  Order-0    │  │  Order-1    │  │  Order-2    │  │  Order-3    │  │  Order-4    │
//!  │  (global)   │  │  (1-byte)   │  │  (2-byte)   │  │  (3-byte)   │  │  (4-byte)   │
//!  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘
//!         │p₀              │p₁               │p₂               │p₃               │p₄
//!         └────────────────┴─────────────────┴─────────────────┴─────────────────┘
//!                                         │
//!                             ┌───────────▼────────────┐
//!                             │  Exponential mixer      │
//!                             │  p(s) = Σ αₖ · pₖ(s)  │
//!                             │  αₖ ∝ exp(Σ log pₖ(s))│
//!                             └───────────┬────────────┘
//!                                         │
//!                                   P(next symbol)
//! ```
//!
//! ## Mixing update rule
//!
//! After observing true symbol `s`:
//!
//! ```text
//! log_α[k]  ←  log_α[k]  +  η · log( count_k[s] / total_k )
//! ```
//!
//! This is equivalent to multiplying weight `k` by `p_k(s)^η` and
//! renormalising (the normalisation is deferred to the softmax in
//! `rebuild_cumul`).  A model that consistently predicts the observed symbol
//! well earns exponentially more weight; a poor model is down-weighted.
//!
//! ## Sub-model frequency tables
//!
//! Every sub-model uses simple Laplace-smoothed integer counts (initial count
//! = 1 per slot).  When the running total for a context reaches [`MAX_DENOM`]
//! all counts are halved (floor, min 1) before the new one is added — the same
//! rescaling used by every other model in this crate.
//!
//! ## Memory
//!
//! | Sub-model | Entries (worst case)  | RAM (NS = 257 slots)   |
//! |-----------|-----------------------|------------------------|
//! | Order-0   | 1 (global)            | ≈ 0.5 KB               |
//! | Order-1   | 256 (eager)           | ≈ 128 KB               |
//! | Order-2   | ≤ 65 536 (lazy)       | ≤ 32 MB                |
//! | Order-3   | ≤ 200 000 (lazy+cap)  | ≤ 100 MB               |
//! | Order-4   | ≤ 150 000 (lazy+cap)  | ≤ 75 MB                |
//! | **Total** |                       | **≤ ~207 MB**          |
//!
//! ## Credit
//!
//! The arithmetic-coding crate used for the range-coding stage is authored by
//! Jordan – <https://crates.io/crates/arithmetic-coding>.

use std::collections::HashMap;
use std::ops::Range;

use arithmetic_coding::Model;

/// Number of sub-models in the mixture.
const K: usize = 5;

/// Learning rate (η) for the exponential weighting update.
///
/// Larger values let the mixer react faster to changes in the source
/// statistics; smaller values give more stable long-run weights.
const ETA: f64 = 0.03;

/// Maximum order-3 context entries kept before new contexts are silently
/// dropped (both encoder and decoder apply the same rule, so they stay in sync).
const MAX_O3: usize = 200_000;

/// Maximum order-4 context entries kept before new contexts are silently
/// dropped.
const MAX_O4: usize = 150_000;

/// Denominator cap shared with all other models in this crate.
pub const MAX_DENOM: u32 = 1 << 14;

// ── Per-context frequency entry ───────────────────────────────────────────────

/// Frequency counts and running total for one context slot.
///
/// Slot indices `0..num_slots-1` correspond to active byte values; the last
/// slot is the EOF sentinel.  Every slot starts at 1 (Laplace prior).
/// Counts are stored as `u16`; the rescaling policy keeps them well below
/// `u16::MAX`.
struct SubEntry {
    counts: Vec<u16>,
    total: u32,
}

impl SubEntry {
    fn new_laplace(num_slots: usize) -> Self {
        Self {
            counts: vec![1u16; num_slots],
            total: num_slots as u32,
        }
    }

    /// Records a new observation at `slot`, rescaling first when needed.
    #[inline]
    fn observe(&mut self, slot: usize) {
        if self.total >= MAX_DENOM {
            let mut new_total = 0u32;
            for c in self.counts.iter_mut() {
                *c = ((*c as u32 / 2).max(1)) as u16;
                new_total += *c as u32;
            }
            self.total = new_total;
        }
        self.counts[slot] += 1;
        self.total += 1;
    }
}

// ── CMix model ────────────────────────────────────────────────────────────────

/// Context-mixing model that blends orders 0–4 via online exponential weighting.
///
/// Construct with [`CMixModel::new_with_active`] for both compression and
/// decompression — both sides must receive the same active-byte mask so their
/// internal state stays identical.
use super::{ALPHABET_SIZE, NUM_SLOTS};

pub struct CMixModel {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    num_slots: usize,
    /// Maps slot index → raw byte value (length = `num_slots - 1`).
    slot_to_byte: Vec<u8>,
    /// Maps raw byte value → slot index.  `u16::MAX` means inactive.
    byte_to_slot: [u16; ALPHABET_SIZE],

    // ── Sub-model tables ──────────────────────────────────────────────────────
    /// Order-0: global (always present, single entry).
    e0: SubEntry,
    /// Order-1: one entry per last byte (256 entries, pre-allocated).
    e1: Box<[SubEntry]>,
    /// Order-2: keyed by last 2 bytes packed as `u16`, lazily allocated.
    e2: HashMap<u16, SubEntry>,
    /// Order-3: keyed by last 3 bytes packed into the low 24 bits of a `u32`,
    /// lazily allocated, capped at [`MAX_O3`].
    e3: HashMap<u32, SubEntry>,
    /// Order-4: keyed by a 32-bit FNV-inspired hash of the last 4 bytes,
    /// lazily allocated, capped at [`MAX_O4`].
    e4: HashMap<u32, SubEntry>,

    /// Running counts of allocated order-3 and order-4 context entries.
    e3_count: usize,
    e4_count: usize,

    // ── Incremental context registers ─────────────────────────────────────────
    /// Last byte (= order-1 context key / index into `e1`).
    ctx1: u8,
    /// Last 2 bytes packed big-endian (order-2 key).
    ctx2: u16,
    /// Last 3 bytes packed into low 24 bits (order-3 key).
    ctx3: u32,
    /// FNV-inspired 32-bit hash of the last 4 bytes (order-4 key).
    ctx4: u32,

    /// Number of symbols seen so far (saturates at 4 once the context
    /// registers are fully populated).
    seen: usize,

    // ── Mixer ─────────────────────────────────────────────────────────────────
    /// Log-space mixing weights, one per sub-model.
    ///
    /// The actual weight for sub-model `k` is `softmax(log_alpha)[k]`.
    /// Starting all weights at 0.0 gives a uniform mixture initially.
    log_alpha: [f64; K],

    // ── Cached cumulative distribution ────────────────────────────────────────
    /// `cumul[s]` = sum of integer weights for slots `0..s`.
    /// `cumul[num_slots]` = denominator (≤ `MAX_DENOM`).
    cumul: Vec<u32>,
}

impl CMixModel {
    /// Creates a model covering only the byte values flagged in `active`, plus
    /// the EOF sentinel.
    ///
    /// Both encoder and decoder must be constructed with the identical mask.
    pub fn new_with_active(active: &[bool; ALPHABET_SIZE]) -> Self {
        let mut byte_to_slot = [u16::MAX; ALPHABET_SIZE];
        let mut slot_to_byte = Vec::new();
        for (b, &is_active) in active.iter().enumerate() {
            if is_active {
                byte_to_slot[b] = slot_to_byte.len() as u16;
                slot_to_byte.push(b as u8);
            }
        }
        let num_slots = slot_to_byte.len() + 1; // +1 for EOF

        let e1: Box<[SubEntry]> = (0..ALPHABET_SIZE)
            .map(|_| SubEntry::new_laplace(num_slots))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        let mut model = Self {
            num_slots,
            slot_to_byte,
            byte_to_slot,
            e0: SubEntry::new_laplace(num_slots),
            e1,
            e2: HashMap::new(),
            e3: HashMap::new(),
            e4: HashMap::new(),
            e3_count: 0,
            e4_count: 0,
            ctx1: 0,
            ctx2: 0,
            ctx3: 0,
            ctx4: 0,
            seen: 0,
            log_alpha: [0.0f64; K],
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Creates a model covering all 256 byte values plus EOF (`num_slots = 257`).
    ///
    /// Intended for unit tests.
    pub fn new() -> Self {
        Self::new_with_active(&[true; ALPHABET_SIZE])
    }

    // ── Mixer helper ─────────────────────────────────────────────────────────

    /// Returns the `K` softmax-normalised mixing weights derived from
    /// `log_alpha`, using the log-sum-exp trick for numerical stability.
    #[inline]
    fn mixing_weights(&self) -> [f64; K] {
        let max_la = self
            .log_alpha
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut alpha = [0f64; K];
        let mut sum = 0f64;
        for (k, &la) in self.log_alpha.iter().enumerate() {
            alpha[k] = (la - max_la).exp();
            sum += alpha[k];
        }
        let inv = 1.0 / sum;
        for a in alpha.iter_mut() {
            *a *= inv;
        }
        alpha
    }

    /// Fetches the (counts slice, total) for sub-model `k` given the current
    /// context registers.  Returns `None` when the context has not been seen
    /// yet (lazy allocation) — callers fall back to the Laplace prior.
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

    // ── Cumulative distribution ───────────────────────────────────────────────

    /// Rebuilds `self.cumul` from the blended sub-model probabilities.
    ///
    /// Uses fixed-size stack buffers to avoid heap allocations on the hot path.
    fn rebuild_cumul(&mut self) {
        let ns = self.num_slots;

        // Stack accumulators to avoid per-symbol heap allocation.
        let mut blend_arr = [0f64; NUM_SLOTS];
        let blend = &mut blend_arr[..ns];

        let alpha = self.mixing_weights();

        for k in 0..K {
            // Skip sub-models that require more context than we have seen yet.
            if k > self.seen {
                continue;
            }
            let (counts, total) = self.sub_entry(k);
            if total == 0 {
                // Unseen lazy context: fall back to uniform Laplace prior for
                // this sub-model.  Each slot contributes alpha[k] / ns equally.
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

        // Quantise `blend` to integers in [1, MAX_DENOM] whose sum ≤ MAX_DENOM.
        //
        // Strategy: floor(blend[s] * MAX_DENOM) guarantees sum ≤ MAX_DENOM
        // (since ∑blend = 1), then bump zeros to 1 and subtract from the
        // slot with the highest weight to compensate.
        let mut iw_arr = [0u32; NUM_SLOTS];
        let iw = &mut iw_arr[..ns];
        let mut total: u32 = 0;
        for s in 0..ns {
            let w = (blend[s] * MAX_DENOM as f64) as u32; // floor
            iw[s] = w;
            total += w;
        }

        // Fix zeros: bump to 1, then subtract from the heaviest slot.
        for s in 0..ns {
            if iw[s] == 0 {
                iw[s] = 1;
                total += 1;
            }
        }

        // Trim the heaviest slot(s) until sum ≤ MAX_DENOM.
        while total > MAX_DENOM {
            let max_idx = iw[..ns]
                .iter()
                .enumerate()
                .max_by_key(|(_, w)| *w)
                .map(|(i, _)| i)
                .unwrap();
            // The slot we are trimming must keep at least 1.
            if iw[max_idx] > 1 {
                iw[max_idx] -= 1;
                total -= 1;
            } else {
                break; // extremely degenerate case: cannot trim further
            }
        }

        // Build cumulative array.
        self.cumul[0] = 0;
        for s in 0..ns {
            self.cumul[s + 1] = self.cumul[s] + iw[s];
        }
    }

    // ── Sub-model update ──────────────────────────────────────────────────────

    /// Observes `slot` in all K sub-model tables and updates the context
    /// registers.
    fn update_sub_models(&mut self, slot: usize) {
        // Order-0.
        self.e0.observe(slot);

        // Order-1.
        self.e1[self.ctx1 as usize].observe(slot);

        // Order-2: lazy allocation.
        self.e2
            .entry(self.ctx2)
            .or_insert_with(|| SubEntry::new_laplace(self.num_slots))
            .observe(slot);

        // Order-3: lazy allocation with cap.
        if let Some(e) = self.e3.get_mut(&self.ctx3) {
            e.observe(slot);
        } else if self.e3_count < MAX_O3 {
            let ns = self.num_slots;
            let mut e = SubEntry::new_laplace(ns);
            e.observe(slot);
            self.e3.insert(self.ctx3, e);
            self.e3_count += 1;
        }

        // Order-4: lazy allocation with cap.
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

    // ── Mixer weight update ───────────────────────────────────────────────────

    /// Updates `log_alpha` using the exponential weighting rule.
    ///
    /// Sub-models that predicted `slot` with higher probability earn a higher
    /// weight increment; this is the PAQ-style "online mixture" update.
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

        // Keep log_alpha bounded to prevent float underflow for starved models.
        // Shift so the maximum is always 0.
        let max_la = self
            .log_alpha
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        for la in self.log_alpha.iter_mut() {
            *la -= max_la;
        }
    }

    // ── Context register advance ──────────────────────────────────────────────

    /// Advances all context shift registers with the new byte `b`.
    ///
    /// The order-4 key uses an FNV-inspired multiply-xor hash over the four
    /// most-recent bytes so the 32-bit key space is well distributed even for
    /// low-entropy inputs.
    #[inline]
    fn advance_contexts(&mut self, b: u8) {
        self.ctx1 = b;
        self.ctx2 = (self.ctx2 << 8) | b as u16;
        self.ctx3 = ((self.ctx3 << 8) | b as u32) & 0x00FF_FFFF;
        // FNV-1a inspired 32-bit hash accumulation.
        self.ctx4 = self.ctx4.wrapping_mul(0x0104_3C47).wrapping_add(b as u32);
        self.seen = self.seen.saturating_add(1).min(K - 1);
    }
}

// ── arithmetic_coding::Model implementation ───────────────────────────────────

impl Model for CMixModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let slot = match symbol {
            Some(&b) => {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    return Ok(0..0); // inactive byte — zero probability
                }
                s as usize
            }
            None => self.num_slots - 1, // EOF sentinel
        };
        Ok(self.cumul[slot]..self.cumul[slot + 1])
    }

    fn symbol(&self, value: u32) -> Option<u8> {
        let ns = self.num_slots;
        let slot = self.cumul[..=ns]
            .partition_point(|&c| c <= value)
            .saturating_sub(1);
        if slot == ns - 1 {
            None // EOF sentinel
        } else {
            Some(self.slot_to_byte[slot])
        }
    }

    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    fn denominator(&self) -> u32 {
        self.cumul[self.num_slots]
    }

    fn update(&mut self, symbol: Option<&u8>) {
        let slot = match symbol {
            Some(&b) => {
                let s = self.byte_to_slot[b as usize];
                if s == u16::MAX {
                    return;
                }
                s as usize
            }
            None => self.num_slots - 1,
        };

        self.update_mixer(slot);
        self.update_sub_models(slot);

        if let Some(&b) = symbol {
            self.advance_contexts(b);
        }

        self.rebuild_cumul();
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use arithmetic_coding::{Decoder, Encoder};
    use bitstream_io::{BigEndian, BitReader, BitWrite, BitWriter};
    use std::io::Cursor;

    fn roundtrip(data: &[u8]) {
        let active = {
            let mut m = [false; ALPHABET_SIZE];
            for &b in data {
                m[b as usize] = true;
            }
            m
        };

        // Compress.
        let payload = {
            let model = CMixModel::new_with_active(&active);
            let mut bw = BitWriter::endian(Vec::new(), BigEndian);
            {
                let enc = Encoder::new(model, &mut bw);
                enc.encode_all(data.iter().copied())
                    .expect("encode_all failed");
            }
            bw.byte_align().expect("byte_align failed");
            bw.into_writer()
        };

        // Decompress.
        let out: Vec<u8> = {
            let model = CMixModel::new_with_active(&active);
            let br = BitReader::endian(Cursor::new(&payload), BigEndian);
            let mut dec = Decoder::new(model, br);
            dec.decode_all()
                .collect::<Result<Vec<u8>, _>>()
                .expect("decode_all failed")
        };

        assert_eq!(data, out.as_slice(), "roundtrip mismatch");
    }

    #[test]
    fn roundtrip_short() {
        roundtrip(b"hello world");
    }

    #[test]
    fn roundtrip_repeated() {
        roundtrip(&[b'a'; 512]);
    }

    #[test]
    fn roundtrip_all_bytes() {
        let data: Vec<u8> = (0u8..=255).collect();
        roundtrip(&data);
    }

    #[test]
    fn roundtrip_binary_pattern() {
        let data: Vec<u8> = (0..1024).map(|i| (i % 3) as u8).collect();
        roundtrip(&data);
    }

    #[test]
    fn probability_sums_to_denominator() {
        let model = CMixModel::new();
        let denom = model.denominator();
        assert!(
            denom <= MAX_DENOM,
            "denominator {denom} > MAX_DENOM {MAX_DENOM}"
        );
        // Every active slot must map to a non-empty range.
        let mut prev = 0u32;
        for b in 0u8..=255 {
            let Range { start, end } = model.probability(Some(&b)).unwrap();
            assert!(end > start, "zero-width slot for byte {b}");
            assert_eq!(start, prev);
            prev = end;
        }
        let Range { start, end } = model.probability(None).unwrap();
        assert!(end > start, "EOF slot has zero width");
        assert_eq!(end, denom);
    }

    #[test]
    fn mixer_weights_shift_toward_best_model() {
        let mut model = CMixModel::new();
        let init_alpha = model.log_alpha;
        // Feed a highly predictable stream: all 'A' bytes.
        for _ in 0..200 {
            model.update(Some(&b'A'));
        }
        assert_ne!(model.log_alpha, init_alpha, "mixer weights did not change");
    }
}

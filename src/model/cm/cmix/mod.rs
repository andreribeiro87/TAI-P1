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
//! ## Credit
//!
//! The arithmetic-coding crate used for the range-coding stage is authored by
//! Jordan – <https://crates.io/crates/arithmetic-coding>.

mod impl_cmix;

use std::collections::HashMap;

use super::{build_alphabet, SubEntry, ALPHABET_SIZE};

/// Number of sub-models in the mixture.
const K: usize = 5;

/// Learning rate (η) for the exponential weighting update.
const ETA: f64 = 0.03;

/// Context-mixing model that blends orders 0–4 via online exponential weighting.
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
    /// lazily allocated, capped at [`MAX_O3`](super::MAX_O3).
    e3: HashMap<u32, SubEntry>,
    /// Order-4: keyed by a 32-bit FNV-inspired hash of the last 4 bytes,
    /// lazily allocated, capped at [`MAX_O4`](super::MAX_O4).
    e4: HashMap<u32, SubEntry>,

    /// Running counts of allocated order-3 and order-4 context entries.
    e3_count: usize,
    e4_count: usize,

    // ── Incremental context registers ─────────────────────────────────────────
    ctx1: u8,
    ctx2: u16,
    ctx3: u32,
    ctx4: u32,

    /// Number of symbols seen so far (saturates at `K - 1`).
    seen: usize,

    // ── Mixer ─────────────────────────────────────────────────────────────────
    /// Log-space mixing weights, one per sub-model.
    log_alpha: [f64; K],

    // ── Cached cumulative distribution ────────────────────────────────────────
    cumul: Vec<u32>,
}

impl CMixModel {
    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_alphabet(alphabet);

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

    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }
}

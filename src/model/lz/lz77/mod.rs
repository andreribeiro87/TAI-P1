//! LZ77-inspired probability model for arithmetic coding.
//!
//! Integrates an LZ77-style sliding-window / hash-chain match finder
//! directly into an adaptive probability model.  The "match byte" produced
//! by the match finder — the byte that previously *followed* the same
//! context in the history — is treated as an extra conditioning feature, in
//! the same spirit as LZMA's literal coder.
//!
//! ## Architecture
//!
//! ```text
//!                       ┌──────────────────────────────┐
//!  input stream ───────►│  sliding window (256 KB ring) │
//!                       │  + 3-byte hash chain          │
//!                       └───────────┬──────────────────┘
//!                                   │ match_byte  (predicted next byte)
//!                                   ▼
//!             ┌─────────────────────────────────────────┐
//!             │        three-level probability blend     │
//!             │                                         │
//!             │  L2: (match_byte, prev_byte) → counts   │  ← strongest
//!             │  L1: prev_byte              → counts   │
//!             │  L0: global Laplace fallback            │  ← weakest
//!             └──────────────────────┬──────────────────┘
//!                                    │ P(symbol)
//!                                    ▼
//!                           arithmetic coder
//! ```
//!
//! ## Match-byte semantics
//!
//! At step i the model computes a 3-byte rolling hash of the context
//! `buf[i-3..i]` and follows the hash chain into the history to find the
//! most-recently-seen position with the same 3-byte prefix.  The byte that
//! immediately *followed* that context in the past is the **match byte**:
//! LZMA's literal coder calls this the "matchByte".  If no 3-byte match is
//! found, the 2-byte hash table is consulted, and if that also misses, a
//! 1-byte context (the previous byte alone) is used.
//!
//! ## Probability blend (Method D + full exclusion)
//!
//! The same cascade used by [`PpmdModel`](super::ppmd::PpmdModel):
//!
//! ```text
//! esc_k = unique_k / (total_k + 1)          (Method D)
//! P(s)  = Σ_k  weight_k × (1 − esc_k) × count_k(s) / active_total_k
//! ```
//!
//! with full exclusion (symbols matched at level 2 do not contribute to
//! level 1 or 0).
//!
//! ## Memory layout
//!
//! | Structure             | Size                                   |
//! |-----------------------|----------------------------------------|
//! | Sliding window        | [`WINDOW_SIZE`] = 256 KB               |
//! | 3-byte hash table     | [`HASH3_SIZE`] × 4 B = 256 KB          |
//! | 3-byte hash chain     | [`WINDOW_SIZE`] × 4 B = 1 MB           |
//! | 2-byte hash table     | 64 K × 4 B = 256 KB                    |
//! | 1-byte frequency rows | 256 × [`ContextEntry`] ≈ 128 KB (N=256)|
//! | LZ context table      | ≤ 64 K × [`ContextEntry`] ≈ 32 MB      |
//! | Global entry          | [`LaplaceEntry`] ≈ 0.5 KB              |
//!
//! Total worst-case peak ≈ **34 MB** (N = 256 active bytes).
//!
//! ## Credit
//!
//! Range-coding stage: `arithmetic-coding` crate by Jordan —
//! <https://crates.io/crates/arithmetic-coding>.
//! LZ77 algorithm: Abraham Lempel & Jacob Ziv (1977).
//! LZMA literal coder: Igor Pavlov — <https://www.7-zip.org/sdk.html>.

mod impl_lz77;

use std::collections::HashMap;

use super::{build_alphabet, ALPHABET_SIZE};

// ── Window / hash parameters ─────────────────────────────────────────────────

/// Sliding-window size in bytes (must be a power of two).
///
/// 256 KB keeps peak RAM well below the 8 GB limit while capturing many
/// repetitive patterns.  Increase to `1 << 20` (1 MB) for better ratio on
/// very repetitive data at the cost of ~5× more hash-chain memory.
pub const WINDOW_SIZE: usize = 1 << 18; // 256 KB

/// Number of buckets in the primary 3-byte rolling-hash table (power of two).
const HASH3_SIZE: usize = 1 << 16; // 64 K

/// Mask derived from [`HASH3_SIZE`].
const HASH3_MASK: usize = HASH3_SIZE - 1;

/// Mask derived from [`WINDOW_SIZE`].
const WINDOW_MASK: usize = WINDOW_SIZE - 1;

/// Maximum chain-walk depth per symbol during match finding.
///
/// Deeper searches improve the match-byte hit rate at the cost of O(depth)
/// work per symbol.  64 is a good balance for most inputs.
const MAX_CHAIN_DEPTH: usize = 64;

/// Sentinel value meaning "no entry" in the hash chain.
///
/// Using `u32::MAX` keeps the chain arrays at 4 bytes/entry.
const NO_POS: u32 = u32::MAX;

/// Maximum entries in the LZ context table before new entries are silently
/// dropped (encoder and decoder skip them identically).
const MAX_LZ_CONTEXTS: usize = 65_536;

// ── Frequency entries ────────────────────────────────────────────────────────

/// Laplace-initialised global order-0 fallback entry (counts start at 1).
#[derive(Clone)]
struct LaplaceEntry {
    counts: Vec<u16>,
    total: u32,
}

impl LaplaceEntry {
    fn new(num_slots: usize) -> Self {
        Self {
            counts: vec![1u16; num_slots],
            total: num_slots as u32,
        }
    }

    fn update(&mut self, slot: usize) {
        use super::MAX_DENOM;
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

/// Non-Laplace frequency entry for the LZ context table (level 2).
///
/// `unique` tracks distinct seen slots; used for Method D escape estimation.
/// Uses `Box<[u16]>` instead of `Vec<u16>` to eliminate the surplus capacity
/// field — entries are never resized after creation.
///
/// **Level-1 (prev-byte) entries** are stored flat in [`Lz77Model`]
/// (fields `entries1_counts`, `entries1_unique`, `entries1_total`).
#[derive(Clone)]
struct ContextEntry {
    counts: Box<[u16]>,
    unique: u16,
    total: u32,
}

impl ContextEntry {
    fn new_empty(num_slots: usize) -> Self {
        Self {
            counts: vec![0u16; num_slots].into_boxed_slice(),
            unique: 0,
            total: 0,
        }
    }

    fn update(&mut self, slot: usize) {
        use super::MAX_DENOM;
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

// ── LZ77 model ───────────────────────────────────────────────────────────────

/// LZ77-inspired adaptive probability model.
///
/// Maintains a sliding-window history and a hash chain.  Before each symbol
/// is coded the model looks up the current context in the hash chain to
/// obtain a **match byte** — the byte that previously followed the same
/// 3-byte context — which conditions the probability distribution.
///
/// Construct with [`Lz77Model::new_with_active`] for both compression and
/// decompression (both sides must use the same active-byte mask).  Use
/// [`Lz77Model::new`] in unit tests.
pub struct Lz77Model {
    /// Number of coding slots = active bytes + 1 (EOF sentinel).
    pub(self) num_slots: usize,
    /// Maps raw byte value → slot index.  `u16::MAX` = inactive.
    pub(self) byte_to_slot: [u16; ALPHABET_SIZE],
    /// Maps slot index → raw byte value (length = `num_slots − 1`).
    pub(self) slot_to_byte: Vec<u8>,

    // ── Sliding window ---------------------------------------------------------
    /// Circular history buffer, size [`WINDOW_SIZE`].
    pub(self) window: Box<[u8]>,
    /// Next write position in the circular buffer.
    pub(self) window_pos: usize,
    /// Number of bytes written (capped at [`WINDOW_SIZE`] once full).
    pub(self) window_fill: usize,

    // ── Hash chain -------------------------------------------------------------
    /// `hash3_head[h]` = most-recent absolute stream position with 3-byte hash `h`.
    ///
    /// Stored as a window-relative offset: `abs_pos & WINDOW_MASK`.
    pub(self) hash3_head: Box<[u32]>,
    /// `hash3_chain[p & WINDOW_MASK]` = previous position with the same 3-byte hash.
    pub(self) hash3_chain: Box<[u32]>,
    /// `hash2_head[b1 << 8 | b0]` = most-recent window position for 2-byte context.
    pub(self) hash2_head: Box<[u32]>,

    // ── Probability tables -----------------------------------------------------
    /// Level-0: Laplace global fallback.
    pub(self) entry0: LaplaceEntry,
    /// Level-1: one contiguous allocation of `256 × num_slots` u16 values.
    ///
    /// Context `ctx` occupies indices `ctx * num_slots .. (ctx+1) * num_slots`.
    /// This replaces 256 separate `Vec<u16>` heap allocations with one block.
    pub(self) entries1_counts: Box<[u16]>,
    /// Distinct non-zero slot count per prev-byte context (length 256).
    pub(self) entries1_unique: Box<[u16]>,
    /// Sum of counts per prev-byte context (length 256).
    pub(self) entries1_total: Box<[u32]>,
    /// Level-2: LZ context table keyed by `(match_byte as u16) << 8 | prev_byte`.
    ///
    /// Lazily allocated; capped at [`MAX_LZ_CONTEXTS`] entries.
    pub(self) entries_lz: HashMap<u16, ContextEntry>,

    // ── Per-symbol state -------------------------------------------------------
    /// Absolute stream position of the symbol most recently passed to `update`.
    pub(self) stream_pos: u64,
    /// Previous byte value (used as level-1 context key).
    pub(self) prev_byte: u8,
    /// Match byte derived from the hash chain (0 when no match found).
    pub(self) match_byte: u8,
    /// Whether a valid match was found for the current position.
    pub(self) has_match: bool,

    /// Cached cumulative distribution built by [`Self::rebuild_cumul`].
    pub(self) cumul: Vec<u32>,
}

impl Lz77Model {
    /// Constructs a model covering only the bytes listed in `alphabet`.
    pub fn new_with_alphabet(alphabet: &[u8]) -> Self {
        let (byte_to_slot, slot_to_byte, num_slots) = build_alphabet(alphabet);

        let entries1_counts = vec![0u16; ALPHABET_SIZE * num_slots].into_boxed_slice();
        let entries1_unique = vec![0u16; ALPHABET_SIZE].into_boxed_slice();
        let entries1_total = vec![0u32; ALPHABET_SIZE].into_boxed_slice();

        let mut model = Self {
            num_slots,
            byte_to_slot,
            slot_to_byte,
            window: vec![0u8; WINDOW_SIZE].into_boxed_slice(),
            window_pos: 0,
            window_fill: 0,
            hash3_head: vec![NO_POS; HASH3_SIZE].into_boxed_slice(),
            hash3_chain: vec![NO_POS; WINDOW_SIZE].into_boxed_slice(),
            hash2_head: vec![NO_POS; 65536].into_boxed_slice(),
            entry0: LaplaceEntry::new(num_slots),
            entries1_counts,
            entries1_unique,
            entries1_total,
            entries_lz: HashMap::new(),
            stream_pos: 0,
            prev_byte: 0,
            match_byte: 0,
            has_match: false,
            cumul: vec![0u32; num_slots + 1],
        };
        model.rebuild_cumul();
        model
    }

    /// Constructs a model covering all 256 byte values.
    ///
    /// Intended for unit tests.  For compression / decompression use
    /// [`new_with_alphabet`](Self::new_with_alphabet).
    pub fn new() -> Self {
        let alphabet: Vec<u8> = (0u8..=255).collect();
        Self::new_with_alphabet(&alphabet)
    }
}

impl Default for Lz77Model {
    fn default() -> Self {
        Self::new()
    }
}

crate::impl_ppm_model_trait!(Lz77Model);

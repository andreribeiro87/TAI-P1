//! Helpers for detecting and exploiting structured pseudo-random byte streams.

/// Glibc's additive generator exposes a byte-level relation with these lags.
pub const GLIBC_LAG_LONG: usize = 31;
pub const GLIBC_LAG_SHORT: usize = 3;

/// Summary statistics for the lagged-byte recurrence
/// `b[n] = b[n-31] + b[n-3] + delta (mod 256)` with `delta in {0, 1}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlibcByteAnalysis {
    pub sample_len: usize,
    pub warmup_len: usize,
    pub post_warmup_len: usize,
    pub branch_zero_hits: usize,
    pub branch_one_hits: usize,
    pub misses: usize,
}

impl GlibcByteAnalysis {
    pub fn total_hits(self) -> usize {
        self.branch_zero_hits + self.branch_one_hits
    }

    pub fn hit_rate(self) -> f64 {
        if self.post_warmup_len == 0 {
            0.0
        } else {
            self.total_hits() as f64 / self.post_warmup_len as f64
        }
    }

    pub fn branch_zero_rate(self) -> f64 {
        let total_hits = self.total_hits();
        if total_hits == 0 {
            0.0
        } else {
            self.branch_zero_hits as f64 / total_hits as f64
        }
    }

    pub fn branch_one_rate(self) -> f64 {
        let total_hits = self.total_hits();
        if total_hits == 0 {
            0.0
        } else {
            self.branch_one_hits as f64 / total_hits as f64
        }
    }

    pub fn is_confident_glibc_like(self) -> bool {
        self.post_warmup_len >= 128 && self.misses == 0
    }
}

/// Returns the two byte candidates predicted by the lagged glibc-style relation.
pub fn glibc_byte_candidates(history: &[u8]) -> Option<(u8, u8)> {
    if history.len() < GLIBC_LAG_LONG {
        return None;
    }
    let last = history.len();
    let base = history[last - GLIBC_LAG_LONG].wrapping_add(history[last - GLIBC_LAG_SHORT]);
    Some((base, base.wrapping_add(1)))
}

/// Measures how strongly a byte stream follows the lagged glibc-style recurrence.
pub fn analyze_glibc_random_bytes(data: &[u8]) -> GlibcByteAnalysis {
    let warmup_len = data.len().min(GLIBC_LAG_LONG);
    let mut branch_zero_hits = 0usize;
    let mut branch_one_hits = 0usize;
    let mut misses = 0usize;

    for index in GLIBC_LAG_LONG..data.len() {
        let base = data[index - GLIBC_LAG_LONG].wrapping_add(data[index - GLIBC_LAG_SHORT]);
        let byte = data[index];
        if byte == base {
            branch_zero_hits += 1;
        } else if byte == base.wrapping_add(1) {
            branch_one_hits += 1;
        } else {
            misses += 1;
        }
    }

    GlibcByteAnalysis {
        sample_len: data.len(),
        warmup_len,
        post_warmup_len: data.len().saturating_sub(GLIBC_LAG_LONG),
        branch_zero_hits,
        branch_one_hits,
        misses,
    }
}

#[cfg(test)]
mod tests {
    use super::{GLIBC_LAG_LONG, analyze_glibc_random_bytes, glibc_byte_candidates};

    #[test]
    fn detects_exact_lagged_sequence() {
        let mut data: Vec<u8> = (0..GLIBC_LAG_LONG).map(|i| (i as u8).wrapping_mul(7)).collect();
        for index in GLIBC_LAG_LONG..256 {
            let base = data[index - GLIBC_LAG_LONG].wrapping_add(data[index - 3]);
            let delta = if index % 4 == 0 { 1 } else { 0 };
            data.push(base.wrapping_add(delta));
        }

        let analysis = analyze_glibc_random_bytes(&data);
        assert_eq!(analysis.misses, 0);
        assert_eq!(analysis.total_hits(), data.len() - GLIBC_LAG_LONG);
        assert!(analysis.is_confident_glibc_like());
    }

    #[test]
    fn rejects_non_matching_sequence() {
        let data: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let analysis = analyze_glibc_random_bytes(&data);
        assert!(analysis.misses > 0);
        assert!(!analysis.is_confident_glibc_like());
    }

    #[test]
    fn computes_next_candidates_from_history() {
        let history: Vec<u8> = (0..GLIBC_LAG_LONG).map(|i| (i as u8).wrapping_mul(11)).collect();
        let (base, plus_one) = glibc_byte_candidates(&history).unwrap();
        let expected = history[0].wrapping_add(history[GLIBC_LAG_LONG - 3]);
        assert_eq!(base, expected);
        assert_eq!(plus_one, expected.wrapping_add(1));
    }
}
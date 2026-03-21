use crate::{
    model::ALPHABET_SIZE,
    transformation::{Transformation, TransformationKind},
};

// ── Cyclic suffix-array construction ─────────────────────────────────────────

/// Builds the cyclic suffix array of `text` using prefix-doubling (O(n log n)).
///
/// Returns a `Vec<u32>` where `sa[i]` is the starting position of the `i`-th
/// lexicographically smallest cyclic rotation.
fn cyclic_suffix_array(text: &[u8]) -> Vec<u32> {
    let n = text.len();
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![0];
    }

    let mut rank: Vec<u32> = text.iter().map(|&b| b as u32).collect();
    let mut sa: Vec<u32> = (0..n as u32).collect();
    let mut tmp: Vec<u32> = vec![0; n];

    let mut gap = 1usize;
    loop {
        let rank_snap = rank.clone();
        sa.sort_unstable_by(|&a, &b| {
            let a = a as usize;
            let b = b as usize;
            let ra0 = rank_snap[a];
            let rb0 = rank_snap[b];
            if ra0 != rb0 {
                return ra0.cmp(&rb0);
            }
            rank_snap[(a + gap) % n].cmp(&rank_snap[(b + gap) % n])
        });

        tmp[sa[0] as usize] = 0;
        for i in 1..n {
            let prev = sa[i - 1] as usize;
            let cur = sa[i] as usize;
            let equal = rank_snap[cur] == rank_snap[prev]
                && rank_snap[(cur + gap) % n] == rank_snap[(prev + gap) % n];
            tmp[cur] = tmp[prev] + if equal { 0 } else { 1 };
        }
        rank.copy_from_slice(&tmp);

        if rank[sa[n - 1] as usize] as usize == n - 1 {
            break;
        }
        gap <<= 1;
        if gap >= n {
            break;
        }
    }
    sa
}

// ── Forward BWT ──────────────────────────────────────────────────────────────

/// Applies the cyclic Burrows-Wheeler Transform to `data`.
///
/// Returns `(bwt_output, primary_index)` where `primary_index` is the row in
/// the sorted rotation matrix that starts with the original text (i.e. the
/// rotation starting at position 0).
pub fn bwt_transform(data: &[u8]) -> (Vec<u8>, u32) {
    let n = data.len();
    if n == 0 {
        return (vec![], 0);
    }
    if n == 1 {
        return (data.to_vec(), 0);
    }

    let sa = cyclic_suffix_array(data);
    let primary_index = sa.iter().position(|&s| s == 0).unwrap() as u32;
    let bwt: Vec<u8> = sa
        .iter()
        .map(|&s| {
            let pos = s as usize;
            data[if pos == 0 { n - 1 } else { pos - 1 }]
        })
        .collect();
    (bwt, primary_index)
}

// ── Inverse BWT ──────────────────────────────────────────────────────────────

/// Reconstructs the original data from a cyclic BWT string and its primary index.
///
/// Uses standard LF-mapping in O(n).
pub fn bwt_inverse(bwt: &[u8], primary_index: u32) -> Vec<u8> {
    let n = bwt.len();
    if n == 0 {
        return vec![];
    }

    let pi = primary_index as usize;

    let mut cnt = [0u32; ALPHABET_SIZE];
    for &b in bwt {
        cnt[b as usize] += 1;
    }

    let mut c = [0u32; ALPHABET_SIZE + 1];
    for i in 0..ALPHABET_SIZE {
        c[i + 1] = c[i] + cnt[i];
    }

    let mut occ = [0u32; ALPHABET_SIZE];
    let mut lf = vec![0u32; n];
    for (i, &b) in bwt.iter().enumerate() {
        let b = b as usize;
        lf[i] = c[b] + occ[b];
        occ[b] += 1;
    }

    let mut result = vec![0u8; n];
    let mut pos = pi;
    for j in (0..n).rev() {
        result[j] = bwt[pos];
        pos = lf[pos] as usize;
    }
    result
}

pub struct BwtM03Transformation {}

impl Transformation for BwtM03Transformation {
    fn kind(&self) -> TransformationKind {
        TransformationKind::BwtM03
    }

    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>) {
        let (bwt, pi) = bwt_transform(data);
        (Some(bwt), pi.to_le_bytes().to_vec())
    }

    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8> {
        assert!(
            extra.len() >= 4,
            "BwtM03: extra_data must be at least 4 bytes"
        );
        let pi = u32::from_le_bytes([extra[0], extra[1], extra[2], extra[3]]);
        bwt_inverse(&data, pi)
    }

    fn extra_data_size(&self) -> usize {
        4
    }
}

//! MLP feature computation for transform selection.

use std::collections::HashMap;

use super::REORDER_INPUT_DIM;

/// Compute the 38-dimensional feature vector for the trained MLP.
///
/// Features match the Python training pipeline exactly.
pub fn compute_mlp_features(data: &[u8]) -> [f32; REORDER_INPUT_DIM] {
    let n = data.len() as f32;
    if n == 0.0 {
        return [0.0; REORDER_INPUT_DIM];
    }

    let mut feat = [0.0f32; REORDER_INPUT_DIM];

    let mut hist = [0u32; 256];
    for &b in data {
        hist[b as usize] += 1;
    }

    let mut entropy = 0.0f64;
    for &c in &hist {
        if c > 0 {
            let p = c as f64 / data.len() as f64;
            entropy -= p * p.log2();
        }
    }
    feat[0] = entropy as f32 / 8.0;

    let mut run_bytes = 0u32;
    let mut i = 0;
    while i < data.len() {
        let mut j = i + 1;
        while j < data.len() && data[j] == data[i] {
            j += 1;
        }
        if j - i >= 2 {
            run_bytes += (j - i) as u32;
        }
        i = j;
    }
    feat[1] = run_bytes as f32 / n;

    let mean = data.len() as f64 / 256.0;
    let var: f64 = hist
        .iter()
        .map(|&c| {
            let d = c as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / 256.0;
    feat[2] = (var.sqrt() / (data.len() as f64)).min(1.0) as f32;

    let sample_step = (data.len() / 1024).max(1);
    let mut bigram_hist = [0u32; 256];
    for idx in (0..data.len().saturating_sub(1)).step_by(sample_step) {
        bigram_hist[data[idx] as usize] += 1;
    }
    let bmean = bigram_hist.iter().sum::<u32>() as f64 / 256.0;
    let bvar: f64 = bigram_hist
        .iter()
        .map(|&c| {
            let d = c as f64 - bmean;
            d * d
        })
        .sum::<f64>()
        / 256.0;
    feat[3] = (bvar.sqrt() / (data.len() as f64 / sample_step as f64)).min(1.0) as f32;

    let ascii = data
        .iter()
        .filter(|&&b| (b >= 32 && b < 127) || b == b'\n' || b == b'\t' || b == b'\r')
        .count();
    feat[4] = ascii as f32 / n;

    let unique = hist.iter().filter(|&&c| c > 0).count();
    let max_e = (unique as f64).log2();
    let e_ratio = if max_e > 0.0 { entropy / max_e } else { 1.0 };
    feat[5] = (feat[1] as f64 * (1.0 - e_ratio)) as f32;

    feat[6] = hist[0] as f32 / n;

    let high = data.iter().filter(|&&b| b >= 128).count();
    feat[7] = high as f32 / n;

    feat[8] = unique as f32 / 256.0;
    feat[9] = 1.0 - feat[8];
    feat[10] = data[0] as f32 / 255.0;
    feat[11] = data[data.len() - 1] as f32 / 255.0;

    for bin in 0..4 {
        let count: u32 = hist[bin * 64..(bin + 1) * 64].iter().sum();
        feat[12 + bin] = count as f32 / n;
    }

    for bin in 0..8 {
        let count: u32 = hist[bin * 32..(bin + 1) * 32].iter().sum();
        feat[16 + bin] = count as f32 / n;
    }

    let mut longest_run = 0u32;
    i = 0;
    while i < data.len() {
        let mut j = i + 1;
        while j < data.len() && data[j] == data[i] {
            j += 1;
        }
        longest_run = longest_run.max((j - i) as u32);
        i = j;
    }
    feat[24] = (longest_run as f32 / n).min(1.0);
    feat[25] = unique as f32 / 256.0;

    let byte_sum: u64 = data.iter().map(|&b| b as u64).sum();
    let byte_mean = byte_sum as f32 / n;
    feat[26] = byte_mean / 255.0;
    let byte_var: f32 = data
        .iter()
        .map(|&b| {
            let d = b as f32 - byte_mean;
            d * d
        })
        .sum::<f32>()
        / n;
    feat[27] = (byte_var.sqrt() / 255.0).min(1.0);
    feat[28] = (*data.iter().min().unwrap()) as f32 / 255.0;
    feat[29] = (*data.iter().max().unwrap()) as f32 / 255.0;
    feat[30] = (n.log2() / 25.0).min(1.0);

    let mut num_runs = 0u32;
    i = 0;
    while i < data.len() {
        let mut j = i + 1;
        while j < data.len() && data[j] == data[i] {
            j += 1;
        }
        num_runs += 1;
        i = j;
    }
    feat[31] = num_runs as f32 / n;

    {
        let mut bigram = [[0u32; 256]; 256];
        for w in data.windows(2) {
            bigram[w[0] as usize][w[1] as usize] += 1;
        }
        let n_pairs = (data.len() - 1) as f64;
        if n_pairs > 0.0 {
            let mut h_joint = 0.0f64;
            let mut context_counts = [0u32; 256];
            for a in 0..256 {
                for b in 0..256 {
                    let c = bigram[a][b];
                    if c > 0 {
                        let p = c as f64 / n_pairs;
                        h_joint -= p * p.log2();
                        context_counts[a] += c;
                    }
                }
            }
            let mut h_context = 0.0f64;
            for &c in &context_counts {
                if c > 0 {
                    let p = c as f64 / n_pairs;
                    h_context -= p * p.log2();
                }
            }
            feat[32] = ((h_joint - h_context) / 8.0) as f32;
        }
    }

    {
        let n_tri = data.len().saturating_sub(2);
        if n_tri > 0 {
            let mut tri_counts: HashMap<(u8, u8, u8), u32> = HashMap::new();
            let mut bi_counts: HashMap<(u8, u8), u32> = HashMap::new();
            for w in data.windows(3) {
                *tri_counts.entry((w[0], w[1], w[2])).or_insert(0) += 1;
            }
            for w in data.windows(2) {
                *bi_counts.entry((w[0], w[1])).or_insert(0) += 1;
            }
            let n_tri_f = n_tri as f64;
            let n_bi_f = (data.len() - 1) as f64;
            let mut h_tri = 0.0f64;
            for &c in tri_counts.values() {
                let p = c as f64 / n_tri_f;
                h_tri -= p * p.log2();
            }
            let mut h_bi = 0.0f64;
            for &c in bi_counts.values() {
                let p = c as f64 / n_bi_f;
                h_bi -= p * p.log2();
            }
            feat[33] = ((h_tri - h_bi) / 8.0) as f32;
        }
    }

    // feat[34]: H1/H0 ratio
    let h0 = entropy;
    let h1 = feat[32] as f64 * 8.0;
    feat[34] = if h0 > 1e-9 {
        (h1 / h0).min(1.0) as f32
    } else {
        1.0
    };
    // feat[35]: H2/H1 ratio
    let h2 = feat[33] as f64 * 8.0;
    feat[35] = if h1 > 1e-9 {
        (h2 / h1).min(1.0) as f32
    } else {
        1.0
    };

    // feat[36..37]: LZ77 match features
    {
        let window: usize = 4096;
        let min_match: usize = 3;
        let mut matched_bytes: u64 = 0;
        let mut total_match_length: u64 = 0;
        let mut match_count: u64 = 0;
        let mut pos: usize = 0;

        while pos < data.len() {
            let mut best_length: usize = 0;
            let search_start = pos.saturating_sub(window);

            for j in search_start..pos {
                let mut length: usize = 0;
                while pos + length < data.len()
                    && length < 258
                    && j + length < pos
                    && data[j + length] == data[pos + length]
                {
                    length += 1;
                }
                if length > best_length {
                    best_length = length;
                }
            }

            if best_length >= min_match {
                matched_bytes += best_length as u64;
                total_match_length += best_length as u64;
                match_count += 1;
                pos += best_length;
            } else {
                pos += 1;
            }
        }

        feat[36] = matched_bytes as f32 / n;
        feat[37] = if match_count > 0 {
            ((total_match_length as f32 / match_count as f32) / 256.0).min(1.0)
        } else {
            0.0
        };
    }

    feat
}

pub fn extract_mlp_features(data: &[u8]) -> [f32; REORDER_INPUT_DIM] {
    compute_mlp_features(data)
}

pub const XGB_REORDER_INPUT_DIM: usize = 48;

pub fn compute_xgb_reorder_features(data: &[u8]) -> [f32; XGB_REORDER_INPUT_DIM] {
    let base = compute_mlp_features(data);
    let mut feat = [0.0f32; XGB_REORDER_INPUT_DIM];
    feat[..REORDER_INPUT_DIM].copy_from_slice(&base);

    if data.len() < 2 {
        return feat;
    }

    // feat[38]: delta_entropy_ratio
    {
        let mut delta_hist = [0u32; 256];
        for w in data.windows(2) {
            let d = w[1].wrapping_sub(w[0]);
            delta_hist[d as usize] += 1;
        }
        let n_deltas = (data.len() - 1) as f64;
        let mut delta_entropy = 0.0f64;
        for &c in &delta_hist {
            if c > 0 {
                let p = c as f64 / n_deltas;
                delta_entropy -= p * p.log2();
            }
        }
        let mut orig_entropy = 0.0f64;
        let mut hist = [0u32; 256];
        for &b in data {
            hist[b as usize] += 1;
        }
        for &c in &hist {
            if c > 0 {
                let p = c as f64 / data.len() as f64;
                orig_entropy -= p * p.log2();
            }
        }
        feat[38] = if orig_entropy > 1e-9 {
            ((delta_entropy / orig_entropy).min(2.0) / 2.0) as f32
        } else {
            1.0
        };
    }

    // feat[39]: autocorrelation_lag1
    {
        let byte_sum: f64 = data.iter().map(|&b| b as f64).sum();
        let mean = byte_sum / data.len() as f64;
        let var: f64 =
            data.iter().map(|&b| (b as f64 - mean).powi(2)).sum::<f64>() / data.len() as f64;
        if var > 1e-9 {
            let mut cov = 0.0f64;
            for w in data.windows(2) {
                cov += (w[0] as f64 - mean) * (w[1] as f64 - mean);
            }
            cov /= (data.len() - 1) as f64;
            feat[39] = ((cov / var).clamp(-1.0, 1.0) * 0.5 + 0.5) as f32;
        } else {
            feat[39] = 1.0;
        }
    }

    // feat[40]: bigram_gini
    {
        let max_bigrams = 65536;
        let mut bigram_counts = vec![0u32; max_bigrams];
        for w in data.windows(2) {
            let idx = (w[0] as usize) * 256 + w[1] as usize;
            bigram_counts[idx] += 1;
        }
        let mut nonzero: Vec<f64> = bigram_counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| c as f64)
            .collect();
        if nonzero.len() > 1 {
            nonzero.sort_by(|a, b| a.total_cmp(b));
            let total: f64 = nonzero.iter().sum();
            let n_nz = nonzero.len() as f64;
            let mut gini_sum = 0.0f64;
            for (i, &val) in nonzero.iter().enumerate() {
                gini_sum += (2.0 * (i as f64 + 1.0) - n_nz - 1.0) * val;
            }
            feat[40] = (gini_sum / (n_nz * total)).max(0.0).min(1.0) as f32;
        }
    }

    // feat[41]: chi_squared_uniform
    {
        let mut hist = [0u32; 256];
        for &b in data {
            hist[b as usize] += 1;
        }
        let expected = data.len() as f64 / 256.0;
        let chi_sq: f64 = hist
            .iter()
            .map(|&c| {
                let d = c as f64 - expected;
                d * d / expected
            })
            .sum();
        feat[41] = (chi_sq / (256.0 * data.len() as f64)).min(1.0) as f32;
    }

    // feat[42]: nibble_entropy_ratio
    {
        let mut lo_hist = [0u32; 16];
        let mut full_entropy = 0.0f64;
        let mut full_hist = [0u32; 256];
        for &b in data {
            lo_hist[(b & 0x0F) as usize] += 1;
            full_hist[b as usize] += 1;
        }
        for &c in &full_hist {
            if c > 0 {
                let p = c as f64 / data.len() as f64;
                full_entropy -= p * p.log2();
            }
        }
        let mut lo_entropy = 0.0f64;
        for &c in &lo_hist {
            if c > 0 {
                let p = c as f64 / data.len() as f64;
                lo_entropy -= p * p.log2();
            }
        }
        feat[42] = if full_entropy > 1e-9 {
            (lo_entropy / full_entropy).min(1.0) as f32
        } else {
            1.0
        };
    }

    // feat[43]: zero_block_ratio
    {
        let block_count = data.len() / 8;
        if block_count > 0 {
            let mut zero_blocks = 0u32;
            for chunk in data.chunks_exact(8) {
                if chunk.iter().all(|&b| b == 0) {
                    zero_blocks += 1;
                }
            }
            feat[43] = zero_blocks as f32 / block_count as f32;
        }
    }

    // feat[44]: word_boundary_density
    {
        let mut boundaries = 0u32;
        for w in data.windows(2) {
            let a_alpha = w[0].is_ascii_alphanumeric();
            let b_space = w[1] == b' ' || w[1] == b'\t' || w[1] == b'\n' || w[1] == b'\r';
            let a_space = w[0] == b' ' || w[0] == b'\t' || w[0] == b'\n' || w[0] == b'\r';
            let b_alpha = w[1].is_ascii_alphanumeric();
            if (a_alpha && b_space) || (a_space && b_alpha) {
                boundaries += 1;
            }
        }
        feat[44] = boundaries as f32 / (data.len() - 1) as f32;
    }

    // feat[45]: byte_range_normalized
    {
        let min_b = *data.iter().min().unwrap() as f32;
        let max_b = *data.iter().max().unwrap() as f32;
        feat[45] = (max_b - min_b) / 255.0;
    }

    // feat[46]: sorted_freq_entropy
    {
        let mut hist = [0u32; 256];
        for &b in data {
            hist[b as usize] += 1;
        }
        let mut freqs: Vec<f64> = hist
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| c as f64 / data.len() as f64)
            .collect();
        freqs.sort_by(|a, b| b.total_cmp(a));
        let mut s_entropy = 0.0f64;
        let k = freqs.len() as f64;
        if k > 1.0 {
            for (i, &p) in freqs.iter().enumerate() {
                let rank_p = (i as f64 + 1.0) / k;
                if rank_p > 0.0 && rank_p < 1.0 {
                    s_entropy -= p * rank_p.log2();
                }
            }
        }
        feat[46] = (s_entropy / 8.0).min(1.0) as f32;
    }

    // feat[47]: stride2_equality_ratio
    {
        if data.len() >= 3 {
            let mut equal = 0u32;
            for i in 0..data.len() - 2 {
                if data[i] == data[i + 2] {
                    equal += 1;
                }
            }
            feat[47] = equal as f32 / (data.len() - 2) as f32;
        }
    }

    feat
}

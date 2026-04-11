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

//! Block feature extraction for transform selection.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockType {
    Text,
    Binary,
    Mixed,
    Numerical,
    Repetitive,
}

#[derive(Debug, Clone)]
pub struct BlockFeatures {
    pub entropy: f64,
    pub histogram_variance: f64,
    pub run_density: f64,
    pub zero_density: f64,
    pub bwt_benefit_estimate: f64,
    pub text_ratio: f64,
    pub repetition_ratio: f64,
    pub block_type: BlockType,
}

impl BlockFeatures {
    pub fn extract(data: &[u8]) -> Self {
        if data.is_empty() {
            return Self {
                entropy: 0.0,
                histogram_variance: 0.0,
                run_density: 0.0,
                zero_density: 0.0,
                bwt_benefit_estimate: 0.0,
                text_ratio: 1.0,
                repetition_ratio: 0.0,
                block_type: BlockType::Text,
            };
        }

        let entropy = Self::compute_entropy(data);
        let histogram = Self::compute_histogram(data);
        let histogram_variance = Self::compute_histogram_variance(&histogram);
        let run_density = Self::compute_run_density(data);
        let zero_density = histogram[0] as f64 / data.len() as f64;
        let text_ratio = Self::compute_text_ratio(data);
        let repetition_ratio = Self::compute_repetition_ratio(data);
        let bwt_benefit_estimate = Self::estimate_bwt_benefit(data, &histogram);
        let block_type =
            Self::classify_block_type(entropy, text_ratio, run_density, repetition_ratio);

        Self {
            entropy,
            histogram_variance,
            run_density,
            zero_density,
            bwt_benefit_estimate,
            text_ratio,
            repetition_ratio,
            block_type,
        }
    }

    pub fn compute_entropy(data: &[u8]) -> f64 {
        let hist = Self::compute_histogram(data);
        let total = data.len() as f64;

        let mut entropy = 0.0;
        for &count in &hist {
            if count > 0 {
                let p = count as f64 / total;
                entropy -= p * p.log2();
            }
        }
        entropy
    }

    pub fn compute_histogram(data: &[u8]) -> [usize; 256] {
        let mut hist = [0usize; 256];
        for &b in data {
            hist[b as usize] += 1;
        }
        hist
    }

    fn compute_histogram_variance(hist: &[usize; 256]) -> f64 {
        let n = hist.len() as f64;
        let mean = hist.iter().sum::<usize>() as f64 / n;
        hist.iter()
            .map(|&count| {
                let d = count as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n
    }

    fn compute_run_density(data: &[u8]) -> f64 {
        if data.len() < 2 {
            return 0.0;
        }

        let mut runs = 1;
        for i in 1..data.len() {
            if data[i] != data[i - 1] {
                runs += 1;
            }
        }

        1.0 - (runs as f64 / data.len() as f64)
    }

    fn compute_text_ratio(data: &[u8]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }

        let text_chars = data
            .iter()
            .filter(|&&b| b >= 32 && b < 127 || b == b'\n' || b == b'\t' || b == b'\r')
            .count();

        text_chars as f64 / data.len() as f64
    }

    fn compute_repetition_ratio(data: &[u8]) -> f64 {
        if data.len() < 256 {
            return 0.0;
        }

        let hist = Self::compute_histogram(data);
        let unique = hist.iter().filter(|&&c| c > 0).count();
        1.0 - (unique as f64 / 256.0)
    }

    fn estimate_bwt_benefit(data: &[u8], hist: &[usize; 256]) -> f64 {
        let unique_symbols = hist.iter().filter(|&&c| c > 0).count();
        let run_density = Self::compute_run_density(data);
        let entropy = Self::compute_entropy(data);
        let max_entropy = (unique_symbols as f64).log2();
        let entropy_ratio = if max_entropy > 0.0 {
            entropy / max_entropy
        } else {
            1.0
        };

        run_density * (1.0 - entropy_ratio)
    }

    fn classify_block_type(
        _entropy: f64,
        text_ratio: f64,
        run_density: f64,
        repetition_ratio: f64,
    ) -> BlockType {
        if repetition_ratio > 0.7 {
            return BlockType::Repetitive;
        }

        if text_ratio > 0.9 {
            return BlockType::Text;
        }

        if text_ratio < 0.3 {
            return BlockType::Binary;
        }

        if run_density > 0.5 {
            return BlockType::Numerical;
        }

        BlockType::Mixed
    }
}

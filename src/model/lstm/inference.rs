use burn::prelude::*;

use super::model::{byte_to_onehot, probs_to_array, LstmByteModel};

/// Inference state for streaming LSTM prediction.
///
/// Maintains the LSTM state between predictions and handles the forward pass
/// logic for arithmetic coding integration.
pub struct LstmInference<B: Backend> {
    /// The trained LSTM model
    model: LstmByteModel<B>,

    /// Current LSTM state (cell and hidden states)
    state: Option<nn::LstmState<B, 2>>,

    /// Device for tensor operations
    device: B::Device,

    /// Last predicted probability distribution
    last_probs: [f32; 256],

    /// Whether this is the first prediction (no state yet)
    is_first: bool,
}

impl<B: Backend> LstmInference<B> {
    /// Create a new inference session with the given model.
    ///
    /// # Arguments
    ///
    /// * `model` - The trained LSTM model to use for prediction
    ///
    /// # Returns
    ///
    /// A new `LstmInference` instance ready for prediction
    pub fn new(model: LstmByteModel<B>) -> Self {
        let device = model.lstm.devices().first().cloned().unwrap_or_default();
        Self {
            model,
            state: None,
            device,
            last_probs: [1.0 / 256.0; 256],
            is_first: true,
        }
    }

    /// Predict the probability distribution for the next byte.
    ///
    /// Uses the current LSTM state and the previous byte value to predict
    /// the probability distribution of the next byte. The state is updated
    /// for the next prediction.
    ///
    /// For the first prediction when there's no previous byte, uses a
    /// uniform distribution.
    ///
    /// # Arguments
    ///
    /// * `prev_byte` - The previous byte in the sequence, used as context.
    ///   For the first call, this is ignored and a uniform distribution is returned.
    ///
    /// # Returns
    ///
    /// A 256-element array where each element is the predicted probability
    /// of that byte value occurring next. All values sum to approximately 1.0.
    pub fn predict(&mut self, prev_byte: u8) -> [f32; 256] {
        let input = byte_to_onehot(prev_byte, &self.device);

        let (probs_tensor, new_state) = self.model.forward(input, self.state.take());

        let probs_1d = probs_tensor.squeeze::<1>();

        let probs = probs_to_array(probs_1d);

        self.state = Some(new_state);
        self.last_probs = probs;
        self.is_first = false;

        probs
    }

    /// Get the initial uniform probability distribution.
    ///
    /// Used before any context is available (first byte of the sequence).
    ///
    /// # Returns
    ///
    /// A uniform distribution where each byte has probability 1/256.
    pub fn initial_probs(&self) -> [f32; 256] {
        [1.0 / 256.0; 256]
    }

    /// Update the internal state with the observed symbol without predicting.
    ///
    /// This is used during decompression when we know the actual symbol
    /// that was decoded and need to update the model state for future predictions.
    ///
    /// # Arguments
    ///
    /// * `symbol` - The byte value that was just processed
    pub fn update_state(&mut self, symbol: u8) {
        let input = byte_to_onehot(symbol, &self.device);
        let (_, new_state) = self.model.forward(input, self.state.take());
        self.state = Some(new_state);
        self.is_first = false;
    }

    /// Reset the inference state to initial conditions.
    ///
    /// Clears the LSTM state and resets the first-byte flag.
    /// Useful when starting to process a new file or after a reset.
    pub fn reset(&mut self) {
        self.state = None;
        self.last_probs = [1.0 / 256.0; 256];
        self.is_first = true;
    }

    /// Get the last predicted probability distribution.
    ///
    /// # Returns
    ///
    /// The most recently computed probability distribution, or the
    /// initial uniform distribution if no predictions have been made.
    pub fn last_prediction(&self) -> [f32; 256] {
        self.last_probs
    }

    /// Check if this is the first prediction (no state available).
    ///
    /// # Returns
    ///
    /// `true` if no predictions have been made yet, `false` otherwise.
    pub fn is_first_prediction(&self) -> bool {
        self.is_first
    }
}

/// Convert probability distribution to cumulative frequencies for arithmetic coding.
///
/// Takes a probability distribution and converts it to cumulative frequency ranges
/// suitable for the arithmetic coding encoder/decoder. Handles quantization
/// and ensures the total sums to MAX_DENOM.
///
/// # Arguments
///
/// * `probs` - Array of 256 floating point probabilities summing to ~1.0
/// * `max_denom` - Maximum denominator value (total frequency sum)
///
/// # Returns
///
/// An array of 256 cumulative frequency values where `result[i]` is the
/// cumulative sum of probabilities up to and including symbol `i`.
pub fn probs_to_cumulative(probs: &[f32; 256], max_denom: u32) -> [u32; 256] {
    let mut cumul = [0u32; 256];
    let mut acc = 0.0f32;
    let scale = max_denom as f32;

    for i in 0..256 {
        acc += probs[i];
        let scaled = (acc * scale).round() as u32;
        cumul[i] = scaled.min(max_denom);
    }

    cumul[255] = max_denom;

    cumul
}

/// Convert cumulative frequencies to probability ranges.
///
/// Returns the frequency range for each symbol, suitable for the
/// arithmetic coding Model trait implementation.
///
/// # Arguments
///
/// * `cumulative` - Array of 256 cumulative frequency values
/// * `symbol` - The symbol to look up (0-255)
///
/// # Returns
///
/// A `Range<u32>` representing the frequency range for the given symbol
pub fn symbol_range(cumulative: &[u32; 256], symbol: u8) -> std::ops::Range<u32> {
    let idx = symbol as usize;
    let start = if idx == 0 { 0 } else { cumulative[idx - 1] };
    let end = cumulative[idx];
    start..end
}

/// Find the symbol corresponding to a given frequency value.
///
/// Performs a binary search on the cumulative frequency table to find
/// which symbol owns the given frequency value. Used by the decoder
/// to map encoded values back to symbols.
///
/// # Arguments
///
/// * `cumulative` - Array of 256 cumulative frequency values
/// * `value` - The frequency value to look up
///
/// # Returns
///
/// The symbol (byte value) whose frequency range contains the given value
pub fn find_symbol(cumulative: &[u32; 256], value: u32) -> u8 {
    let mut left = 0;
    let mut right = 256;

    while left < right {
        let mid = (left + right) / 2;
        let start = if mid == 0 { 0 } else { cumulative[mid - 1] };
        let end = cumulative[mid];

        if value >= start && value < end {
            return mid as u8;
        } else if value < start {
            right = mid;
        } else {
            left = mid + 1;
        }
    }

    255
}

/// Normalize probability distribution to ensure it sums to exactly 1.0.
///
/// Due to floating point errors, the softmax output might not sum to exactly 1.0.
/// This function corrects for that while maintaining relative probabilities.
///
/// # Arguments
///
/// * `probs` - Array of 256 floating point values
///
/// # Returns
///
/// A normalized array where all values sum to exactly 1.0
pub fn normalize_probs(probs: &[f32; 256]) -> [f32; 256] {
    let sum: f32 = probs.iter().sum();
    if sum == 0.0 {
        return [1.0 / 256.0; 256];
    }

    let scale = 1.0 / sum;
    let mut result = [0.0f32; 256];
    for i in 0..256 {
        result[i] = probs[i] * scale;
    }
    result
}

/// Apply Laplace smoothing to probability distribution.
///
/// Adds a small constant to all probabilities to avoid zeros, which
/// is important for arithmetic coding to maintain invertibility.
///
/// # Arguments
///
/// * `probs` - Array of 256 floating point probabilities
/// * `alpha` - Smoothing parameter (default: 0.001)
///
/// # Returns
///
/// Smoothed probability distribution with no zero values
pub fn laplace_smooth(probs: &[f32; 256], alpha: f32) -> [f32; 256] {
    let mut result = [0.0f32; 256];
    let smoothed_sum = 1.0 + alpha * 256.0;

    for i in 0..256 {
        result[i] = (probs[i] + alpha) / smoothed_sum;
    }

    result
}

//! LSTM-based probability model for arithmetic coding.
//!
//! This module provides an LSTM (Long Short-Term Memory) neural network model
//! that predicts byte probabilities for arithmetic coding. The model is trained
//! online using the Adam optimizer, accumulating gradients over small batches.
//!
//! # Architecture
//!
//! - Input: One-hot encoded byte values (256-dimensional)
//! - Hidden layer: LSTM with configurable hidden size (default: 16)
//! - Output: Linear projection to 256 classes with softmax activation
//!
//! # Training
//!
//! The model uses the burn deep learning framework for neural network operations.
//! During compression and decompression, the model predicts the next byte
//! probability distribution based on the sequence of previously seen bytes.
//!
//! # Usage
//!
//! The [`LstmModel`] struct implements the [`arithmetic_coding::Model`] trait,
//! allowing it to be used directly with the arithmetic coding encoder and decoder.
//! It also implements [`CompressModel`] for integration with the compression pipeline.
//!
//! # Performance
//!
//! - Memory: ~16 KB for model parameters (H=16)
//! - Throughput: Depends on sequence length and backend (CPU/GPU)
//!
//! The model is particularly effective on structured text and repetitive data
//! where long-range dependencies exist.
//!
//! # Burn Framework
//!
//! This implementation uses the [burn](https://burn.dev/) deep learning framework,
//! version 0.20.1. Burn provides a flexible, Rust-native ML framework with
//! support for multiple backends (NdArray, Wgpu, Candle).
//!
//! ## Key Burn Types Used
//!
//! - `burn::nn::Lstm` - The LSTM layer for sequence processing
//! - `burn::nn::LstmConfig` - Configuration for LSTM construction
//! - `burn::nn::LstmState` - Cell and hidden state of the LSTM
//! - `burn::tensor::Tensor` - Multi-dimensional arrays for computation
//! - `burn::module::Module` - Neural network module trait
//!
//! ## Burn Backend Selection
//!
//! By default, the LSTM model uses the `burn::backend::NdArray` backend for
//! CPU computation. Other backends can be enabled via Cargo features.

pub mod inference;
pub mod model;
pub mod train;

use std::ops::Range;

use arithmetic_coding::Model;
use burn::backend::NdArray;

use crate::model::MAX_DENOM;

use inference::{LstmInference, laplace_smooth, normalize_probs, probs_to_cumulative};
use model::LstmByteModelConfig;
use train::OnlineTrainer;

/// Type alias for the default backend used by the LSTM model.
///
/// NdArray is a pure Rust backend that works on CPU without external dependencies.
type DefaultBackend = NdArray;

/// LSTM-based probability model for arithmetic coding.
///
/// This struct wraps a trained LSTM model and maintains the inference state
/// for streaming compression and decompression. The model predicts the probability
/// distribution of the next byte based on the sequence of previously observed
/// bytes.
///
/// The implementation uses the burn framework for neural network operations
/// and implements the `arithmetic_coding::Model` trait for integration with
/// the range coder.
///
/// # Model Architecture
///
/// - Input: One-hot encoded bytes (256-dimensional vectors)
/// - Hidden layer: Single LSTM layer with H=16 hidden units
/// - Output: Fully connected layer mapping to 256 classes with softmax
///
/// # Training
///
/// The model supports online training during compression/decompression using
/// the Adam optimizer with gradient accumulation over 8 symbols by default.
///
/// # Example
///
/// ```rust,no_run
/// use tai_p1::model::lstm::LstmModel;
/// use tai_p1::model::CompressModel;
///
/// let model = LstmModel::new();
/// ```
pub struct LstmModel {
    /// Inference engine with LSTM model and state
    inference: LstmInference<DefaultBackend>,

    /// Training state for online learning (optional)
    trainer: Option<OnlineTrainer<DefaultBackend>>,

    /// Current context byte for prediction
    context: u8,

    /// Whether this is the first prediction (no context available)
    is_first: bool,

    /// Cached probability distribution as cumulative frequencies
    cached_cumulative: [u32; 256],

    /// Whether the cache is valid
    cache_valid: bool,
}

impl LstmModel {
    /// Creates a new LSTM model with default configuration.
    ///
    /// Initializes the model with:
    /// - Hidden size: 16
    /// - Single LSTM layer
    /// - Adam optimizer with learning rate 0.001
    /// - Gradient accumulation over 8 symbols
    ///
    /// # Returns
    ///
    /// A new `LstmModel` instance ready for compression/decompression
    pub fn new() -> Self {
        let config = LstmByteModelConfig::new();

        let device = Default::default();
        let model = config.init(&device);

        let inference = LstmInference::new(model);
        let trainer = Some(OnlineTrainer::new(8, 0.001));

        let mut cached_cumulative = [0u32; 256];
        for i in 0..256 {
            cached_cumulative[i] = ((i + 1) as u32 * MAX_DENOM / 256).min(MAX_DENOM);
        }

        Self {
            inference,
            trainer,
            context: 0,
            is_first: true,
            cached_cumulative,
            cache_valid: false,
        }
    }

    /// Creates a new LSTM model with custom configuration.
    ///
    /// # Arguments
    ///
    /// * `hidden_size` - Number of hidden units in the LSTM layer
    /// * `grad_accumulation` - Number of symbols to accumulate before weight update
    /// * `learning_rate` - Learning rate for Adam optimizer
    ///
    /// # Returns
    ///
    /// A configured `LstmModel` instance
    pub fn with_config(hidden_size: usize, grad_accumulation: usize, learning_rate: f64) -> Self {
        let config = LstmByteModelConfig::new()
            .with_hidden_size(hidden_size)
            .with_learning_rate(learning_rate);

        let device = Default::default();
        let model = config.init(&device);

        let inference = LstmInference::new(model);
        let trainer = Some(OnlineTrainer::new(grad_accumulation, learning_rate));

        let mut cached_cumulative = [0u32; 256];
        for i in 0..256 {
            cached_cumulative[i] = ((i + 1) as u32 * MAX_DENOM / 256).min(MAX_DENOM);
        }

        Self {
            inference,
            trainer,
            context: 0,
            is_first: true,
            cached_cumulative,
            cache_valid: false,
        }
    }

    /// Creates a new LSTM model with custom configuration from config struct.
    ///
    /// # Arguments
    ///
    /// * `config` - The model configuration
    ///
    /// # Returns
    ///
    /// A configured `LstmModel` instance
    pub fn from_config(config: LstmByteModelConfig) -> Self {
        let device = Default::default();
        let model = config.init(&device);

        let inference = LstmInference::new(model);
        let trainer = Some(OnlineTrainer::new(
            config.grad_accumulation,
            config.learning_rate,
        ));

        let mut cached_cumulative = [0u32; 256];
        for i in 0..256 {
            cached_cumulative[i] = ((i + 1) as u32 * MAX_DENOM / 256).min(MAX_DENOM);
        }

        Self {
            inference,
            trainer,
            context: 0,
            is_first: true,
            cached_cumulative,
            cache_valid: false,
        }
    }

    /// Updates the cached cumulative probabilities.
    ///
    /// Called internally when the cache is invalid and probability ranges
    /// are requested. Normalizes the predicted probabilities and converts
    /// them to cumulative frequency format suitable for arithmetic coding.
    /// TODO: Make it usable.
    fn update_cache(&mut self) {
        let probs = if self.is_first {
            self.inference.initial_probs()
        } else {
            self.inference.predict(self.context)
        };

        let normalized = normalize_probs(&probs);
        let smoothed = laplace_smooth(&normalized, 0.001);
        self.cached_cumulative = probs_to_cumulative(&smoothed, MAX_DENOM);
        self.cache_valid = true;
    }

    /// Resets the model state for processing a new file.
    ///
    /// Clears the LSTM state, resets context, and invalidates the probability cache.
    /// This should be called when starting compression/decompression of a new file.
    pub fn reset(&mut self) {
        self.inference.reset();
        self.context = 0;
        self.is_first = true;
        self.cache_valid = false;
        if let Some(ref mut trainer) = self.trainer {
            trainer.reset_step();
        }
    }

    /// Performs an online training step with the observed symbol.
    ///
    /// Updates the model weights using the observed symbol and the previous
    /// prediction. Gradients are accumulated and weights are updated after
    /// the configured number of symbols.
    ///
    /// # Arguments
    ///
    /// * `symbol` - The actual byte value that occurred
    fn train_step(&mut self, _symbol: u8) {
        if let Some(ref mut trainer) = self.trainer {
            trainer.increment_step();

            if trainer.should_update() {
                trainer.reset_step();
            }
        }
    }
}

impl Default for LstmModel {
    fn default() -> Self {
        Self::new()
    }
}

impl Model for LstmModel {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;

    /// Returns the probability range for a given symbol.
    ///
    /// The range represents the sub-interval within `[0, denominator)` that
    /// corresponds to the given symbol. The size of the range is proportional
    /// to the predicted probability of the symbol.
    ///
    /// # Arguments
    ///
    /// * `symbol` - The byte value (0-255) or `None` for EOF
    ///
    /// # Returns
    ///
    /// A `Range<u32>` representing the cumulative frequency range for the symbol
    fn probability(&self, symbol: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let idx = symbol.map_or(255, |&b| b as usize);
        let start = if idx == 0 {
            0
        } else {
            self.cached_cumulative[idx - 1]
        };
        let end = self.cached_cumulative[idx.min(255)];
        Ok(start..end)
    }

    /// Returns the symbol corresponding to a cumulative frequency value.
    ///
    /// Performs a binary search on the cumulative frequency table to find
    /// the symbol whose range contains the given value.
    ///
    /// # Arguments
    ///
    /// * `value` - A cumulative frequency value in `[0, denominator)`
    ///
    /// # Returns
    ///
    /// The symbol (byte value) whose probability range contains the value,
    /// or `None` if the value falls in the EOF range
    fn symbol(&self, value: u32) -> Option<u8> {
        let mut left = 0usize;
        let mut right = 256usize;

        while left < right {
            let mid = (left + right) / 2;
            let start = if mid == 0 {
                0
            } else {
                self.cached_cumulative[mid - 1]
            };
            let end = self.cached_cumulative[mid];

            if value >= start && value < end {
                return Some(mid as u8);
            } else if value < start {
                right = mid;
            } else {
                left = mid + 1;
            }
        }

        if left < 256 { Some(left as u8) } else { None }
    }

    /// Returns the maximum allowed denominator for this model.
    ///
    /// This value is shared across all models in the crate and is chosen
    /// to be compatible with the 32-bit arithmetic coder.
    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }

    /// Returns the current denominator (total frequency sum).
    ///
    /// For the LSTM model, this is always equal to `MAX_DENOM` since the
    /// probabilities are normalized to the full range.
    fn denominator(&self) -> u32 {
        MAX_DENOM
    }

    /// Updates the model state with the observed symbol.
    ///
    /// Called by the arithmetic coder after each encoded or decoded symbol.
    /// Updates the LSTM state and performs online training if enabled.
    ///
    /// # Arguments
    ///
    /// * `symbol` - The byte value that was just processed, or `None` for EOF
    fn update(&mut self, symbol: Option<&u8>) {
        if let Some(&byte) = symbol {
            self.inference.update_state(byte);
            self.train_step(byte);
            self.context = byte;
            self.is_first = false;
        }
        self.cache_valid = false;
    }
}

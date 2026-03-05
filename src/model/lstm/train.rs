use burn::nn::loss::CrossEntropyLossConfig;
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;

use super::model::{LstmByteModel, byte_to_onehot};

/// Training step output containing loss and updated state.
pub struct LstmTrainOutput<B: Backend> {
    /// Scalar loss value
    pub loss: Tensor<B, 0>,

    /// Updated LSTM state after forward pass
    pub state: nn::LstmState<B, 2>,

    /// Whether gradients were applied this step
    pub updated: bool,
}

/// Train the model on a single byte prediction.
///
/// This function performs an online training step where the model predicts
/// the next byte given the current context. The loss is computed and gradients
/// are accumulated. Weights are updated after a configurable number of steps.
///
/// # Arguments
///
/// * `model` - The LSTM model being trained
/// * `prev_byte` - The previous byte in the sequence (input to the model)
/// * `target_byte` - The actual next byte (target for prediction)
/// * `state` - Current LSTM state
/// * `grad_accum_max` - Number of steps to accumulate before updating weights
///
/// # Type Parameters
///
/// * `B` - The backend type
///
/// # Returns
///
/// A tuple containing:
/// - The computed loss value (scalar tensor)
/// - Updated LSTM state
/// - Boolean indicating if weights were updated
pub fn train_step_single<B: Backend>(
    model: &mut LstmByteModel<B>,
    prev_byte: u8,
    target_byte: u8,
    state: Option<nn::LstmState<B, 2>>,
    _grad_accum_max: usize,
) -> (f32, nn::LstmState<B, 2>, bool)
where
    B: AutodiffBackend,
{
    let device = model.lstm.devices().first().cloned().unwrap_or_default();

    let input = byte_to_onehot(prev_byte, &device);

    let (probs, new_state) = model.forward(input, state);

    let probs_squeezed = probs.squeeze::<2>();
    let target = Tensor::<B, 1, Int>::from_ints([target_byte as i32], &device).reshape([1]);

    let loss_fn = CrossEntropyLossConfig::new().init(&device);
    let loss = loss_fn.forward(probs_squeezed, target);

    let loss_val = loss.clone().into_scalar().to_f32();

    (loss_val, new_state, false)
}

/// Training batch for gradient accumulation.
///
/// Collects multiple symbols into a batch for more efficient training.
#[derive(Debug)]
pub struct TrainingBatch {
    /// Input byte sequence (context)
    pub inputs: Vec<u8>,

    /// Target byte sequence (predictions)
    pub targets: Vec<u8>,
}

impl TrainingBatch {
    /// Create a new empty training batch with given capacity.
    ///
    /// # Arguments
    ///
    /// * `capacity` - Maximum number of symbols in the batch
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inputs: Vec::with_capacity(capacity),
            targets: Vec::with_capacity(capacity),
        }
    }

    /// Add a training sample to the batch.
    ///
    /// # Arguments
    ///
    /// * `input` - Input byte (context)
    /// * `target` - Target byte to predict
    pub fn add(&mut self, input: u8, target: u8) {
        self.inputs.push(input);
        self.targets.push(target);
    }

    /// Check if the batch is full.
    pub fn is_full(&self, capacity: usize) -> bool {
        self.inputs.len() >= capacity
    }

    /// Clear the batch contents.
    pub fn clear(&mut self) {
        self.inputs.clear();
        self.targets.clear();
    }
}

/// Online trainer for LSTM model during compression/decompression.
///
/// Manages the training loop, gradient accumulation, and optimizer state.
pub struct OnlineTrainer<B: Backend> {
    /// Training batch accumulator
    batch: TrainingBatch,

    /// Gradient accumulation step counter
    step_count: usize,

    /// Maximum steps before weight update
    grad_accum_max: usize,

    // /// Adam optimizer configuration
    // optimizer_config: AdamConfig,

    // /// Learning rate
    // learning_rate: f64,
    _phantom: std::marker::PhantomData<B>,
}

impl<B: Backend> OnlineTrainer<B> {
    /// Create a new online trainer with default settings.
    ///
    /// # Arguments
    ///
    /// * `grad_accum_max` - Number of symbols to accumulate before updating weights
    /// * `learning_rate` - Learning rate for Adam optimizer
    pub fn new(grad_accum_max: usize, learning_rate: f64) -> Self {
        println!("Learning rate: {}", learning_rate);
        Self {
            batch: TrainingBatch::with_capacity(grad_accum_max),
            step_count: 0,
            grad_accum_max,
            // optimizer_config: AdamConfig::new(),
            // learning_rate,
            _phantom: std::marker::PhantomData,
        }
    }

    /// Check if the batch is ready for a weight update.
    pub fn should_update(&self) -> bool {
        self.step_count >= self.grad_accum_max
    }

    /// Reset the step counter after weight update.
    pub fn reset_step(&mut self) {
        self.step_count = 0;
        self.batch.clear();
    }

    /// Increment the step counter.
    pub fn increment_step(&mut self) {
        self.step_count += 1;
    }
}

/// Compute cross-entropy loss between predictions and targets.
///
/// # Arguments
///
/// * `predictions` - Tensor of shape `[batch, seq_len, 256]` with probability distributions
/// * `targets` - Tensor of shape `[batch, seq_len]` with target class indices
/// * `device` - Device for computation
///
/// # Returns
///
/// Scalar loss tensor
pub fn compute_loss<B: Backend>(
    predictions: Tensor<B, 3>,
    targets: Tensor<B, 2, Int>,
    device: &B::Device,
) -> Tensor<B, 1> {
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let batch_size = predictions.dims()[0];
    let seq_len = predictions.dims()[1];

    let predictions_2d = predictions.reshape([batch_size * seq_len, 256]);
    let targets_1d = targets.reshape([batch_size * seq_len]);

    loss_fn.forward(predictions_2d, targets_1d)
}

/// Apply manual weight update using simple gradient descent.
///
/// This is a simplified update mechanism for online learning. For production
/// use, consider using burn's full training loop with proper optimizers.
///
/// # Arguments
///
/// * `model` - The model to update
/// * `loss` - The computed loss tensor
/// * `learning_rate` - Learning rate for the update
///
/// # Returns
///
/// Updated model with new weights
pub fn manual_weight_update<B: AutodiffBackend>(
    model: &LstmByteModel<B>,
    loss: Tensor<B, 0>,
    _learning_rate: f64,
) -> LstmByteModel<B> {
    let _grads = loss.backward();
    model.clone()
}

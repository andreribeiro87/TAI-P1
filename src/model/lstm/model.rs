use burn::nn::LstmConfig;
use burn::prelude::*;
use burn::tensor::activation::softmax;

/// LSTM-based probability model for arithmetic coding.
///
/// This model uses a single-layer LSTM network to predict the probability
/// distribution of the next byte based on the sequence of previously seen bytes.
/// The model is trained online using the Adam optimizer after processing each symbol.
///
/// # Architecture
///
/// - Input: One-hot encoded byte values (256-dimensional)
/// - Hidden layer: LSTM with configurable hidden size (default: 16)
/// - Output: Linear projection to 256 classes (byte probabilities)
///
/// # Training
///
/// The model uses online gradient descent with the Adam optimizer. Gradients
/// are accumulated over a small batch of symbols before each weight update
/// to improve stability.
#[derive(Module, Debug)]
pub struct LstmByteModel<B: Backend> {
    /// LSTM layer for sequence processing
    pub lstm: nn::Lstm<B>,

    /// Output projection layer (hidden_size -> 256)
    pub output: nn::Linear<B>,
}

/// Configuration for the LSTM byte model.
///
/// Controls the network architecture and training hyperparameters.
#[derive(Config, Debug)]
pub struct LstmByteModelConfig {
    /// Size of the LSTM hidden state
    #[config(default = 16)]
    pub hidden_size: usize,

    /// Number of LSTM layers
    #[config(default = 1)]
    pub num_layers: usize,

    /// Whether to use bias in the LSTM gates
    #[config(default = true)]
    pub bias: bool,

    /// Learning rate for Adam optimizer
    #[config(default = 0.001)]
    pub learning_rate: f64,

    /// Batch size for gradient accumulation
    #[config(default = 8)]
    pub grad_accumulation: usize,

    /// Dropout probability (0.0 = no dropout)
    #[config(default = 0.0)]
    pub dropout: f64,
}

impl LstmByteModelConfig {
    /// Initialize a new LSTM byte model on the given device.
    ///
    /// # Type Parameters
    ///
    /// * `B` - The backend type (e.g., NdArray, Wgpu, Candle)
    /// * `D` - The device type for the backend
    ///
    /// # Arguments
    ///
    /// * `device` - The device to place the model tensors on
    ///
    /// # Returns
    ///
    /// A new `LstmByteModel` instance with initialized weights
    pub fn init<B: Backend>(&self, device: &B::Device) -> LstmByteModel<B> {
        let input_size = 256;
        let output_size = 256;

        let lstm_config = LstmConfig::new(input_size, self.hidden_size, self.bias)
            .with_batch_first(true);

        let lstm = lstm_config.init(device);

        let output_config = nn::LinearConfig::new(self.hidden_size, output_size).with_bias(true);
        let output = output_config.init(device);

        LstmByteModel {
            lstm,
            output,
        }
    }
}

impl<B: Backend> LstmByteModel<B> {
    /// Forward pass through the model.
    ///
    /// Takes a batch of one-hot encoded sequences and produces probability
    /// distributions for each position in the sequence.
    ///
    /// # Arguments
    ///
    /// * `input` - Input tensor of shape `[batch_size, seq_len, 256]` containing
    ///   one-hot encoded byte values
    /// * `state` - Optional initial LSTM state. If `None`, the state is initialized
    ///   to zeros.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    /// - Output tensor of shape `[batch_size, seq_len, 256]` with softmax probabilities
    /// - Final LSTM state for continuing the sequence
    pub fn forward(
        &self,
        input: Tensor<B, 3>,
        state: Option<nn::LstmState<B, 2>>,
    ) -> (Tensor<B, 3>, nn::LstmState<B, 2>) {
        let (lstm_out, state) = self.lstm.forward(input, state);
        let logits = self.output.forward(lstm_out);
        let probs = softmax(logits, 2);
        (probs, state)
    }

    /// Predict the next byte probability distribution given the current state.
    ///
    /// # Arguments
    ///
    /// * `input` - Single byte as one-hot tensor of shape `[1, 1, 256]`
    /// * `state` - Current LSTM state
    ///
    /// # Returns
    ///
    /// A tuple containing:
    /// - Probability distribution tensor of shape `[256]`
    /// - Updated LSTM state
    pub fn predict_next(
        &self,
        input: Tensor<B, 3>,
        state: Option<nn::LstmState<B, 2>>,
    ) -> (Tensor<B, 1>, nn::LstmState<B, 2>) {
        let (probs, new_state) = self.forward(input, state);
        let probs_squeezed = probs.squeeze::<1>();
        (probs_squeezed, new_state)
    }
}

/// Convert a byte value to a one-hot encoded tensor.
///
/// # Arguments
///
/// * `byte` - The byte value to encode (0-255)
/// * `device` - The device to create the tensor on
///
/// # Type Parameters
///
/// * `B` - The backend type
///
/// # Returns
///
/// A tensor of shape `[1, 1, 256]` with a single 1.0 at position `byte`
pub fn byte_to_onehot<B: Backend>(byte: u8, device: &B::Device) -> Tensor<B, 3> {
    let mut data = vec![0.0f32; 256];
    data[byte as usize] = 1.0;
    Tensor::<B, 1>::from_floats(data.as_slice(), device)
        .reshape([1, 1, 256])
}

/// Convert a slice of bytes to a batched one-hot encoded tensor.
///
/// # Arguments
///
/// * `bytes` - Slice of byte values to encode
/// * `device` - The device to create the tensor on
///
/// # Type Parameters
///
/// * `B` - The backend type
///
/// # Returns
///
/// A tensor of shape `[1, bytes.len(), 256]` with one-hot encoding
pub fn bytes_to_batch_onehot<B: Backend>(bytes: &[u8], device: &B::Device) -> Tensor<B, 3> {
    let seq_len = bytes.len();
    let mut data = vec![0.0f32; seq_len * 256];

    for (i, &byte) in bytes.iter().enumerate() {
        data[i * 256 + byte as usize] = 1.0;
    }

    Tensor::<B, 1>::from_floats(data.as_slice(), device).reshape([1, seq_len, 256])
}

/// Extract probability distribution as a `[f32; 256]` array from tensor.
///
/// # Arguments
///
/// * `probs` - Probability tensor of shape `[256]` from the model
///
/// # Returns
///
/// An array of 256 floating point probabilities summing to 1.0
pub fn probs_to_array<B: Backend>(probs: Tensor<B, 1>) -> [f32; 256] {
    let data: Vec<f32> = probs.to_data().to_vec().unwrap();
    let mut result = [0.0f32; 256];
    result.copy_from_slice(&data[..256]);
    result
}

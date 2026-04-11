"""ML models for compression support.

This module contains the neural network models used for:
- Transform policy selection (LearnedReorderMLP)
- Gated MLP Mixer for probability mixing
- Neural APM for probability correction
- RWKV for time-decay sequence modeling
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from torch import Tensor


class LearnedReorderMLP(nn.Module):
    """Gated residual MLP for transform-chain classification.

    Architecture:
    - Input: 32-dimensional reorder feature vector
    - Hidden: SiLU-activated projection
    - Gate: Sigmoid gate computed from the same input
    - Residual refinement: one hidden-to-hidden SiLU block
    - Output: logits over valid transform chains
    """

    def __init__(
        self,
        input_dim: int = 34,
        hidden_dim: int = 128,
        num_classes: int | None = None,
        num_actions: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        if num_classes is None:
            num_classes = num_actions if num_actions is not None else 24
        self.num_classes = num_classes

        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.gate = nn.Linear(input_dim, hidden_dim)
        self.hidden = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, num_classes)
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.silu(self.layer1(x))
        gated = hidden * self.sigmoid(self.gate(x))
        gated = self.dropout(gated)
        gated = gated + self.silu(self.hidden(gated))
        gated = self.layer_norm(gated)
        return self.output(gated)


class GatedMLPMixer(nn.Module):
    """Gated MLP Mixer for combining model predictions.

    Architecture:
    - Input: M logit-stretched probability vectors (M models)
    - Layer 1: Linear(M → 64) + SiLU activation
    - Gating: sigmoid(Linear(M → 64)) ⊙ Layer1_output
    - Layer 2: Linear(64 → 256) → mixed logits

    The gating mechanism allows context-dependent selection of which
    models to trust for each prediction.

    Drift Handling:
    - When drift is detected, learning rate is spiked by factor 5.0
    - LR decays back to base over 1024 bytes
    """

    def __init__(
        self,
        num_models: int = 12,
        hidden_dim: int = 64,
        vocab_size: int = 256,
        base_learning_rate: float = 1e-3,
        drift_spike_factor: float = 5.0,
        drift_decay_steps: int = 1024,
    ) -> None:
        super().__init__()

        self.num_models = num_models
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.base_learning_rate = base_learning_rate
        self.drift_spike_factor = drift_spike_factor
        self.drift_decay_steps = drift_decay_steps

        self.layer1 = nn.Linear(num_models, hidden_dim)
        self.gate_linear = nn.Linear(num_models, hidden_dim)
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()
        self.layer2 = nn.Linear(hidden_dim, vocab_size)

        self.lr_decay_counter: int = 0
        self.current_learning_rate: float = base_learning_rate

    def forward(self, model_logits: Tensor) -> Tensor:
        layer1_out = self.silu(self.layer1(model_logits))
        gate = self.sigmoid(self.gate_linear(model_logits))
        gated = gate * layer1_out
        mixed_logits = self.layer2(gated)
        return mixed_logits

    def forward_with_single_logit(self, model_logits: Tensor, target_byte: int) -> Tensor:
        """Forward pass returning only the logit for target byte."""
        mixed_logits = self.forward(model_logits)
        return mixed_logits[target_byte]

    def get_probabilities(self, model_logits: Tensor) -> Tensor:
        """Convert mixed logits to probabilities."""
        mixed_logits = self.forward(model_logits)
        return F.softmax(mixed_logits, dim=-1)

    def spike_learning_rate(self, factor: float | None = None, steps: int | None = None) -> None:
        """Spike learning rate for drift adaptation.

        Args:
            factor: Multiplier for learning rate (default: drift_spike_factor)
            steps: Number of steps to decay over (default: drift_decay_steps)
        """
        factor = factor or self.drift_spike_factor
        steps = steps or self.drift_decay_steps
        self.current_learning_rate = self.base_learning_rate * factor
        self.lr_decay_counter = steps

    def decay_learning_rate(self) -> None:
        """Decay learning rate back toward base after spike.

        Should be called after each byte update.
        """
        if self.lr_decay_counter > 0:
            self.lr_decay_counter -= 1
            progress = 1.0 - (self.lr_decay_counter / self.drift_decay_steps)
            boosted_lr = self.base_learning_rate * self.drift_spike_factor
            self.current_learning_rate = (
                boosted_lr * (1.0 - progress) + self.base_learning_rate * progress
            )
        else:
            self.current_learning_rate = self.base_learning_rate

    def get_learning_rate(self) -> float:
        """Get current learning rate."""
        return self.current_learning_rate

    def reset_drift_state(self) -> None:
        """Reset drift-related state."""
        self.lr_decay_counter = 0
        self.current_learning_rate = self.base_learning_rate


class NeuralAPM(nn.Module):
    """Neural Adaptive Probability Map for final probability correction.

    Architecture:
    - Input: [p_mixed, b_{i-2}/255, b_{i-1}/255, sin(pos), cos(pos), sin(pos/100), cos(pos/100)] ∈ R^7
    - Hidden: Linear(7 → 16) + ReLU
    - Output: Linear(16 → 1) → sigmoid → corrected probability

    This replaces PAQ8px's flat 2D lookup table with a micro-MLP
    that can learn position-dependent and context-dependent corrections.

    The APM corrects systematic biases:
    - Systematic overconfidence at structural boundaries
    - File-region bias (headers vs interior)
    - Model ensemble bias for particular symbol classes
    """

    def __init__(self, input_dim: int = 7, hidden_dim: int = 16) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.sigmoid(x)
        return x.squeeze(-1)

    @staticmethod
    def build_input(
        p_mixed: float,
        last_bytes: tuple[int, int],
        position: int,
    ) -> Tensor:
        """Build 7-dimensional input tensor.

        Args:
            p_mixed: Mixed probability from mixer
            last_bytes: Two most recent bytes (b_{-1}, b_{-2})
            position: Current byte position

        Returns:
            7-dimensional tensor: [p_mixed, b_{-2}/255, b_{-1}/255, sin(pos), cos(pos), sin(pos/100), cos(pos/100)]
        """
        b_prev, b_prev2 = last_bytes

        pos = float(position)
        pos_enc = [
            math.sin(pos),
            math.cos(pos),
            math.sin(pos / 100.0),
            math.cos(pos / 100.0),
        ]

        features = [
            p_mixed,
            b_prev2 / 255.0,
            b_prev / 255.0,
            *pos_enc,
        ]

        return torch.tensor(features, dtype=torch.float32)


class RotaryEncoding(nn.Module):
    """Rotary Positional Encoding for Mamba-3.

    Applies rotary position embeddings to input tensors, enabling
    the model to capture positional information without explicit
    position tokens.
    """

    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())

    def forward(self, x: Tensor, pos: int = 0) -> Tensor:
        """Apply rotary encoding to input.

        Args:
            x: Input tensor of shape (batch, seq_len, dim) or (batch, dim)
            pos: Starting position offset

        Returns:
            Tensor with rotary encoding applied
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)

        seq_len = x.shape[1]
        if pos + seq_len > self.cos_cached.shape[0]:
            self._build_cache(pos + seq_len + 1024)

        cos = self.cos_cached[pos : pos + seq_len].unsqueeze(0)
        sin = self.sin_cached[pos : pos + seq_len].unsqueeze(0)

        x_rot = self._rotate_half(x)
        return x * cos + x_rot * sin

    @staticmethod
    def _rotate_half(x: Tensor) -> Tensor:
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return torch.cat([-x2, x1], dim=-1)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block for Llama-style architecture.

    Used in alternating layers with Mamba-3 blocks.
    """

    def __init__(self, d_model: int, hidden_factor: int = 8 // 3) -> None:
        super().__init__()

        hidden_dim = int(d_model * hidden_factor)
        hidden_dim = (hidden_dim + 255) // 256 * 256

        self.norm = nn.LayerNorm(d_model)
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.norm(x)
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        x = gate * up
        x = self.down_proj(x)
        return x + residual


class RWKVTimeMixing(nn.Module):
    """RWKV time-mixing block with linear attention (WKV mechanism).

    Implements the weighted key-value (WKV) attention mechanism with
    learnable time decay and time-first parameters. This is O(1) per
    token during inference with constant memory per channel.

    The WKV formula (RWKV-5 style):
        u = sigmoid(time_first)  # bonus attention weight
        w = exp(-exp(time_decay))  # decay factor per channel
        numerator = u * k * v + decay * numerator_prev
        denominator = u * k + decay * denominator_prev
        wkv = numerator / (denominator + eps)
        output = sigmoid(receptance) * wkv
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()

        self.d_model = d_model

        # Time decay: initialized negative so exp(-exp(-2)) ≈ 0.018 (slow decay)
        self.time_decay = nn.Parameter(torch.full((d_model,), -2.0))
        # Time first: initialized positive so sigmoid ≈ 0.95 (strong bonus attention)
        self.time_first = nn.Parameter(torch.full((d_model,), 3.0))

        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.receptance = nn.Linear(d_model, d_model, bias=False)

        self.output = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: Tensor,
        state: dict[str, Tensor] | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Forward pass with recurrent state.

        Args:
            x: Input tensor of shape (batch, d_model)
            state: Previous state with 'numerator', 'denominator' keys

        Returns:
            (output, new_state)
        """
        k = self.key(x)
        v = self.value(x)
        r = torch.sigmoid(self.receptance(x))

        # Decay factor per channel: w in (0, 1)
        decay = torch.exp(-torch.exp(self.time_decay))
        # Bonus attention weight: u in (0, 1)
        u = torch.sigmoid(self.time_first)

        if state is None:
            numerator = u * k * v
            denominator = u * k
        else:
            numerator = state["numerator"]
            denominator = state["denominator"]

        # Current token's contribution (with u factor per RWKV formula)
        kv_u = u * k * v
        k_u = u * k

        # WKV computation
        wkv = numerator / (denominator + 1e-8)

        # Output with receptance gate
        out = r * self.output(wkv)

        # Update state for next token
        # When state is None, current values already ARE the token's contribution,
        # so just return them directly (no decay, no double-counting).
        if state is None:
            new_state = {
                "numerator": kv_u,
                "denominator": k_u,
            }
        else:
            new_state = {
                "numerator": decay * numerator + kv_u,
                "denominator": decay * denominator + k_u,
            }

        return out, new_state


class RWKVChannelMixing(nn.Module):
    """RWKV channel-mixing block (feed-forward with gating)."""

    def __init__(self, d_model: int, hidden_factor: int = 4) -> None:
        super().__init__()

        hidden_dim = d_model * hidden_factor

        self.key = nn.Linear(d_model, hidden_dim, bias=False)
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        k = torch.square(torch.relu(self.key(x)))
        v = self.value(k)
        r = torch.sigmoid(self.receptance(x))
        return r * v


class RWKVLayer(nn.Module):
    """Single RWKV layer with time-mixing and channel-mixing."""

    def __init__(self, d_model: int, hidden_factor: int = 4) -> None:
        super().__init__()

        self.d_model = d_model

        self.ln1 = nn.LayerNorm(d_model)
        self.time_mix = RWKVTimeMixing(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.channel_mix = RWKVChannelMixing(d_model, hidden_factor)

    def forward(
        self,
        x: Tensor,
        state: dict[str, Tensor] | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Forward pass with residual connections.

        Args:
            x: Input tensor of shape (batch, d_model) or (batch, seq, d_model)
            state: Previous time-mixing state

        Returns:
            (output, new_state)
        """
        if x.dim() == 3:
            outputs = []
            new_state = state
            for t in range(x.shape[1]):
                out_t, new_state = self._forward_single(x[:, t], new_state)
                outputs.append(out_t)
            return torch.stack(outputs, dim=1), new_state
        else:
            return self._forward_single(x, state)

    def _forward_single(
        self,
        x: Tensor,
        state: dict[str, Tensor] | None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Forward pass for single timestep."""
        x_norm = self.ln1(x)
        time_out, new_state = self.time_mix(x_norm, state)
        x = x + time_out

        x_norm = self.ln2(x)
        channel_out = self.channel_mix(x_norm)
        x = x + channel_out

        return x, new_state


class RWKVTiny(nn.Module):
    """Tiny RWKV model for sequence prediction in compression.

    RWKV is a recurrent architecture with transformer-level performance
    but O(1) inference per token. This tiny version uses:
    - d_model = 128
    - 2 layers
    - Time-mixing and channel-mixing blocks

    The model excels at capturing smooth temporal trends in data,
    complementing Mamba3's sparse long-range pattern matching.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        num_layers: int = 2,
        hidden_factor: int = 4,
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([RWKVLayer(d_model, hidden_factor) for _ in range(num_layers)])
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        input_ids: Tensor,
        state: list[dict[str, Tensor]] | None = None,
    ) -> tuple[Tensor, list[dict[str, Tensor]]]:
        """Forward pass.

        Args:
            input_ids: Token IDs of shape (batch, seq_len) or (batch,)
            state: List of states for each layer

        Returns:
            (logits, new_states)
        """
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(1)

        x = self.embedding(input_ids)

        new_states = []
        for i, layer in enumerate(self.layers):
            layer_state = state[i] if state else None
            x, new_state = layer(x, layer_state)
            new_states.append(new_state)

        x = self.ln_out(x)
        logits = self.head(x)

        return logits, new_states

    def predict_next(
        self,
        byte_val: int,
        state: list[dict[str, Tensor]] | None,
    ) -> tuple[Tensor, list[dict[str, Tensor]]]:
        """Predict next byte distribution from single byte.

        Args:
            byte_val: Current byte value
            state: Previous state

        Returns:
            (logits over 256 bytes, new_state)
        """
        x = torch.tensor([[byte_val]], dtype=torch.long)
        logits, new_state = self.forward(x, state)
        return logits.squeeze(0).squeeze(0), new_state

    def get_initial_state(self, batch_size: int = 1) -> list[dict[str, Tensor]]:
        """Get initial zero state."""
        return [None for _ in range(self.num_layers)]


class RWKVMedium(nn.Module):
    """Medium RWKV model for sequence prediction in compression.

    Larger than RWKVTiny with:
    - d_model = 192
    - 3 layers
    - Higher capacity for capturing complex temporal patterns

    Approx. 1.1M parameters (vs ~494K for RWKVTiny).
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 192,
        num_layers: int = 3,
        hidden_factor: int = 4,
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([RWKVLayer(d_model, hidden_factor) for _ in range(num_layers)])
        self.ln_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        input_ids: Tensor,
        state: list[dict[str, Tensor]] | None = None,
    ) -> tuple[Tensor, list[dict[str, Tensor]]]:
        """Forward pass."""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(1)

        x = self.embedding(input_ids)

        new_states = []
        for i, layer in enumerate(self.layers):
            layer_state = state[i] if state else None
            x, new_state = layer(x, layer_state)
            new_states.append(new_state)

        x = self.ln_out(x)
        logits = self.head(x)

        return logits, new_states

    def predict_next(
        self,
        byte_val: int,
        state: list[dict[str, Tensor]] | None,
    ) -> tuple[Tensor, list[dict[str, Tensor]]]:
        """Predict next byte distribution from single byte."""
        x = torch.tensor([[byte_val]], dtype=torch.long)
        logits, new_state = self.forward(x, state)
        return logits.squeeze(0).squeeze(0), new_state

    def get_initial_state(self, batch_size: int = 1) -> list[dict[str, Tensor]]:
        """Get initial zero state."""
        return [None for _ in range(self.num_layers)]


class CompressionModelEnsemble(nn.Module):
    """Ensemble of neural models for compression.

    Combines Mamba3, RWKV, and GatedMLPMixer for prediction.
    Each model contributes logits that are mixed by the GatedMLPMixer.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        num_mamba_layers: int = 2,
        num_rwkv_layers: int = 2,
        num_classical_models: int = 10,
        use_rwkv: bool = True,
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.use_mamba = use_mamba
        self.use_rwkv = use_rwkv

        num_models = num_classical_models
        if use_mamba:
            num_models += 1
        if use_rwkv:
            num_models += 1


        if use_rwkv:
            self.rwkv = RWKVTiny(
                vocab_size=vocab_size,
                d_model=d_model,
                num_layers=num_rwkv_layers,
            )

        self.mixer = GatedMLPMixer(
            num_models=num_models,
            hidden_dim=64,
            vocab_size=vocab_size,
        )

        self.apm = NeuralAPM(input_dim=7, hidden_dim=16)

    def forward(
        self,
        input_ids: Tensor,
        classical_logits: Tensor,
        mamba_state: list[Tensor] | None = None,
        rwkv_state: list[dict[str, Tensor]] | None = None,
    ) -> tuple[Tensor, Tensor, list[Tensor] | None, list[dict[str, Tensor]] | None]:
        """Forward pass combining all models.

        Args:
            input_ids: Current token IDs
            classical_logits: Logits from classical models (batch, num_classical)
            mamba_state: Mamba3 state
            rwkv_state: RWKV state

        Returns:
            (mixed_logits, corrected_prob, new_mamba_state, new_rwkv_state)
        """
        all_logits = []

        if self.use_mamba:
            mamba_logits, new_mamba_state = self.mamba(input_ids, mamba_state)
            mamba_logit = mamba_logits[:, -1, :]
            all_logits.append(mamba_logit)
        else:
            new_mamba_state = None

        if self.use_rwkv:
            rwkv_logits, new_rwkv_state = self.rwkv(input_ids, rwkv_state)
            rwkv_logit = rwkv_logits[:, -1, :]
            all_logits.append(rwkv_logit)
        else:
            new_rwkv_state = None

        all_logits.append(classical_logits)
        combined_logits = torch.cat(all_logits, dim=-1)

        mixed_logits = self.mixer(combined_logits)
        probs = F.softmax(mixed_logits, dim=-1)

        return mixed_logits, probs, new_mamba_state, new_rwkv_state

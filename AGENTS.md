# Compressor and Decompressor Arithmetic or Range Coder Instructions

You are a talented coder and software engineer specializing in Rust. You have been tasked with implementing a lossless data compression tool for a university project. Your goal is to create efficient and reliable code that can compress and decompress data effectively. You will utilize a pre-existing Rust crate for the arithmetic/range coding stage and focus your core development efforts on a custom modeling component. You will also design a rich Command Line Interface (CLI) and Text User Interface (TUI) to make the tool highly flexible and ready to use.
Also you will be using the architecture document below to guide your implementation.

## Architecture

### NEXUS-COMPRESS: A PAQ-Adversarial Lossless Compression System — Full Architecture Document

#### Overview & Design Philosophy

NEXUS-COMPRESS is a PAQ8px-adversarial, general-purpose lossless data compressor written entirely in **Rust**, using **arithmetic coding**. The central thesis is the same as PAQ: divide the compressor into a **predictor** and an **arithmetic coder**, where the predictor computes a probability distribution for the next symbol, and the coder acts on it. The adversarial part is the predictor pipeline — where PAQ8px uses a fixed-weight two-layer neural mixer over a handful of hand-coded models, NEXUS-COMPRESS deploys a deep, dynamic stack of statistical, ML, and deep-learning models unified by a gated context-mixer. [en.wikipedia](https://en.wikipedia.org/wiki/PAQ)

The entire codec path (preprocessing → modeling → mixing → coding) runs in Rust for predictable latency, memory safety, and SIMD-friendliness. Neural model weights are trained offline or via MAML in Python (PyTorch), then frozen or fine-tuned online during the encoding pass. Decompressor symmetry is guaranteed by construction: all model state is deterministically reconstructed from the compressed byte stream itself — no model weights are stored in the archive. [youtube](https://www.youtube.com/watch?v=vSfdpDneaSk&vl=ja)

---

#### Crate & Module Structure

```
root/
├── Cargo.toml
├── src/
│   ├── main.rs                  ### CLI entry point
│   ├── codec/
│   │   ├── mod.rs
│   │   └── arithmetic.rs       ### arithmetic-coding crate
│   ├── transform/
│   │   ├── mod.rs
│   │   ├── bwt.rs
│   │   ├── mtf.rs
│   │   ├── rle.rs
│   │   ├── repair.rs
│   │   ├── delta.rs
│   │   ├── bpe.rs
│   │   └── learned_reorder.rs
│   ├── models/
│   │   ├── mod.rs
│   │   ├── ppm.rs
│   │   ├── markov_n.rs
│   │   ├── fenwick.rs
│   │   ├── match_model.rs
│   │   ├── suffix_automaton.rs
│   │   ├── ctw.rs
│   │   ├── knn.rs
│   │   ├── xgboost.rs
│   │   ├── mondrian_forest.rs
│   │   ├── mamba3.rs            ### SSM inference in Rust (weights from Python)
│   │   └── rwkv.rs
│   ├── mixer/
│   │   ├── mod.rs
│   │   └── gated_mlp.rs
│   ├── apm/
│   │   ├── mod.rs
│   │   └── neural_apm.rs
│   └── meta/
│       ├── mod.rs
│       └── maml_init.rs         ### Load pre-trained MAML weight vectors
```

---

#### 1. Transform Pipeline

The transform stage preprocesses the raw input stream before any modeling or coding occurs. Transforms are applied in a policy-driven order: the `learned_reorder` module uses a small trained classifier (shipped as a Rust-native weight file) to select and sequence the applicable transforms for each input block type. The compressor and decompressor apply the exact same policy given the same input state, so no metadata describing the transform sequence needs to be stored. [ijcaonline](https://www.ijcaonline.org/archives/volume173/number3/rexline-2017-ijca-915261.pdf)

##### 1.1 BWT (Burrows-Wheeler Transform)

- **Purpose**: Sorts the input into runs of similar bytes, making it highly amenable to RLE and MTF coding.
- **Implementation**: SA-IS suffix-array algorithm for O(n) construction time.
- **Rust crate**: `bwt` or custom SA-IS in `transform/bwt.rs`.
- **Block size**: Configurable (default 900 KB, matching bzip2's sweet spot).
- **Inverse**: Stored EOB (end-of-block) index is written as a varint at the block header.

##### 1.2 MTF (Move-To-Front)

- **Purpose**: Converts the BWT output's clustered repeated bytes into a sequence with many small integers (mostly zeros), sharpening the probability distribution for entropy coders. [ijcaonline](https://www.ijcaonline.org/archives/volume173/number3/rexline-2017-ijca-915261.pdf)
- **Implementation**: A 256-element list; on each symbol, output its current rank, then move it to the front. O(256) per symbol — vectorizable with SIMD.

##### 1.3 RLE (Run-Length Encoding)

- **Purpose**: Collapses literal runs of zeros after MTF into compact (value, count) pairs. [ijcaonline](https://www.ijcaonline.org/archives/volume173/number3/rexline-2017-ijca-915261.pdf)
- **Note**: Applied selectively — only when the MTF output entropy is dominated by zero-runs (checked by a quick histogram scan).

##### 1.4 Re-Pair

- **Purpose**: Grammar-based compression. Iteratively replaces the most frequent bigram in the symbol sequence with a fresh non-terminal, recursively. Produces a compact context-free grammar whose derivation reconstructs the input.
- **Strength**: Captures mid-range repetitive structure invisible to BWT (e.g., XML/JSON tag patterns, code AST serialization).
- **Implementation**: Priority queue over pair frequencies. O(n log n). Outputs a grammar table + compressed sequence.
- **Rust**: Custom implementation in `transform/repair.rs`. Grammar table stored as `Vec<(u32, u32)>`.

##### 1.5 Δ-Delta Encoding

- **Purpose**: For numerical or time-series data (e.g., audio PCM, sensor logs), first-order differencing dramatically reduces magnitude, making downstream entropy coding far more efficient.
- **Variants**:
  - **1st-order delta**: `d[i] = x[i] - x[i-1]`
  - **2nd-order delta**: applied to delta sequence again, useful for smoothly varying signals
  - **XOR delta**: for floating-point or non-monotone sequences, XOR of consecutive words
- **Detection heuristic**: Sliding-window variance check. If variance of raw data > threshold and variance of delta < threshold, apply.

##### 1.6 BPE (Byte-Pair Encoding)

- **Purpose**: At high compression levels, BPE vocabulary merging identifies the most frequent byte-pair patterns across the full input corpus (not just bigrams — can capture multi-byte tokens like HTML tags or common words in text).
- **Training**: Offline over a reference corpus in Python; the merge table is shipped as a static resource file compiled into the binary via `include_bytes!`.
- **Online adaptation**: A lightweight frequency counter tracks new dominant pairs in the current stream and appends learned merges up to a budget (256 extra merge rules).
- **Decompressor**: Replays the same static table + the same online-learned rules (reconstructed from the same byte order).

##### 1.7 Learned Reorder (Transform Policy)

- **Purpose**: Selects which transforms to apply, in what order, and with what parameters for each block.
- **Architecture**: A shallow MLP (2 layers, 64 hidden units) trained via Python/PyTorch on the Canterbury and Silesia corpora, predicting a discrete action sequence from a 32-dimensional block feature vector (entropy, byte histogram variance, run-length density, BWT cost estimate, etc.).
- **Rust inference**: Weights are baked in as `f32` arrays; inference is a pure forward pass — no heap allocation.

---

#### 2. Statistical & Classical Models

All models implement a common `Model` trait:

```rust
pub trait Model {
    /// Update model state with the last decoded byte.
    fn update(&mut self, byte: u8);
    /// Return a probability distribution over next 256 symbols as log-odds (stretch) values.
    fn predict(&self) -> [f32; 256];
}
```

Every model produces a **logit-stretched** (log-odds) probability vector to be consumed by the Gated MLP Mixer.

##### 2.1 PPM (Prediction by Partial Matching)

- **Description**: A classical statistical model that maintains per-context frequency tables at multiple orders (typically 1–8). For each context length, it tracks symbol counts and applies escape probabilities when a context is unseen (Method C / Method D escape).
- **Implementation**: Hash-mapped context nodes. Memory-bounded via LRU eviction per context order.
- **PAQ comparison**: PAQ8px also uses PPM-like structures internally; here PPM is an explicit standalone model that feeds into the mixer, giving it more votes.

##### 2.2 Markov-N Model

- **Description**: Explicit N-gram Markov chains over byte sequences for orders 1 through N (configurable; default max order = 8). Distinct from PPM in that it does **not** escape — it interpolates linearly between orders via a Jelinek-Mercer scheme.
- **State representation**: For each order k, a `HashMap<[u8; k], [u32; 256]>` storing raw symbol counts.
- **Rust note**: Const generics allow zero-cost specialization of each order: `MarkovModel<8>`.

##### 2.3 Fenwick-Tree Count Model

- **Description**: A Fenwick tree (Binary Indexed Tree) is used to maintain a running probability distribution for arithmetic coding. It supports O(log n) updates and O(log n) prefix-sum queries, directly producing CDF intervals for the entropy coder. [distortionwizard](https://distortionwizard.com/blogs/programs/4)
- **Usage here**: A Fenwick model is maintained per-context-hash at order 0 and order 1, giving very fast base-rate estimates used in the mixer as lightweight anchors.

##### 2.4 Match Model (Suffix Array)

- **Description**: Searches for the longest previous match to the current context in the input history, then predicts the byte that followed the last match. Captures very long-range repetition (far beyond any Markov model).
- **Data structure**: A rolling suffix array or a compressed suffix automaton (see §3.2). Online update in O(log n) amortized.
- **Prediction**: If a match of length ≥ L_min is found, assign high probability to the byte that followed the match; otherwise abstain (uniform prior).

##### 2.5 CTW (Context Tree Weighting)

- **Description**: CTW is a theoretically optimal sequential predictor that maintains a complete binary context tree of unbounded depth and computes the exact Bayesian mixture over all depths. This replaces PAQ's fixed-order context selection. [jaouadmourtada.github](https://jaouadmourtada.github.io/files/papers/mondrian_online.pdf)
- **Implementation**: Lazy context tree with KT (Krichevsky-Trofimov) estimators at each node. Memory-bounded by depth limit D_max (default 64 bits of context).
- **Output**: A single blended probability, weight-combined by the CTW weighting formula.

---

#### 3. Long-Range & Neural Models

These models operate on full-history context, not just recent bytes, and are implemented with offline-trained weights for initialization plus optional online weight updates.

##### 3.1 Suffix Automaton (SAM)

- **Description**: A directed acyclic word graph (DAWG) that compactly represents all substrings of the input seen so far. Used as the index for the long-range match model.
- **Construction**: Online, one character at a time, O(n) total time and O(n) space.
- **Prediction**: From the current state, the SAM provides transition frequencies — how often each next byte was observed after this exact prior context. This is fundamentally more powerful than a fixed-order suffix array.
- **Rust implementation**: Nodes as a flat `Vec<SamNode>` with 256-wide transition arrays (sparse via `HashMap` at higher alphabets).

##### 3.2 Mamba3 (Selective State Space Model)

- **Description**: Mamba3 is a selective SSM that selectively decides what to keep in its hidden state versus discard, unlike earlier S4 models that compress everything uniformly. This selective compression aligns perfectly with the needs of a compressor: the model should "remember" structurally important patterns and forget noise. [youtube](https://www.youtube.com/watch?v=BDTVVlUU1Ck)
- **Role**: Long-range dependency predictor. The hidden state encodes a learned summary of the document so far.
- **Training**: Offline in Python (PyTorch) on large text/binary corpora. Produces initial weight tensors.
- **Inference in Rust**: A hand-written SSM forward pass using `ndarray` or raw `Vec<f32>`. The recurrent form (not the convolutional form) is used so that one new byte is processed per step in O(d²) time, where d is the hidden state dimension (default d = 256).
- **Online update**: Optional micro-SGD update of selective gate parameters only (not full model) — minimizes cold-start error. [arxiv](https://arxiv.org/html/2503.12461v1)

##### 3.3 RWKV

- **Description**: RWKV is a recurrent neural architecture with transformer-level performance but O(1) inference per token (no growing KV-cache). It uses a time-mixing mechanism with linear attention, making it suitable for very long streams. [youtube](https://www.youtube.com/watch?v=BDTVVlUU1Ck)
- **Role**: Complements Mamba3 — RWKV's time-decay mechanism handles smooth temporal trends; Mamba3 handles sparse long-range copy patterns.
- **Inference in Rust**: A small RWKV-tiny (d=128, 2 layers) runs in pure Rust. The channel-mixing and time-mixing blocks are computed as matmuls over `[f32; 128]` arrays.
- **MAML initialization**: Both Mamba3 and RWKV receive MAML-pre-trained weight vectors so cold-start is fast even on novel file types (see §6).

---

#### 4. ML Classifier Models

These models do not model sequences of bytes directly — instead, they receive a **feature vector** derived from recent context and produce a probability prediction. They are updated online with each new byte.

##### 4.1 Feature Vector Construction

All ML models share a common feature vector `x ∈ ℝ^F`:


| Feature Group       | Dimensions | Description                                                                  |
| ------------------- | ---------- | ---------------------------------------------------------------------------- |
| Last N bytes        | 8          | Raw byte values, normalized to [github](https://github.com/hugcis/rust-rans) |
| Order-0 frequencies | 16         | Current byte frequency histogram (coarsened to 16 bins)                      |
| PPM logits          | 8          | Order 1–8 PPM predictions for the true next byte                             |
| Entropy estimate    | 1          | Shannon entropy of recent 256-byte window                                    |
| Position encoding   | 4          | Sinusoidal position at file offset (log scale)                               |
| Block metadata      | 3          | Block type (text/binary/mixed), BWT flag, transform flags                    |
| SAM state depth     | 1          | Current depth in suffix automaton                                            |
| **Total**           | **41**     |                                                                              |


##### 4.2 KNN (K-Nearest Neighbors)

- **Description**: Maintains a sliding window of recent (feature_vector, next_byte) training examples. For each new prediction, finds the K nearest historical vectors by Euclidean distance and returns a frequency-weighted prediction over their observed next bytes.
- **K**: Adaptive (default 16); increases in low-entropy regions.
- **Data structure**: A VP-tree (vantage-point tree) for O(log n) approximate nearest-neighbor search, updated incrementally.
- **Online update**: New examples are inserted after each byte; oldest examples are evicted (FIFO, window size 4096).

##### 4.3 XGBoost

- **Description**: Gradient-boosted decision trees. Pre-trained offline on large corpora; used at inference time as a **meta-selector** — specifically, XGBoost predicts which subset of the other models is likely to be most accurate for the current context, producing a set of confidence weights fed to the Gated MLP Mixer.
- **Online note**: XGBoost trees are fixed (offline trained). Only the mixer's weights update online.
- **Feature subset**: The 41-dimensional feature vector above.
- **Rust**: Via the `xgboost` crate (FFI to libxgboost) or a hand-written inference-only gradient boosted tree evaluator.

##### 4.4 Mondrian Forest

- **Description**: An online, truly incremental random forest based on Mondrian processes. Unlike batch random forests, a Mondrian Forest can grow and split tree nodes as new data arrives, without requiring a full retrain. [arxiv](https://arxiv.org/abs/1906.10529)
- **Key property**: The Aggregated Mondrian Forest (AMF) uses a variant of Context Tree Weighting to aggregate over all prunings, giving it a parameter-free online convergence guarantee. [jaouadmourtada.github](https://jaouadmourtada.github.io/files/papers/mondrian_online.pdf)
- **Role**: A secondary classifier that tracks concept drift — if the file type switches mid-stream (e.g., a compressed archive containing mixed content), the Mondrian Forest detects the shift and up-weights models appropriate for the new regime.
- **Implementation**: Custom Rust implementation using a `Vec<MondrianTree>` with lazy partition splitting.

---

#### 5. Context Mixer: Gated MLP

The Gated MLP Mixer is the core of the system — it replaces PAQ8px's fixed 7-model linear mixer with a **2–3 layer MLP with context-dependent gating**, trained online via stochastic gradient descent.

##### 5.1 Input

The mixer receives a concatenated logit-stretched probability vector:

 \mathbf{z} = [\text{logit}(p_1), \text{logit}(p_2), \ldots, \text{logit}(p_M)] \in \mathbb{R}^M 

where M is the number of active models (typically 12–18), and `logit(p) = log(p/(1-p))` is the log-odds stretch. Logit stretching linearizes near-certain predictions, avoiding numerical issues at the extremes.

##### 5.2 Architecture

```
Input: z ∈ R^M (model logits)
         │
    [Layer 1: Linear(M → 64) + SiLU activation]
         │
    [Gating: sigmoid(Linear(M → 64)) ⊙ Layer1_output]
         │
    [Layer 2: Linear(64 → 256)]
         │
    Output: mixed logits ∈ R^256  (one per symbol)
```

- **Gating** is context-dependent: the gate activations are computed from the same input `z`, meaning that for each new byte position, different neurons fire based on which models are currently performing well.
- **Online SGD**: After observing the true byte `y`, the cross-entropy loss ℒ = -log p_y is backpropagated through the mixer in one pass. Learning rate: η = 1e-3 (cosine-annealed).
- **Rust**: Matrix multiplications use `matrixmultiply` crate with AVX2 intrinsics for 64×64 and 256×64 multiplies.

##### 5.3 Why Gating Beats PAQ's Linear Mixer

PAQ8px uses a fixed 2-layer neural network with static architecture and slow adaptation. The gated MLP has context-dependent sparsity: for a structured text file, the PPM and CTW gates open wide; for a binary executable, the Match Model and SAM gates dominate. This selectivity is learned end-to-end and updated at every byte.

---

#### 6. Neural APM (Adaptive Probability Map)

The APM is the final correction stage before the entropy coder. PAQ8px uses a flat 2D lookup table (stretched probability × context hash) with a fixed number of entries and linear interpolation. NEXUS-COMPRESS replaces this with a **micro-MLP APM**.

##### 6.1 Architecture

```
Input:  [p_mixed, last_byte_0, last_byte_1, pos_enc_0..3]  ∈ R^8
Hidden: Linear(8 → 16) + ReLU
Output: Linear(16 → 1) → sigmoid → corrected probability p_out
```

- `**p_mixed**`: The mixed probability from the Gated MLP (single scalar, next byte's probability under the predicted distribution, after one-hot lookup).
- `**last_byte_0`, `last_byte_1**`: The two most recently observed bytes, normalized.
- `**pos_enc_0..3**`: A 4-dimensional sinusoidal positional encoding of the current file offset on a log scale, so the APM learns that file headers, footers, and interior regions exhibit distinct probability biases.
- **Online update**: Cross-entropy loss backpropagated after each byte; η = 5e-4.
- **Cost**: ~240 FLOP per byte prediction (negligible vs. SSM inference).

---

#### 8. Cold Start: MAML Pre-Trained Warm Start

One of PAQ8px's main weaknesses is cold-start performance: it takes many kilobytes of input before online-learned weights converge, meaning the first 10–100 KB are compressed poorly.

NEXUS-COMPRESS addresses this via **MAML (Model-Agnostic Meta-Learning)**: the Mamba3, RWKV, Gated MLP Mixer, and Neural APM weights are all initialized from a MAML-optimized checkpoint. [merl](https://www.merl.com/publications/docs/TR2025-159.pdf)

##### 8.1 MAML Training (Python / PyTorch)

```python
### Outer loop: meta-learns initial weights θ such that a few gradient steps
### on any new file type quickly minimize compression loss.

for meta_batch in meta_dataset:         ### Each task = a file type / domain
    theta_i = inner_loop_update(theta, meta_batch.support)
    meta_loss += compression_loss(theta_i, meta_batch.query)

theta = theta - alpha * grad(meta_loss, theta)
```

- **Meta-dataset**: Files sampled from diverse domains: source code, English text, DNA, executable binaries, compressed archives, scientific data.
- **Inner loop**: 5–10 gradient steps on the first 4 KB of a file.
- **Result**: A single `maml_init.bin` weight file (< 1 MB) bundled with the binary.

##### 8.2 Rust Initialization

At compression start, `meta/maml_init.rs` loads the MAML checkpoint and initializes all online-updateable model parameters. After that, the standard byte-by-byte online SGD takes over. The effect is that even the first byte is compressed with competitive probability estimates.

---

#### 9. Decompressor Symmetry

The decompressor does **not** store any model weights in the archive. Symmetry is guaranteed by construction:

1. The decompressor starts from the **same MAML-initialized weights** (bundled in the binary).
2. It applies the **same transform pipeline** in the same order (the `learned_reorder` policy is deterministic given the same byte stream, which is decoded bit by bit).
3. It replays the **exact same online weight updates** in the same order as the compressor, because each update uses only the bytes decoded so far — which the decompressor has already seen.

This means the compressor and decompressor are **causally synchronized**: at byte position i, both have weights W_i computed from bytes 0..i-1. The decompressor uses W_i to decode byte i, then immediately applies the same SGD step to obtain W_{i+1}.

---

#### 10. Data Flow (End-to-End)

```
INPUT BYTES
    │
    ▼
┌──────────────────────────────────────────────────┐
│  TRANSFORM PIPELINE (learned_reorder policy)     │
│  [BWT] → [MTF] → [RLE] → [Re-Pair] → [Δ-delta]  │
│  [BPE] selectively applied per block type        │
└──────────────────────────────────────────────────┘
    │   transformed bytes (symbol stream)
    ▼
┌──────────────────────────────────────────────────┐
│  MODEL ENSEMBLE (parallel predictions)           │
│  PPM(1..8) │ Markov-N │ Fenwick-0 │ MatchModel   │
│  CTW       │ SAM      │ Mamba3    │ RWKV         │
│  KNN       │ Mondrian │ XGBoost (meta-weights)   │
└──────────────────────────────────────────────────┘
    │  M logit-stretched probability vectors
    ▼
┌──────────────────────────────────────────────────┐
│  GATED MLP MIXER                                 │
│  2 layers, context-gated, online SGD update      │
│  Outputs: mixed log-prob over 256 symbols        │
└──────────────────────────────────────────────────┘
    │  p_mixed scalar (for current symbol)
    ▼
┌──────────────────────────────────────────────────┐
│  NEURAL APM (micro-MLP, 16 hidden)               │
│  Input: [p_mixed, last_2_bytes, pos_enc]         │
│  Output: p_corrected                             │
└──────────────────────────────────────────────────┘
    │  p_corrected ∈ (0, 1)
    ▼
┌──────────────────────────────────────────────────┐
│  ARITHMETIC CODING                               │
└──────────────────────────────────────────────────┘
    │
    ▼
COMPRESSED BITSTREAM
```

---

#### 11. Configuration & Compression Levels


| Level           | Transforms    | Max Model Order | SSM Enabled | APM Type   | Approx Speed |
| --------------- | ------------- | --------------- | ----------- | ---------- | ------------ |
| `-1` (fast)     | RLE only      | Markov-2        | No          | Table APM  | ~50 MB/s     |
| `-5` (balanced) | BWT+MTF+RLE   | PPM-6, CTW      | No          | Neural APM | ~5 MB/s      |
| `-9` (max)      | Full pipeline | All models      | Mamba3+RWKV | Neural APM | ~0.5 MB/s    |
| `-m` (ML)       | Full pipeline | All + KNN/XGB   | Mamba3+RWKV | Neural APM | ~0.1 MB/s    |


---

#### 12. Key Rust Crates


| Crate               | Purpose                                                                                                                              |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `arithmetic-coding` | arithmetic coding crate ([https://github.com/andreribeiro87/arithmetic-coding](https://github.com/andreribeiro87/arithmetic-coding)) |
| `matrixmultiply`    | AVX2-optimized dense matmul for MLP mixer                                                                                            |
| `ndarray`           | N-dimensional arrays for SSM state tensors                                                                                           |
| `hashbrown`         | High-performance HashMap for context tables                                                                                          |
| `rayon`             | Parallel model prediction across model ensemble                                                                                      |
| `serde` + `bincode` | Weight file serialization (MAML checkpoint)                                                                                          |
| `criterion`         | Benchmarking entropy coder throughput                                                                                                |
| `xgboost`           | FFI to libxgboost for meta-selector inference                                                                                        |


---

#### 13. Python Training Infrastructure

All using uv and ruff.
All offline training is done in Python and outputs weight files consumed by the Rust binary:

```
training/
├── train_maml.py           ### MAML meta-training for Mamba3, RWKV, Mixer, APM
├── train_bpe.py            ### BPE merge table for text and code
├── train_learned_reorder.py### Transform policy MLP
├── train_xgboost.py        ### XGBoost meta-selector
├── export_weights.py       ### Converts PyTorch .pt → flat f32 bincode files
└── eval_compression.py     ### Silesia/Canterbury benchmark runner
```

The export step serializes all weights as `Vec<f32>` in `bincode` format, which `maml_init.rs` loads at startup via `include_bytes!` (compile-time embedding) or at runtime from a config path.

---

#### 14. Testing & Validation Strategy

- **Bit-exact decompressor test**: Compress every file in the Silesia corpus; decompress; assert SHA-256 identity.
- **Online update symmetry**: Run compressor and decompressor in lockstep on a 1 MB file; at each byte, assert that both have identical model weight tensors.
- **Compression benchmark**: Track bits-per-byte on Silesia, Canterbury, and Hutter Prize corpora across all compression levels.
- **Speed benchmark**: Use `criterion` to track MB/s throughput of each component independently.

## ML/DL Models in NEXUS-COMPRESS: Full Usage Guide

This is the full, precise breakdown of every ML/DL model in NEXUS-COMPRESS — where each one sits in the pipeline, what inputs it consumes, what it outputs, how it is trained, and how it interacts with everything else.

### The Core Principle: Every Model is a Probability Voter

Before diving into each model individually, the fundamental contract is this: every ML/DL model in the system — statistical or neural — operates as a **probability voter**. At each byte position `i`, it receives the encoded history of bytes `b_0..b_{i-1}` and returns a prediction over what `b_i` will be, expressed as a **logit-stretched** (log-odds) vector of size 256. These votes are then aggregated by the Gated MLP Mixer and corrected by the Neural APM before being consumed by the arihmetic coder. No model "knows" about the others — they are fully decoupled and communicate only through the mixer.

The full prediction call chain per byte is:

```
each Model.predict() → [f32; 256] logits
        ↓
GatedMlpMixer.mix(all_logits) → f32 mixed_logit
        ↓
NeuralApm.correct(mixed_logit, context) → f32 p_corrected
        ↓
ArithmeticCoder.encode(symbol, p_corrected)
```

---

### 1. Mamba3 (Selective State Space Model)

#### Role in the Pipeline

Mamba3 is the **primary long-range neural predictor**. It processes the entire byte stream recurrently and predicts, at every step, a probability distribution over the next byte. Its key contribution is capturing long-range structural dependencies that are completely invisible to any fixed-order Markov model — file headers that determine structure thousands of bytes later, repetition patterns in source code, or XML schema rules. [arxiv](https://arxiv.org/abs/2312.00752)

#### What Makes It Suitable for Compression

Unlike classic SSMs (S4, S5) that compress all input tokens equally into hidden state, Mamba's **selection mechanism** makes the transition matrices `A`, `B`, `C` input-dependent. At each byte, the model decides what to write into its hidden state and what to discard. This is precisely the right inductive bias for compression: a compressor should "remember" the document's structural invariants and forget random noise. Mamba achieves 5× higher throughput than Transformers and scales linearly with sequence length. [towardsdatascience](https://towardsdatascience.com/here-comes-mamba-the-selective-state-space-model-435e5d17a451/)

#### Input / Output

- **Input**: The current hidden state `h ∈ ℝ^d` (default `d = 256`) plus the current byte embedding `e_i ∈ ℝ^d`.
- **Output**: A new hidden state `h'` and a distribution vector `logits ∈ ℝ^{256}` via a linear readout head.
- **Mode used**: The **recurrent (RNN) form**, not the convolutional form. This processes one byte per step in O(d²) time, which is the correct mode for online sequential compression where future bytes are unknown.

#### Training Strategy

- **Offline (Python/PyTorch)**: Trained on large mixed corpora (Project Gutenberg text, Linux kernel source, Silesia binary corpus). The training objective is next-byte prediction (cross-entropy). MAML meta-training (see §7) further tunes the initial weights for fast adaptation.
- **Online (Rust, during compression)**: Only the **selective gate parameters** (`B` and `C` projection matrices) receive micro-SGD updates after each byte. The full `A` matrix (state decay) is frozen to keep inference stable. Learning rate: `η = 2e-4`.
- **Export**: Weights exported as flat `f32` arrays in `bincode` format, embedded via `include_bytes!` in the Rust binary.

#### Interaction with Other Components

Mamba3's logit vector is one of M inputs to the Gated MLP Mixer. In practice, the XGBoost meta-selector (§4) learns to give Mamba3 high confidence weight when processing text files and low weight on random binary blobs, where its predictions are noisy.

---

### 2. RWKV (Receptance Weighted Key Value)

#### Role in the Pipeline

RWKV is the **second long-range neural predictor**, complementing Mamba3 rather than duplicating it. While Mamba3 excels at sparse, content-dependent long-range copy patterns (e.g., "this variable name appeared 3000 bytes ago"), RWKV's **time-decay mechanism** — where older context is exponentially down-weighted by a learned per-channel decay factor — handles smooth temporal trends such as gradually shifting character frequencies in a natural language document. [blog.gopenai](https://blog.gopenai.com/from-transformers-to-rwkv-457ad7b0026f)

#### How RWKV Works at Each Byte

RWKV inference in recurrent (token-by-token) mode is O(1) per token. At each byte position, it maintains: [blog.gopenai](https://blog.gopenai.com/from-transformers-to-rwkv-457ad7b0026f)

- A **time-mixing state** `wkv ∈ ℝ^d`: a running weighted sum of key-value pairs with exponential decay.
- A **channel-mixing state** `r ∈ ℝ^d`: a gated feedforward memory.

The update equations are purely element-wise multiplications and additions — no quadratic attention — making the Rust implementation a straightforward loop over `d` channels with no dynamic memory allocation.

#### Input / Output

- **Input**: Current byte embedding + time-mixing state + channel-mixing state.
- **Output**: Updated states + `logits ∈ ℝ^{256}`.
- **Model size used**: RWKV-tiny (d=128, 2 layers) — small enough for real-time inference, large enough to capture multi-kilobyte context.

#### Training Strategy

- **Offline**: Trained on the same mixed corpus as Mamba3. The training objective is next-byte cross-entropy, same as a language model.
- **Online**: Time-decay vectors `w ∈ ℝ^d` are updated online (they control how fast each channel forgets — these adapt quickly to the current file's temporal statistics). Full model weights are frozen during compression.

#### Interaction with Other Components

RWKV and Mamba3 intentionally model different memory mechanisms. The Gated MLP Mixer learns to blend them: for periodically structured data (audio, sensor streams), RWKV's decaying memory matches the periodic correlation structure better; for structured text with long skip-connections (code with function calls), Mamba3's selective copy wins.

---

### 3. Gated MLP Mixer

#### Role in the Pipeline

The Gated MLP Mixer is the **central arbiter** of the entire system. It takes all M model predictions (from PPM, Markov-N, CTW, SAM, Mamba3, RWKV, KNN, Mondrian Forest, and XGBoost-weighted predictions) and learns — online, byte by byte — how to combine them optimally for the current context. [towardsdatascience](https://towardsdatascience.com/here-comes-mamba-the-selective-state-space-model-435e5d17a451/)

#### Architecture Detail

```
Input z = [logit(p₁), ..., logit(pₘ)] ∈ ℝᴹ   (M ≈ 12–18 active models)

Layer 1:  h = SiLU(W₁ · z + b₁)         h ∈ ℝ⁶⁴
Gate:     g = σ(Wg · z + bg)             g ∈ ℝ⁶⁴  (context-dependent mask)
Gated:    h' = h ⊙ g                     h' ∈ ℝ⁶⁴
Layer 2:  out = W₂ · h' + b₂             out ∈ ℝ²⁵⁶  (symbol logits)
```

The gate `g` is the critical difference from PAQ8px's linear mixer. Because `g` is computed from the same input `z`, the mixer learns that "when PPM and CTW agree strongly, trust them; when they diverge, defer to the neural models." This context-dependent neuron activation is learned entirely online — no pre-training is needed for the mixer itself.

#### Online SGD Update (Every Byte)

After the true byte `y` is revealed:

 \mathcal{L} = -\log p_y 
 W_1, W_g, W_2 \leftarrow W_1, W_g, W_2 - \eta \nabla \mathcal{L} 

This backward pass costs approximately `64 × M + 256 × 64 = 16,448 + 64M` multiply-adds — under 50K FLOPs at M=18, completing in under 1 µs on modern hardware with AVX2.

#### Interaction with Other Components

The mixer's output is a full 256-dimensional logit vector. For **bit-mode** coding (when all models are binary predictors), this collapses to a single logit for the current bit. For **byte-mode** coding (BWT blocks), the full 256-d vector directly feeds the arithmetic coder's symbol probability table.

---

### 4. Neural APM (Adaptive Probability Map)

#### Role in the Pipeline

The APM is the **last calibration stage** before the entropy coder. Even a well-mixed prediction can have systematic biases: file headers have very different statistics from file bodies; the first 4 KB of most files is structurally different from the middle. PAQ8px addresses this with a flat lookup table (stretched probability × context byte), which gives only coarse-grained correction and has no notion of file position. The Neural APM replaces this with a micro-MLP that explicitly receives **positional context**. [arxiv](https://arxiv.org/html/2312.00752v2)

#### Architecture Detail

```
Input:  [p_mixed, b_{-1}/255, b_{-2}/255, sin(pos), cos(pos), sin(pos/100),
         cos(pos/100)]  ∈ ℝ⁸

Hidden: Linear(8 → 16) + ReLU
Output: Linear(16 → 1) → sigmoid → p_corrected ∈ (0, 1)
```

The positional encoding encodes the current byte offset at two scales (fine-grained and coarse-grained sinusoids), so the APM learns that position 0–512 (file header) and position N-256 to N (file footer) behave differently from interior bytes. This cannot be captured by a position-unaware lookup table.

#### What It Corrects

- **Systematic overconfidence**: When all models agree strongly but are wrong (common at structural boundaries like a BWT block start).
- **File-region bias**: Headers often contain magic bytes that deviate from the interior statistics the models were trained on.
- **Model ensemble bias**: When the entire ensemble systematically under-predicts a particular symbol class (e.g., null bytes in binary executables).

#### Online Update

After each byte, cross-entropy loss is backpropagated through the micro-MLP with `η = 5e-4`. At only 16 hidden units, the backward pass is negligible — approximately `8×16 + 16×1 = 144` multiply-adds.

---

### 5. KNN (K-Nearest Neighbors)

#### Role in the Pipeline

KNN operates as a **local pattern memorizer**. Its fundamental premise is different from every other model in the system: instead of learning a global probability model, it asks: "among all previous byte positions whose feature context looked similar to right now, what byte actually followed?" It is particularly powerful for detecting **local recurring motifs** that are too irregular for Markov models but too short for the long-range neural models.

#### Feature Vector Input

KNN operates on the 41-dimensional feature vector described in the architecture document. At each byte position, this vector is computed and a K-nearest neighbor search is performed over a sliding window of past (feature_vector, next_byte) examples.

#### Data Structure: VP-Tree

A **vantage-point tree** is used for O(log n) nearest-neighbor queries. The VP-tree partitions the feature space by choosing a vantage point and splitting examples into those closer than threshold τ and those further. Unlike k-d trees, VP-trees work well in high-dimensional spaces (41 dimensions) because they use a single pivot distance rather than axis-aligned splits. [github](https://github.com/matakshay/NN-Classifier-using-VPTree)

```rust
pub struct VpTree {
    nodes: Vec<VpNode>,
    examples: Vec<(FeatureVec, u8)>,  // (feature, observed_byte)
    window_size: usize,               // FIFO eviction limit (default 4096)
}
```

#### Output: Frequency-Weighted Prediction

KNN finds the K=16 nearest neighbors by Euclidean distance in feature space. The predicted distribution is:

 p_{KNN}(s) = \frac{\sum_{k=1}^{K} w_k \cdot \mathbb{1}[y_k = s]}{\sum_{k=1}^{K} w_k}, \quad w_k = \frac{1}{d_k + \epsilon} 

where `d_k` is the Euclidean distance to the k-th neighbor. This is converted to logits and fed to the Gated MLP Mixer.

#### Online Update

After each byte, the (feature_vector, observed_byte) pair is inserted into the VP-tree. When the window reaches 4096 examples, the oldest entry is evicted (FIFO). The VP-tree is rebuilt lazily every 256 insertions rather than at every step, amortizing rebuild cost to O(log n) per byte on average.

#### Where It Shines

KNN is most effective on **structured binary formats** with recurring field patterns: e.g., a PNG file where every row header looks similar and is always followed by the same filter byte. No statistical or neural model captures this as precisely as a memorized nearest-neighbor match.

---

### 6. XGBoost

#### Role in the Pipeline

XGBoost's role is **not** to predict the next byte directly. Instead, it operates as the **meta-selector**: it predicts, from the 41-dimensional feature vector, which subset of the other models is currently most reliable, and outputs a set of **confidence weights** that are concatenated into the Gated MLP Mixer's input alongside the model logits. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC11895769/)

#### What XGBoost Predicts

XGBoost is trained offline to minimize a regression loss over the **per-model per-byte prediction errors** observed during training on the Silesia corpus. For each byte position in the training corpus, the ground truth for XGBoost is:

```
y_xgb[i, m] = -log(p_m(b_i))   ## cross-entropy of model m at position i
```

XGBoost learns a mapping from the feature vector to a 14-dimensional weight vector (one per model), indicating which models are expected to perform well at this context type. [deepnote](https://deepnote.com/blog/ultimate-guide-to-xgboost-library-in-python)

#### Why XGBoost for This Specific Role

XGBoost's gradient-boosted decision trees excel at **tabular, heterogeneous feature spaces** — exactly the 41-dimensional mixed feature vector containing raw bytes, entropy estimates, PPM logits, and positional encodings. Its decision boundaries are interpretable: e.g., it learns that "if block_type=text AND order-3 PPM logit > 2.5, then upweight PPM-6 and CTW; if block_type=binary AND SAM depth > 12, upweight MatchModel and Mamba3." [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC11895769/)

#### Training and Usage

- **Offline training only** — XGBoost trees are fixed at compression time. Only the Gated MLP Mixer's weights adapt online. This is intentional: the meta-selector's job is a stable structural task (file-type identification and model selection), not an adaptive one.
- **Inference cost**: Evaluating ~200 trees over 41 features costs roughly 3 µs per byte via the `xgboost` FFI crate — acceptable at low-to-mid compression levels. At the fastest compression level (`-1`), XGBoost is disabled.

---

### 7. Mondrian Forest (Online Random Forest)

#### Role in the Pipeline

The Mondrian Forest is the **concept drift detector and regime-switcher**. It is an online random forest based on Mondrian processes — the only forest variant that can grow and split nodes as new data arrives without full retraining. Its role is to detect when the statistical character of the input stream changes mid-file (e.g., a tar archive switching from source code to compressed data to binary object files) and signal the Gated MLP Mixer to rapidly reweight its model preferences. [arxiv](https://arxiv.org/pdf/2602.06456.pdf)

#### How It Detects Drift

Each tree in the Mondrian Forest partitions the feature space via a hierarchical Poisson-process partition (the Mondrian process). At each new byte, the feature vector is scored against all trees. The **online error rate** of the forest — tracked with an exponential moving average — is the drift signal. [arxiv](https://arxiv.org/pdf/2205.07871.pdf)

```rust
pub struct MondrianForest {
    trees: Vec<MondrianTree>,
    error_ema: f32,              // Exponential moving average of classification error
    drift_threshold: f32,        // Configurable; default 0.15
}
```

When `error_ema` rises sharply above `drift_threshold`, the forest:

1. **Flags a regime change** to the Gated MLP Mixer, which responds by resetting its learning rate to a higher value (`η × 5`) for the next 1024 bytes to allow rapid re-adaptation.
2. **Re-initializes the worst-performing tree** in the forest (the one with highest individual error rate), replacing it with a fresh tree seeded on the most recent 256 examples.

#### Why Mondrian Forest and Not ADWIN or a Static Drift Detector

ADWIN and similar drift detectors are statistical hypothesis tests, not predictive models. The Mondrian Forest simultaneously detects drift **and** provides a classification of the new regime (text, binary, structured binary, etc.) as its output, which is fed as an additional feature to the Gated MLP Mixer. This dual purpose — detection plus classification — makes it uniquely useful here. [sweet.ua](https://sweet.ua.pt/gladys/Papers/GamaMedasCastilloRodriguesSBIA04.pdf)

#### Output to the Mixer

The Mondrian Forest outputs a 4-dimensional soft label:

```
[p(text), p(binary), p(structured_binary), p(compressed)]
```

These four values are appended to the Gated MLP Mixer's input vector, giving the mixer explicit knowledge of the current estimated file regime.

---

### 8. MAML (Model-Agnostic Meta-Learning)

#### Role in the Pipeline

MAML is not an inference-time model — it is the **initialization framework** that pre-trains the initial weights for all online-updateable models (Mamba3 gates, RWKV time-decay vectors, Gated MLP Mixer, Neural APM) so that they converge to good predictions within the first few hundred bytes of a new file, rather than the first few thousand. [ubos](https://ubos.tech/maml-kt-addressing-cold-start-problem-in-knowledge-tracing-for-new-students-via-few-shot-model-agnostic-meta-learning/)

#### The Cold Start Problem It Solves

PAQ8px starts with zero knowledge and takes many kilobytes to converge. MAML addresses this by finding an initialization `θ`* such that after just 5–10 gradient steps on the first ~4 KB of any file, the models achieve near-peak prediction accuracy. The mathematical objective is: [oars-workshop.github](https://oars-workshop.github.io/2021/Hu.pdf)

 \theta^* = \arg\min_\theta \sum_{\tau \in \text{file types}} \mathcal{L}*\tau(\theta - \alpha \nabla*\theta \mathcal{L}_\tau^{\text{support}}(\theta)) 

where the outer loss evaluates the adapted parameters on a "query" portion of each file, and `α` is the inner loop learning rate.

#### Python Training Setup

```python
meta_dataset = [
    FileTypeDomain("text/english",   glob("gutenberg/*.txt")),
    FileTypeDomain("source/code",    glob("linux/kernel/**/*.c")),
    FileTypeDomain("binary/elf",     glob("bins/*.elf")),
    FileTypeDomain("structured/xml", glob("data/*.xml")),
    FileTypeDomain("scientific",     glob("data/*.fits")),
    FileTypeDomain("compressed",     glob("archives/*.tar")),
]

for episode in sample_episodes(meta_dataset, n=1000):
    support_bytes = episode[:4096]     ## First 4 KB → inner loop
    query_bytes   = episode[4096:]     ## Rest of file → outer loss

    theta_adapted = inner_loop(theta, support_bytes, steps=10, lr=1e-3)
    meta_loss += compression_loss(theta_adapted, query_bytes)

theta -= 1e-4 * grad(meta_loss, theta)
```

#### What Gets MAML-Initialized at Runtime


| Component           | Parameters that get MAML init           |
| ------------------- | --------------------------------------- |
| Mamba3              | Selective gate projections `B`, `C`     |
| RWKV                | Per-channel time-decay vectors `w`      |
| Gated MLP Mixer     | All weights `W₁, Wg, W₂`                |
| Neural APM          | All weights                             |
| Learned Reorder MLP | All weights (used read-only at runtime) |


The MAML checkpoint is stored as a single `maml_init.bin` file (< 1 MB) embedded in the binary via `include_bytes!`. At compression start, `meta/maml_init.rs` reads this file and initializes all the weight `Vec<f32>` buffers before the first byte is processed.

---

### 9. Learned Reorder MLP (Transform Policy)

#### Role in the Pipeline

This is a small offline-trained MLP that acts as the **transform pipeline controller**. It answers the question: "given the statistical fingerprint of this 64 KB block, which transforms should I apply, in which order, with which parameters?" It is used **read-only** at runtime — no online updates — because its job is structural file-type classification, not sequential prediction. [towardsdatascience](https://towardsdatascience.com/here-comes-mamba-the-selective-state-space-model-435e5d17a451/)

#### Feature Vector Input (32 dimensions)

```
[byte_entropy,         ## Shannon entropy of raw block
 run_density,          ## Fraction of bytes that are part of runs ≥ 4
 bigram_variance,      ## Variance of bigram frequency distribution
 ascii_ratio,          ## Fraction of printable ASCII bytes
 bwt_cost_estimate,    ## Estimated BWT cost via quick SA-IS probe
 null_byte_density,    ## Fraction of 0x00 bytes
 high_byte_density,    ## Fraction of bytes ≥ 0x80
 ...                   ## 25 more histogram and structural features
]
```

#### Output: Transform Action Sequence

The MLP outputs a probability distribution over a discrete action space:

```
actions = {
  APPLY_BWT, APPLY_MTF, APPLY_RLE,
  APPLY_REPAIR, APPLY_DELTA_1, APPLY_DELTA_2, APPLY_DELTA_XOR,
  APPLY_BPE, SKIP_TRANSFORMS
}
```

The top-K actions (by probability) are applied in a fixed dependency order (BWT → MTF → RLE, Re-Pair independent, Delta before BWT). The compressor and decompressor both run the same MLP on the same block features, deterministically selecting the same transform sequence — so no transform metadata needs to be stored in the archive.

---

### 10. BPE Learned Merge Table

#### Role in the Pipeline

BPE (Byte-Pair Encoding) is technically a **transform**, but its merge table is learned via a training process. The merge rules are trained offline on large text and source-code corpora using the standard BPE algorithm (iteratively merging the most frequent byte pair into a new vocabulary symbol). The top 32K merge rules are stored in a static table compiled into the binary. [towardsdatascience](https://towardsdatascience.com/here-comes-mamba-the-selective-state-space-model-435e5d17a451/)

**Online BPE adaptation** augments the static table: a frequency counter tracks the most dominant bigrams in the current compressed stream. When a new bigram surpasses a threshold (top-5 most frequent and not already in the static table), up to 256 additional online merge rules are added. Both compressor and decompressor apply the same rules (deterministically derived from already-decoded bytes), so these online rules are also stored nowhere in the archive.

---

### Full Model Interaction Map

The diagram below summarizes every ML/DL model's position in the prediction pipeline, what it receives, and what it emits:

```
FILE BYTES → [Transform Policy MLP] → TRANSFORMED BYTE STREAM
                     |
                     ↓
        ┌────────────────────────────────────────────────────────────┐
        │              MODEL ENSEMBLE (per-byte prediction)          │
        │                                                            │
        │  [PPM-1..8]       → logits    (classical, no update)       │
        │  [Markov-N]       → logits    (classical, no update)       │
        │  [CTW]            → logits    (Bayesian mixing)            │
        │  [Fenwick-0,1]    → logits    (fast base-rate)             │
        │  [SAM/Match]      → logits    (suffix automaton)           │
        │  [Mamba3]         → logits    (online gate-SGD update)     │
        │  [RWKV]           → logits    (online decay-SGD update)    │
        │  [KNN]            → logits    (VP-tree, FIFO window)       │
        │  [XGBoost]        → confidence weights (fixed, offline)    │
        │  [Mondrian Forest]→ regime label + drift flag              │
        └────────────────────────────────────────────────────────────┘
                     |
                     | All logits + XGBoost weights + regime label
                     ↓
        ┌────────────────────────────────────────────────────────────┐
        │         GATED MLP MIXER  (online SGD every byte)           │
        │         Input: M logits + XGB weights + regime 4-vec       │
        │         Output: p_mixed scalar (for current symbol)        │
        └────────────────────────────────────────────────────────────┘
                     |
                     ↓
        ┌────────────────────────────────────────────────────────────┐
        │         NEURAL APM  (micro-MLP, online SGD every byte)     │
        │         Input: [p_mixed, b_{-1}, b_{-2}, pos_enc]          │
        │         Output: p_corrected                                 │
        └────────────────────────────────────────────────────────────┘
                     |
                     ↓
              ARITHMETIC CODING  → compressed bits
```

---

### Update Schedule Summary


| Model               | Trained Offline? | Updated Online? | Update Target              |
| ------------------- | ---------------- | --------------- | -------------------------- |
| Learned Reorder MLP | ✅ Python/PyTorch | ❌               | — (read-only)              |
| BPE Merge Table     | ✅ Python/BPE     | ✅ +256 rules    | Bigram frequency counter   |
| Mamba3              | ✅ + MAML         | ✅ micro-SGD     | Gate projections `B`, `C`  |
| RWKV                | ✅ + MAML         | ✅ micro-SGD     | Time-decay vectors `w`     |
| KNN                 | ❌                | ✅ every byte    | VP-tree (FIFO window 4096) |
| XGBoost             | ✅ Python         | ❌               | — (fixed trees)            |
| Mondrian Forest     | ❌ (init blank)   | ✅ every byte    | Tree splits + error EMA    |
| Gated MLP Mixer     | ✅ MAML init      | ✅ full SGD      | All weights `W₁, Wg, W₂`   |
| Neural APM          | ✅ MAML init      | ✅ full SGD      | All weights                |


The distinction between **offline-only** (XGBoost, Learned Reorder MLP) and **online-updateable** (everything else) is deliberate. Offline-only models perform structural, stable tasks — file type identification and meta-model selection — where the relationship between features and correct behavior does not change byte-by-byte. Online models perform sequential prediction tasks where the current file's specific statistical character must be tracked continuously. [arxiv](https://arxiv.org/html/2603.00137v1)

## NEXUS-COMPRESS: Full File Compression Pipeline

### Pipeline Overview

The compression of a single file passes through **five sequential phases**: Ingestion, Transform, Prediction, Mixing+Correction, and Entropy Coding. Each phase is synchronous with the byte stream — the system processes the file **one block at a time for transforms**, then **one byte at a time** for everything after. There is no two-pass scheme: every component updates its state and makes its prediction using only what it has already seen.

```
DISK FILE
    │
    ▼
PHASE 0 ── Ingestion & Initialization
    │         Load MAML weights, init all models
    ▼
PHASE 1 ── Block Segmentation & Transform
    │         Learned Reorder MLP → BWT/MTF/RLE/Re-Pair/Δ/BPE
    ▼
PHASE 2 ── Per-Byte Model Ensemble
    │         PPM, Markov, CTW, SAM, Mamba3, RWKV, KNN, Mondrian, XGBoost
    ▼
PHASE 3 ── Gated MLP Mixer + Neural APM
    │         Context-gated mix → calibrated probability
    ▼
PHASE 4 ── Arithmetic Coding
              Emit compressed bytes to output file
```

---

### Phase 0: Ingestion & Initialization

This phase runs **once**, before the first byte is read.

#### 0.1 — Load MAML Checkpoint

```rust
// meta/maml_init.rs
let checkpoint = include_bytes!("../assets/maml_init.bin");
let weights: MamlWeights = bincode::deserialize(checkpoint).unwrap();

mamba3.load_gates(&weights.mamba_b, &weights.mamba_c);
rwkv.load_decay(&weights.rwkv_w);
mixer.load(&weights.mixer_w1, &weights.mixer_wg, &weights.mixer_w2);
apm.load(&weights.apm_w1, &weights.apm_w2);
```

Every online-updateable model starts from the MAML-optimized initialization rather than from zeros. This means even byte 1 has a meaningful prior. MAML was trained so that after 5–10 gradient steps on any file type, the weights are near-optimal — so by byte 4096, every model has already adapted to the specific statistical character of this file. [ubos](https://ubos.tech/maml-kt-addressing-cold-start-problem-in-knowledge-tracing-for-new-students-via-few-shot-model-agnostic-meta-learning/)

#### 0.2 — Initialize Static Models (No Prior State)

These models require no pre-loaded weights — they build their state from scratch by observing the stream:

- `KNN` → empty VP-tree, window = 0 examples
- `MondrianForest` → all trees blank, `error_ema = 0.0`
- `PPM`, `Markov-N`, `CTW`, `Fenwick` → zero-count tables
- `SuffixAutomaton` → initial state (empty suffix)

#### 0.3 — Open Output File and Write Archive Header

The archive header is written first:

```
[4 bytes]  Magic number: 0x4E585043  ("NXPC")
[1 byte]   Compression level (0–9, or 'm')
[8 bytes]  Original file size (u64 LE)
[32 bytes] SHA-256 hash of original file (for integrity check on decompress)
[2 bytes]  BPE online merge count (written after compression; seek-patched)
[N bytes]  BPE online merge table (appended at end, or zeroed if none)
```

---

### Phase 1: Block Segmentation & Transform

The file is read in **blocks** (default 900 KB). For each block:

#### 1.1 — Compute Block Feature Vector (32 dimensions)

Before applying any transform, the Learned Reorder MLP needs a fingerprint of the block. This is computed in a single O(n) pass:

```rust
let features = BlockFeatures {
    byte_entropy:       shannon_entropy(&block),
    run_density:        run_fraction(&block, min_len=4),
    bigram_variance:    bigram_freq_variance(&block),
    ascii_ratio:        block.iter().filter(|&&b| b.is_ascii_graphic()).count() as f32 / n,
    bwt_cost_estimate:  quick_sa_probe(&block),   // O(n) SA-IS on first 4KB only
    null_density:       byte_freq[0x00] / n,
    high_byte_density:  block.iter().filter(|&&b| b >= 0x80).count() as f32 / n,
    // ... 25 more histogram and run-structure features
};
```

#### 1.2 — Learned Reorder MLP: Select Transform Sequence

The 32-d feature vector is passed through the offline-trained MLP (2 layers, 64 hidden units, ReLU). The output is a probability distribution over the discrete transform action space. The top-K actions above a confidence threshold are selected and applied in dependency order:

```
MLP output (example for an English text block):
  APPLY_BWT      → 0.91  ✓ selected
  APPLY_MTF      → 0.89  ✓ selected (depends on BWT)
  APPLY_RLE      → 0.72  ✓ selected (depends on MTF)
  APPLY_BPE      → 0.67  ✓ selected (independent)
  APPLY_DELTA_1  → 0.08  ✗ skipped
  APPLY_REPAIR   → 0.11  ✗ skipped
```

The same MLP runs identically on the decompressor side given the same block bytes (which it will have decoded by then), so the transform sequence is never stored.

#### 1.3 — Apply BWT (SA-IS)

```
INPUT:  "banana$" (block bytes, null-terminated)
SA-IS O(n) suffix array construction
OUTPUT: "annb$aa"  (BWT output) + EOB index (stored as varint in block header)
```

The BWT permutes bytes so that characters with the same context cluster together into runs. This is the single most powerful transform for text and structured binary data — it converts character-independent entropy into highly redundant runs. [ijcaonline](https://www.ijcaonline.org/archives/volume173/number3/rexline-2017-ijca-915261.pdf)

#### 1.4 — Apply MTF

The MTF list is a 256-byte array `[0x00, 0x01, ..., 0xFF]` initially sorted. For each byte in the BWT output:

1. Find its current rank in the list → emit that rank as the output symbol
2. Move the byte to position 0 of the list

After BWT, long runs of the same character produce a run of zeros in the MTF output. The distribution is now heavily skewed toward small integers, making the subsequent entropy coder's job much easier.

#### 1.5 — Apply RLE

Consecutive zero runs from MTF are collapsed into `(0, count)` pairs. Non-zero symbols pass through unchanged. This is applied only when the MTF output's zero-run density exceeds 30% (checked by a single histogram pass).

#### 1.6 — Apply BPE (if selected)

The static BPE merge table (32K rules, pre-trained in Python) is applied as a sequential scan: whenever a bigram matches a merge rule, it is replaced by the corresponding merged token. Then the online BPE frequency counter is checked: if any new bigram has exceeded the threshold during this block, up to 256 new merge rules are appended and applied on top.

#### 1.7 — Block Header Emission

Before the compressed bytes for this block, a small header is written to the output:

```
[1 byte]   Block type flags (which transforms were applied)
[4 bytes]  EOB index for BWT inverse (if BWT was applied)
[2 bytes]  Number of online BPE rules applied in this block
[4 bytes]  Uncompressed block size
```

This is the **only metadata** written — no model weights, no mixer weights, no APM weights.

---

### Phase 2: Per-Byte Model Ensemble

From this point forward, the system processes **one byte at a time** in a strict sequential loop. For each byte position `i` in the transformed block:

#### 2.1 — Build the Feature Vector (41 dimensions)

```rust
let fvec = FeatureVec::build(
    &history[i-8..i],          // last 8 bytes
    &byte_freq_histogram,       // 16-bin coarsened histogram
    &ppm.logits_for_true_byte,  // orders 1–8 PPM predictions
    shannon_entropy_window,     // of last 256 bytes
    i as f32,                   // current file offset (for positional encoding)
    block_metadata,             // block type flags from Phase 1
    sam.current_depth(),        // suffix automaton current depth
);
```

This feature vector is computed **once per byte** and shared by KNN, XGBoost, and Mondrian Forest.

#### 2.2 — Statistical Models Fire in Parallel

These all run independently. In Rust, `rayon::join` parallelizes the independent ones:

```
PPM(orders 1..8)   → predict() → [f32; 256] logits_ppm
Markov-N           → predict() → [f32; 256] logits_markov
CTW                → predict() → [f32; 256] logits_ctw
Fenwick-0, -1      → predict() → [f32; 256] logits_fenwick
SuffixAutomaton    → predict() → [f32; 256] logits_sam
```

Each model reads only its own internal state (context tables, tree nodes, suffix automaton state). No communication between them at this step.

#### 2.3 — Mamba3 Forward Step

```
current_byte_embedding = embedding_table[b_{i-1}]   // lookup in R^256
(h_new, logits_mamba) = mamba3.step(h_prev, current_byte_embedding)
```

The SSM state `h_prev ∈ ℝ^{256}` encodes a compressed summary of the entire stream seen so far. The selective gating mechanism decides what to write into `h_new`: high-signal structural bytes (file magic numbers, tag openings, function names) are strongly written; low-entropy bytes (padding, repeated fill bytes) are weakly written. Output: `logits_mamba ∈ ℝ^{256}`. [arxiv](https://arxiv.org/abs/2312.00752)

#### 2.4 — RWKV Forward Step

```
(wkv_new, r_new, logits_rwkv) = rwkv.step(wkv_prev, r_prev, current_byte_embedding)
```

RWKV's time-mixing state `wkv_prev` decays with each step by a learned per-channel factor `w ∈ ℝ^{128}`. Low-frequency channels (small w) remember the document structure for thousands of bytes; high-frequency channels (large w) track local bigram statistics. This gives RWKV a multi-timescale memory with O(1) inference cost per byte. [blog.gopenai](https://blog.gopenai.com/from-transformers-to-rwkv-457ad7b0026f)

#### 2.5 — KNN Query

```
neighbors = vptree.query(&fvec, k=16)
logits_knn = frequency_weighted_distribution(neighbors)   // → [f32; 256]
```

The VP-tree returns the 16 nearest previous feature vectors by Euclidean distance. Their associated observed bytes form a distance-weighted histogram, converted to logits. If no neighbors are within distance threshold `τ`, KNN abstains (returns uniform prior logits = 0.0). [github](https://github.com/matakshay/NN-Classifier-using-VPTree)

#### 2.6 — XGBoost Meta-Weights

```
confidence_weights = xgboost.predict(&fvec)   // → [f32; 14]  (one per model)
```

XGBoost evaluates ~200 gradient-boosted trees over the 41-d feature vector and returns a 14-dimensional vector of **model confidence weights**. These are **not** probability predictions — they are multipliers that will be applied inside the Gated MLP Mixer to scale each model's logit contribution. For example, on a binary ELF block with deep SAM matches, XGBoost outputs high weight for the SuffixAutomaton and Mamba3, and low weight for PPM-1. [deepnote](https://deepnote.com/blog/ultimate-guide-to-xgboost-library-in-python)

#### 2.7 — Mondrian Forest Step

```
(regime_label, drift_flag) = mondrian_forest.predict_and_update(&fvec, observed_byte_delayed)
// regime_label ∈ R^4:  [p_text, p_binary, p_structured_binary, p_compressed]
// drift_flag: bool — true if error_ema spiked above threshold
```

The Mondrian Forest makes its prediction using only the current feature vector (before observing the true byte at position `i`). After the true byte is revealed (at the end of the byte loop), it updates its tree partitions. If `drift_flag` is true, it signals the mixer to raise its learning rate for the next 1024 bytes. [arxiv](https://arxiv.org/abs/1906.10529)

---

### Phase 3: Gated MLP Mixer + Neural APM

#### 3.1 — Assemble Mixer Input

```rust
let mixer_input: Vec<f32> = [
    logits_ppm,        // [f32; 256] → one logit per symbol
    logits_markov,
    logits_ctw,
    logits_fenwick,
    logits_sam,
    logits_mamba,
    logits_rwkv,
    logits_knn,
    confidence_weights,   // [f32; 14] from XGBoost
    regime_label,         // [f32; 4]  from Mondrian Forest
].concat();
// Total input dimension: 8×256 + 14 + 4 = 2066  (in full symbol mode)
// In bit mode (binary predictions): 8×1 + 14 + 4 = 26
```

The system runs in **bit mode** during neural-model-heavy compression levels (one bit predicted at a time, cycling through bits 7→0 of each byte) and in **byte mode** for BWT/statistical-only blocks.

#### 3.2 — Gated MLP Forward Pass

```
h   = SiLU(W₁ · mixer_input + b₁)         ## W₁ ∈ R^{64×M}
g   = σ(Wg · mixer_input + bg)            ## Wg ∈ R^{64×M}   (context gate)
h'  = h ⊙ g                               ## element-wise gating
out = W₂ · h' + b₂                        ## W₂ ∈ R^{256×64}
p_mixed = softmax(out)[symbol]             ## scalar: probability for this symbol
```

The gate `g` is the critical operation. For a text file, the gate will have learned (online) to activate neurons that correspond to "PPM-6 and CTW are the most reliable here." For a binary ELF at a known structured offset, the gate activates neurons tied to the SAM and Mamba3 logits. This context-dependent specialization is fully learned during compression — no manual weighting.

#### 3.3 — If Drift Flag is True (from Mondrian Forest)

```rust
if drift_flag {
    mixer.learning_rate *= 5.0;              // Spike learning rate
    mixer.lr_decay_counter = 1024;           // Decay back over next 1024 bytes
}
```

This allows the mixer to rapidly re-weight models when the file regime changes (e.g., entering a compressed sub-stream inside a tar archive).

#### 3.4 — Neural APM Forward Pass

```
apm_input = [
    p_mixed,              // scalar from mixer
    b_{i-2} / 255.0,      // two most recent bytes, normalized
    b_{i-1} / 255.0,
    sin(pos),             // positional encodings at two scales
    cos(pos),
    sin(pos / 100.0),
    cos(pos / 100.0),
]                         // total: 7 dimensions

h_apm    = ReLU(W_apm1 · apm_input + b_apm1)   ## W_apm1 ∈ R^{16×7}
p_corrected = σ(W_apm2 · h_apm + b_apm2)        ## scalar ∈ (0, 1)
```

The APM corrects systematic biases. In byte 0–512 (the file header region), the positional encodings are near zero, and the APM has learned that header bytes often have very different statistics (e.g., magic bytes, version fields) that cause all models to be overconfident. The APM applies a learned correction, pulling `p_corrected` toward the empirically correct probability for this file region.

---

### Phase 4: Arithmetic Coding

Everything known about the arithmetic coder is around here.

### Phase 5: Online Model Update (After Each Byte)

After the arithmetic encoder has consumed `p_corrected` and the true byte `b_i` is now known, every online model updates its state. This happens in a fixed order, and the **decompressor performs the exact same updates in the same order** — this is what guarantees decompressor symmetry.

```
── STATISTICAL MODEL UPDATES (deterministic, O(1) each) ──────────────────────
PPM:     context_table[current_context].count[b_i] += 1
Markov:  ngram_table[context_k].count[b_i] += 1  (for k = 1..N)
CTW:     kt_estimator[node].update(b_i)  (walk context tree, update all nodes)
Fenwick: fenwick_tree.update(b_i, delta=1)
SAM:     suffix_automaton.extend(b_i)    (O(1) amortized, online SAM update)

── NEURAL MODEL UPDATES (micro-SGD) ──────────────────────────────────────────
Mamba3:  loss = -log(p_mamba[b_i])
         ∂loss/∂B, ∂loss/∂C computed via autograd (hand-unrolled in Rust)
         B -= η * ∂loss/∂B
         C -= η * ∂loss/∂C

RWKV:    loss = -log(p_rwkv[b_i])
         w -= η * ∂loss/∂w   (time-decay channels only)

── ML MODEL UPDATES ──────────────────────────────────────────────────────────
KNN:     vptree.insert(fvec, b_i)       // add new training example
         if window_size > 4096: vptree.evict_oldest()

Mondrian: mondrian_forest.partial_fit(fvec, b_i)   // split nodes if needed
          error_ema = 0.99*error_ema + 0.01*(predicted_class != b_i)

── MIXER & APM UPDATES (backprop through full mini-graph) ────────────────────
Mixer:   loss = -log(p_mixed[b_i])
         W₁, Wg, W₂ -= η_mixer * ∂loss/∂(W₁, Wg, W₂)

APM:     loss = -log(p_corrected)
         W_apm1, W_apm2 -= η_apm * ∂loss/∂(W_apm1, W_apm2)

── LEARNING RATE DECAY ───────────────────────────────────────────────────────
if mixer.lr_decay_counter > 0:
    mixer.lr_decay_counter -= 1
    mixer.learning_rate = lerp(boosted_lr, base_lr, 1 - counter/1024)
```

This entire update block runs **before moving to byte `i+1`**. No byte is ever predicted with stale weights.

---

### The Full Per-Byte Loop (Pseudocode)

This is the heartbeat of the compressor — every component converges here:

```rust
for (block_idx, block) in file.blocks(size=900_000).enumerate() {
    // ── Phase 1: Transform ────────────────────────────────────────────────
    let features   = compute_block_features(&block);
    let transforms = learned_reorder_mlp.predict(&features);
    let t_block    = apply_transforms(&block, &transforms);
    write_block_header(output, &transforms, t_block.eob_index);

    // ── Phase 2–5: Per-byte loop ──────────────────────────────────────────
    for (i, &byte) in t_block.iter().enumerate() {

        // [Phase 2] Build feature vector
        let fvec = build_feature_vec(i, &history, &ppm, &sam, &block_meta);

        // [Phase 2] All models predict in parallel (rayon)
        let (lp, lm, lc, lf, ls, lmb, lrw, lk) = rayon::join_all!(
            || ppm.predict(),
            || markov.predict(),
            || ctw.predict(),
            || fenwick.predict(),
            || sam.predict(),
            || mamba3.predict(),
            || rwkv.predict(),
            || knn.predict(&fvec),
        );

        // [Phase 2] Meta-selector and drift
        let conf_w      = xgboost.predict(&fvec);
        let (regime, drift) = mondrian.predict(&fvec);

        // [Phase 3] Mix
        if drift { mixer.spike_lr(factor=5.0, steps=1024); }
        let p_mixed     = mixer.forward(&[lp,lm,lc,lf,ls,lmb,lrw,lk], &conf_w, &regime);

        // [Phase 3] Correct
        let p_corrected = apm.forward(p_mixed, history[i-1], history[i-2], i);

        // [Phase 4] Encode
        rans.encode(byte, p_corrected);

        // [Phase 5] Update all models
        ppm.update(byte);
        markov.update(byte);
        ctw.update(byte);
        fenwick.update(byte);
        sam.extend(byte);
        mamba3.update(byte);       // micro-SGD on B, C
        rwkv.update(byte);         // micro-SGD on w
        knn.insert(fvec, byte);
        mondrian.update(fvec, byte);
        mixer.backprop(byte);      // SGD on W₁, Wg, W₂
        apm.backprop(byte);        // SGD on W_apm1, W_apm2

        history.push(byte);
    }

    rans.flush_block(output);
}

write_archive_footer(output);   // BPE online merge table, SHA-256 checksum
```

---

### Component Interaction at a Glance

```
                       FILE BLOCK (900 KB)
                            │
              ┌─────────────▼──────────────┐
              │   Learned Reorder MLP       │  ← block feature vector
              │   (which transforms?)       │
              └─────────────┬──────────────┘
                            │ transform sequence
              ┌─────────────▼──────────────┐
              │   BWT → MTF → RLE          │
              │   BPE / Re-Pair / Δ-delta  │
              └─────────────┬──────────────┘
                            │ transformed bytes (one at a time)
         ┌──────────────────▼──────────────────────┐
         │            PER-BYTE LOOP                  │
         │                                           │
         │  fvec ──────────────────────────────┐     │
         │  (41-d)     PPM/Markov/CTW/Fenwick   │    │
         │             SAM logits               │    │
         │             Mamba3 logits            │    │
         │             RWKV logits    ──────────┤    │
         │             KNN logits               │    │
         │                                      ▼    │
         │        XGBoost conf weights ──► GATED MLP MIXER
         │        Mondrian regime+drift ──►  (online SGD)
         │                                      │    │
         │                               p_mixed│    │
         │                                      ▼    │
         │                              NEURAL APM   │
         │                              (online SGD) │
         │                                      │    │
         │                           p_corrected│    │
         │                                      ▼    │
         │                            ARITHMETIC ENCODER   │
         │                                      │    │
         │  true byte revealed ◄────────────────┘    │
         │  all models update state & weights        │
         └───────────────────────────────────────────┘
                            │
                    compressed bitstream
                            │
                     OUTPUT FILE (.nxc)
```

---

### Decompressor Symmetry: Why Nothing Needs to Be Stored

The decompressor is **bit-for-bit symmetric** with the compressor. At each byte position `i`:

1. It starts with the **same MAML-initialized weights** (same binary).
2. It has already decoded bytes `b_0..b_{i-1}`, so it can compute the **same feature vector**, run the **same model ensemble**, get the **same `p_corrected`** from the APM, and call `rans.decode(p_corrected)` to recover `b_i`.
3. It immediately applies the **same update step** on all models — so its weights at position `i+1` are identical to the compressor's weights at position `i+1`.
4. The **same Learned Reorder MLP** runs on the same decoded block bytes and selects the same inverse transforms in reverse dependency order.

The only things stored in the `.nxc` archive are:

- The block headers (transform flags, BWT EOB index)
- The BPE online merge rules (appended as footer)
- The compressed bitstream itself
- The SHA-256 checksum and original size

No model state, no mixing weights, no APM weights — ever.

## Approach

- **Architecture Separation:** Modern data compression systems consist of two tightly coupled components: modeling and coding. You must maintain a strict architectural separation between these two phases.
- **Custom Modeling:** The modeling component is completely open-ended and must be implemented from scratch by our team. You should explore different trade-offs between compression ratio, computational cost, and implementation complexity. All the try and error must be documented and code mustn't be deleted.
- **Third-Party Coding:** The coding stage must use arithmetic coding/decoding or an equivalent range coder/decoder. You are instructed to find and integrate an existing, highly efficient Rust crate for this, ensuring the original author is properly credited.
- **Strict Constraints:** The solution must be strictly lossless.
- The implementation must be able to run in Linux.
- The application must never exceed a maximum of 8 GB of RAM during operation.
- **Wow Features:** Wrap the core library in a well-documented CLI (e.g., using `clap`) and a TUI (e.g., using `ratatui`) to provide a high-quality user experience and demonstrate high flexibility.

## Compressor

- **Pipeline:** The compressor architecture must flow from the Input File Modeling Coding Compressed File.
- **Modeling Responsibilities:** The modeling stage must seek regularities in the input data and translate them into an estimated probability distribution (or predictive mechanism) for the symbols to be encoded. It will pass these probabilities and symbols to the coding stage.
- **Coding Responsibilities:** The coding stage will use the probability distribution provided by the model to map symbols into bit strings, assigning shorter codewords to more probable events.

## Decompressor

- **Pipeline:** The decompressor architecture must flow from the Compressed File Decoding Modeling Output File.
- **Reconstruction:** The decompression process must exactly reconstruct the original data.
- **Symmetry:** Ensure the decompressor's modeling component perfectly mirrors the compressor's modeling state to accurately feed probability data back into the decoder.

## Rust Guidelines

- **Memory Management:** Strictly monitor allocations. The absolute limit is 8 GB of RAM, but lower footprint is preferred for better evaluation metrics.
- **Performance:** Optimize for a custom metric that balances compression capability, compression speed, and decompression speed.
- **Modularity:** Keep the modeling logic distinctly decoupled from the arithmetic/range coder crate so that different statistical models can be easily swapped and tested.
- **Documentation:** Write thorough rustdocs for all modules, as "readiness to use" and documentation are part of the evaluation.
- **Comments:** Please do not use comments to explain the code. Instead, write clear and self-explanatory code.
- **Testing:** Implement comprehensive unit tests for both the modeling and coding components, as well as integration tests to ensure the compressor and decompressor work correctly together. (This is a bonus)

## MCP's to use

- rust-docs to obtain documentation for all the libaries.

## Learned User Preferences

- Python package entry points in pyproject.toml must use dotted module paths (`ml.main:app`) not filesystem paths (`ml/main:app`)
- Extensionless corpus files in train-data/ must be included in sampling (do not filter by suffix)
- ML training scripts should use package-relative imports (`from ml.features import ...` not `from features import ...`)
- Sampler should support configurable minimum documents per type for each training epoch
- Heuristic model selection should support parametrizable strategies: speed, compression ratio, and balanced trade-off
- Use Polars exclusively for data processing; pandas is not acceptable
- Python 3.14t free-threaded with no GIL is the target runtime; use multithreading wherever possible
- Training scripts must support dataset size limits (`--max-docs`, `--max-chunks`) for rapid testing
- All slow operations must show progress bars (tqdm) with ETA
- Experiment tracking via Weights & Biases is required for training scripts
- Expensive preprocessing must be disk-cached to avoid recomputation across epochs

## Learned Workspace Facts

- Project uses `uv` for Python package management and virtual environments
- Corpus data is located at `train-data/` with Silesia-style layout (top-level files/directories, many extensionless)
- Python ML module is in `ml/` directory with entry point at `ml.main:app`
- Trained model weights are saved to `weights/` directory
- Transform pipeline has fixed dependency order: BWT → MTF → RLE (with optional Delta before BWT, Repair and BPE independent)
- Python 3.14t free-threaded with GIL disabled is the primary runtime environment
- Training corpus contains ~60K chunks from 15 documents in Silesia corpus (~274 MB total)
- Empirical transform evaluation is the primary training bottleneck (3 hours for 2 epochs without caching)
- GPU is NVIDIA RTX 4000 SFF Ada Generation with CUDA support
- Rust bindings `tai_p1_py` provide transform implementations for empirical evaluation
- Parallel processing should prefer threads when GIL is disabled, processes otherwise


# NEXUS-COMPRESS

A general-purpose lossless data compression system built in Rust, developed as the first project for TAI (Teoria Algorítmica da Informação) at Universidade de Aveiro.

The system separates compression into two stages: a **modeling** component that estimates probability distributions for the next symbol, and an **arithmetic coding** stage that maps those probabilities to a compressed bitstream. A machine-learning pipeline (Python) trains heuristics and policies that guide model/transform selection at runtime.

## Team

| Name          | NMec   | Email                     |
| ------------- | ------ | ------------------------- |
| André Ribeiro | 112974 | <andrepedroribeiro@ua.pt> |
| Rúben Garrido | 107927 | <rubengarrido@ua.pt>      |
| Violeta Ramos | 113170 | <vramos@ua.pt>            |

## Repository Structure

```tree
.
├── src/                    # Rust source code (compressor/decompressor library & CLI)
│   ├── main.rs             # CLI entry point
│   ├── lib.rs              # Library root – exports all modules
│   ├── compress.rs         # Compression pipeline (model → arithmetic coder)
│   ├── decompress.rs       # Decompression pipeline
│   ├── header.rs           # Binary archive header format
│   ├── heuristic.rs        # Heuristic model/transform selector (fast, normal, accurate)
│   ├── embedded_weights.rs # Embedded ML weight blobs for self-contained binaries
│   ├── cli/                # CLI argument parsing & command dispatch (clap)
│   ├── model/              # Probability models for arithmetic coding
│   │   ├── order0/         # Static & adaptive order-0 histograms
│   │   ├── markov.rs       # Order-1/2/3 Markov models
│   │   ├── fenwick/        # Fenwick-tree adaptive models (order 0–2)
│   │   ├── ppm/            # PPM variants (lite, z, d, star)
│   │   ├── lz/             # LZ77 & LZ78 coders
│   │   ├── cm/             # Context-mixing models (CMix, FxCmix)
│   │   ├── glibc_rand.rs   # PRNG byte-stream predictor (glibc LCG)
│   │   ├── xgboost/        # XGBoost-based model selector
│   │   └── mondrian_forest/ # Mondrian forest model
│   ├── transformation/     # Preprocessing transforms
│   │   ├── bwt.rs          # Burrows-Wheeler Transform
│   │   ├── mtf.rs          # Move-To-Front coding
│   │   ├── rle.rs          # Run-Length Encoding
│   │   ├── delta.rs        # Delta encoding
│   │   ├── wfc.rs          # Weighted-frequency-count rank coding
│   │   ├── bcj.rs          # x86 branch-address normalization
│   │   ├── color.rs        # YCoCg-R color decorrelation
│   │   ├── predictor.rs    # PNG-style row prediction
│   │   ├── byte_plane.rs   # Byte-plane reordering
│   │   ├── stereo.rs       # Mid/side stereo decorrelation
│   │   ├── wavelet.rs      # 5/3 lifting wavelet
│   │   └── learned_reorder/ # ML-driven transform ordering
│   ├── image_frontend/     # Image decoding & transform evaluation
│   ├── bin/                # Auto-generated per-mode binary stubs (build.rs)
│   ├── bins/               # Binary generation support
│   └── benchmark/          # Built-in benchmarking module
├── build.rs                # Build script – generates per-heuristic binary stubs
├── Cargo.toml              # Rust dependencies & profiles
├── ml/                     # Python ML training infrastructure
│   ├── main.py             # CLI entry point (typer) – `nexus-ml`
│   ├── models.py           # Neural network definitions (MLP, RWKV, etc.)
│   ├── features.py         # Feature extraction for model/transform selection
│   ├── train_xgboost.py    # XGBoost meta-selector training
│   ├── train_learned_reorder.py # Transform policy MLP training
│   ├── train_knn.py        # KNN bootstrap for Rust runtime
│   ├── train_mondrian.py   # Mondrian forest training
│   ├── train_rwkv.py       # RWKV pre-training
│   ├── train_rwkv_maml.py  # RWKV MAML meta-learning
│   ├── export_weights.py   # Export trained weights to Rust-embeddable format
│   ├── eda_corpus.py       # Exploratory data analysis
│   └── weights/            # Trained weight checkpoints
├── tai-p1-py/              # Python bindings (PyO3/maturin)
├── pyproject.toml          # Python project config (uv/hatch)
├── docs/                   # LaTeX paper source
│   └── main.tex            # Article: "NEXUS-COMPRESS: A ML-Guided Lossless Compression System"
├── data/                   # Benchmark corpus files (A–H)
├── train-data/             # ML training corpus
├── results/                # Benchmark results across versions
├── benchmark.sh            # External benchmark runner (gzip, bzip2, xz, zstd, lz4, tai)
├── final-bins/             # Pre-built binaries for each heuristic mode
├── report.pdf              # Final report
└── scripts/                # Utility scripts
```

## Building

### Requirements

- **Rust** (edition 2024, nightly recommended)
- **Python ≥ 3.14** + [uv](https://docs.astral.sh/uv/) (for the ML pipeline)

### Compiling the Rust compressor

```bash
# Debug build (optimised – opt-level 3 is set for dev profile)
cargo build

# Release build (LTO, stripped)
cargo build --release
```

The build script (`build.rs`) auto-generates per-heuristic binary stubs in `src/bin/`. The main binary is `tai-p1`.

### CLI usage

```bash
# Compress
./target/release/tai-p1 compress -i <input> -o <output> --model <model>

# Decompress
./target/release/tai-p1 decompress -i <input> -o <output>

# Benchmark
./target/release/tai-p1 benchmark --data-dir data/
```

Available models: `order0`, `order1`, `order2`, `order3`, `ppm-lite`, `ppm-z`, `ppm-d`, `ppm-star`, `fenwick-order0`, `fenwick-order1`, `fenwick-order2`, `lz77`, `lz78`, `c-mix`, `fx-cmix`, `glibc-rand-byte`, `heuristic-fast`, `heuristic-normal-fast`, `heuristic-normal-accurate`, `heuristic-accurate`.

### ML pipeline

```bash
# Set up virtual environment
uv sync

# Run the ML CLI
uv run nexus-ml --help
```

### tai-p1-py (Python bindings, compile)

```bash
cd tai-p1-py
# Local development build
uv maturin develop --release
# Build wheel for distribution
uv maturin build --release
```

To use the Python bindings do:

```bash
uv add tai-p1-py # Published on PyPI
```

## License

See [LICENSE](LICENSE).

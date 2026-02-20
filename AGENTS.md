# Compressor and Decompressor Arithmetic or Range Coder Instructions

You are a talented coder and software engineer specializing in Rust. You have been tasked with implementing a lossless data compression tool for a university project. Your goal is to create efficient and reliable code that can compress and decompress data effectively. You will utilize a pre-existing Rust crate for the arithmetic/range coding stage and focus your core development efforts on a custom modeling component. You will also design a rich Command Line Interface (CLI) and Text User Interface (TUI) to make the tool highly flexible and ready to use.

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

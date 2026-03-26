# rnnarcuda

Safe Rust wrapper for cuDNN's RNN API, built on [cudarc](https://github.com/chelsea0x3b/cudarc).

Provides safe abstractions for LSTM, GRU, and vanilla RNN operations using cuDNN's
fused kernels, which compute all gates in a single kernel launch for significantly
better GPU performance compared to gate-by-gate implementations.

## Status

Early development. Not yet published to crates.io.

## License

MIT OR Apache-2.0

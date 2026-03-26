//! Safe Rust wrapper for cuDNN's RNN API.
//!
//! Built on [cudarc](https://docs.rs/cudarc) and provides safe
//! abstractions for LSTM, GRU, and vanilla RNN operations using
//! cuDNN's fused kernels.

mod safe;
mod sys;

pub use safe::*;

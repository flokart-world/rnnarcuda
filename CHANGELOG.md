# Changelog

## v0.4.1

### Bug fixes

- Descriptor constructors no longer leak C API resources when a
  subsequent configuration or query call fails mid-construction.
- `DropoutDescriptor` now owns its GPU state memory instead of leaking
  it via a raw pointer — memory is freed when the descriptor is dropped.

## v0.4.0

### Features

- `RNNDescriptor::weight_space_size()` returns packed weight buffer
  size directly — no `RNNRuntime` or data descriptors needed.
- `RNNDescriptor::weight_param_offset()` queries gate weight/bias
  byte offsets within the packed buffer.

### Deprecations

- `RNNRuntime::weight_space_size()` — use `RNNDescriptor::weight_space_size()`
- `RNNRuntime::get_weight_offset()` — use `RNNDescriptor::weight_param_offset()`

Weight queries depend only on RNN topology (input_size, hidden_size,
num_layers, direction), not on sequence length or batch size. Moving
them to `RNNDescriptor` eliminates the need to construct data
descriptors for weight introspection.

## v0.3.0

### Features

- All descriptor types (`CudnnHandle`, `TensorDescriptor`,
  `DropoutDescriptor`, `RNNDescriptor`, `RNNDataDescriptor`) now
  implement `Send`. This allows wrapping them in `Arc<Mutex<...>>`
  for safe cross-thread ownership transfer. Concurrent access must
  still be prevented by the caller (e.g., via `Mutex`).

## v0.2.0

### Breaking changes

- Buffer parameters (`RNNForwardParams`, `RNNBackwardDataParams`,
  `RNNBackwardWeightsParams`, `WeightParamQuery`) now accept
  `&dyn GpuBuffer<T>` / `&mut dyn GpuBufferMut<T>` instead of
  `&CudaSlice<T>` / `&mut CudaSlice<T>`. `CudaSlice<T>` implements
  both traits, so existing call sites compile without changes.

### Features

- `GpuBuffer<T>` and `GpuBufferMut<T>` traits for abstracting GPU
  buffer access — enables non-cudarc memory sources (e.g., cubecl)
- `BorrowedBuffer<T>` wraps a raw CUDA device pointer without
  ownership or deallocation (`unsafe fn from_raw`)

## v0.1.0

Initial release. Safe Rust wrapper for cuDNN's fused RNN kernels.

### Features

- LSTM, GRU, and vanilla RNN (ReLU/tanh) via cuDNN's fused kernels
- Safe forward and backward passes with compile-time buffer type safety
  - Data buffers (`x`, `y`, `hx`, etc.) are `CudaSlice<T>` (f32/f64)
  - Opaque buffers (weights, workspace, reserve) are `CudaSlice<u8>`
- All buffer sizes validated before GPU execution — no silent out-of-bounds
- `RNNRuntime` queries cuDNN for required buffer sizes at construction
- Weight parameter introspection (`get_weight_offset`) for reading and
  writing individual gate weights within the packed weight buffer
- `LSTMConfig` with sensible defaults for common single-layer LSTM use
- `AuxFlags` bitflags for cuDNN auxiliary configuration
- `PADDED_IO_ENABLED` set by default, enabling all unpacked data layouts

### Tested environment

- cuDNN 9.20.0, CUDA 12.6, NVIDIA RTX 3050 (Ampere)

### Supported data types and layouts

- f32 and f64
- Seq-major unpacked and batch-major unpacked data layouts
- Standard RNN algorithm (`CUDNN_RNN_ALGO_STANDARD`)

### Known limitations

- cuDNN's legacy RNN API is used (graph API does not support RNN)
- `CUDNN_WGRAD_MODE_SET` is not supported on cuDNN 9.20; weight
  gradients are always accumulated (ADD mode) — zero the gradient
  buffer before calling `launch_backward_weights()` for fresh gradients

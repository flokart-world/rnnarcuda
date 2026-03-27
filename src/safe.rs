//! cuDNN RNN types and operations.
//!
//! All cuDNN C function calls are contained in this module.
//! Raw handles never leave this module boundary.

use cudarc::cudnn::result::CudnnError;
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::Arc;

use super::sys;

/// Opaque synchronization guard returned by [`GpuBuffer::device_ptr`].
///
/// Must be kept alive until the GPU operation using the pointer is
/// scheduled. Dropping the guard signals that the access is complete.
pub struct BufferGuard<'a>(
    /// Held alive for synchronization; never read directly.
    #[expect(dead_code)]
    Option<Box<dyn Send + 'a>>,
);

/// Read-only access to a GPU buffer.
///
/// Implemented for [`CudaSlice<T>`] (safe) and [`BorrowedBuffer`]
/// (unsafe construction from raw device pointer).
pub trait GpuBuffer<T> {
    /// Number of elements of `T`.
    fn len(&self) -> usize;
    /// Whether the buffer is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Device pointer for read access.
    ///
    /// The returned [`BufferGuard`] must be held alive until the GPU
    /// operation reading this pointer has been scheduled.
    fn device_ptr<'a>(
        &'a self,
        stream: &'a CudaStream,
    ) -> (*const c_void, BufferGuard<'a>);
}

/// Mutable access to a GPU buffer.
pub trait GpuBufferMut<T>: GpuBuffer<T> {
    /// Device pointer for write access.
    ///
    /// The returned [`BufferGuard`] must be held alive until the GPU
    /// operation writing this pointer has been scheduled.
    fn device_ptr_mut<'a>(
        &'a mut self,
        stream: &'a CudaStream,
    ) -> (*mut c_void, BufferGuard<'a>);
}

impl<T> GpuBuffer<T> for CudaSlice<T> {
    fn len(&self) -> usize {
        CudaSlice::len(self)
    }

    fn device_ptr<'a>(
        &'a self,
        stream: &'a CudaStream,
    ) -> (*const c_void, BufferGuard<'a>) {
        let (ptr, guard) = DevicePtr::device_ptr(self, stream);
        (ptr as *const c_void, BufferGuard(Some(Box::new(guard))))
    }
}

impl<T> GpuBufferMut<T> for CudaSlice<T> {
    fn device_ptr_mut<'a>(
        &'a mut self,
        stream: &'a CudaStream,
    ) -> (*mut c_void, BufferGuard<'a>) {
        let (ptr, guard) = DevicePtrMut::device_ptr_mut(self, stream);
        (ptr as *mut c_void, BufferGuard(Some(Box::new(guard))))
    }
}

/// Non-owning GPU buffer from a raw device pointer.
///
/// Does not free memory on drop. The caller is responsible for ensuring
/// the pointer remains valid for the duration of use.
pub struct BorrowedBuffer<T> {
    ptr: u64,
    len: usize,
    marker: PhantomData<*const T>,
}

impl<T> BorrowedBuffer<T> {
    /// Create a borrowed buffer from a raw CUDA device pointer.
    ///
    /// # Safety
    ///
    /// - `ptr` must be a valid CUDA device pointer to at least
    ///   `len * size_of::<T>()` bytes.
    /// - The memory must remain allocated and not concurrently modified
    ///   for the lifetime of this `BorrowedBuffer`.
    pub unsafe fn from_raw(ptr: u64, len: usize) -> Self {
        Self {
            ptr,
            len,
            marker: PhantomData,
        }
    }
}

impl<T> GpuBuffer<T> for BorrowedBuffer<T> {
    fn len(&self) -> usize {
        self.len
    }

    fn device_ptr<'a>(
        &'a self,
        _stream: &'a CudaStream,
    ) -> (*const c_void, BufferGuard<'a>) {
        (self.ptr as *const c_void, BufferGuard(None))
    }
}

impl<T> GpuBufferMut<T> for BorrowedBuffer<T> {
    fn device_ptr_mut<'a>(
        &'a mut self,
        _stream: &'a CudaStream,
    ) -> (*mut c_void, BufferGuard<'a>) {
        (self.ptr as *mut c_void, BufferGuard(None))
    }
}

fn to_result(status: sys::cudnnStatus_t) -> Result<(), CudnnError> {
    match status {
        sys::cudnnStatus_t::CUDNN_STATUS_SUCCESS => Ok(()),
        other => Err(CudnnError(other)),
    }
}

/// RNN cell type.
#[derive(Clone, Copy, Debug)]
pub enum CellMode {
    Lstm,
    Gru,
    RnnRelu,
    RnnTanh,
}

impl CellMode {
    fn to_sys(self) -> sys::cudnnRNNMode_t {
        match self {
            Self::Lstm => sys::cudnnRNNMode_t::CUDNN_LSTM,
            Self::Gru => sys::cudnnRNNMode_t::CUDNN_GRU,
            Self::RnnRelu => sys::cudnnRNNMode_t::CUDNN_RNN_RELU,
            Self::RnnTanh => sys::cudnnRNNMode_t::CUDNN_RNN_TANH,
        }
    }
}

/// RNN algorithm.
#[derive(Clone, Copy, Debug)]
pub enum Algorithm {
    Standard,
    PersistStatic,
    PersistDynamic,
    PersistStaticSmallH,
}

impl Algorithm {
    fn to_sys(self) -> sys::cudnnRNNAlgo_t {
        match self {
            Self::Standard => sys::cudnnRNNAlgo_t::CUDNN_RNN_ALGO_STANDARD,
            Self::PersistStatic => {
                sys::cudnnRNNAlgo_t::CUDNN_RNN_ALGO_PERSIST_STATIC
            }
            Self::PersistDynamic => {
                sys::cudnnRNNAlgo_t::CUDNN_RNN_ALGO_PERSIST_DYNAMIC
            }
            Self::PersistStaticSmallH => {
                sys::cudnnRNNAlgo_t::CUDNN_RNN_ALGO_PERSIST_STATIC_SMALL_H
            }
        }
    }
}

/// Bias configuration for RNN gates.
#[derive(Clone, Copy, Debug)]
pub enum BiasMode {
    NoBias,
    SingleInput,
    Double,
    SingleRecurrent,
}

impl BiasMode {
    fn to_sys(self) -> sys::cudnnRNNBiasMode_t {
        match self {
            Self::NoBias => sys::cudnnRNNBiasMode_t::CUDNN_RNN_NO_BIAS,
            Self::SingleInput => {
                sys::cudnnRNNBiasMode_t::CUDNN_RNN_SINGLE_INP_BIAS
            }
            Self::Double => sys::cudnnRNNBiasMode_t::CUDNN_RNN_DOUBLE_BIAS,
            Self::SingleRecurrent => {
                sys::cudnnRNNBiasMode_t::CUDNN_RNN_SINGLE_REC_BIAS
            }
        }
    }
}

/// RNN direction.
#[derive(Clone, Copy, Debug)]
pub enum Direction {
    Unidirectional,
    Bidirectional,
}

impl Direction {
    fn to_sys(self) -> sys::cudnnDirectionMode_t {
        match self {
            Self::Unidirectional => {
                sys::cudnnDirectionMode_t::CUDNN_UNIDIRECTIONAL
            }
            Self::Bidirectional => {
                sys::cudnnDirectionMode_t::CUDNN_BIDIRECTIONAL
            }
        }
    }
}

/// How the input is transformed before the RNN.
#[derive(Clone, Copy, Debug)]
pub enum InputMode {
    Linear,
    Skip,
}

impl InputMode {
    fn to_sys(self) -> sys::cudnnRNNInputMode_t {
        match self {
            Self::Linear => sys::cudnnRNNInputMode_t::CUDNN_LINEAR_INPUT,
            Self::Skip => sys::cudnnRNNInputMode_t::CUDNN_SKIP_INPUT,
        }
    }
}

/// Math precision mode.
#[derive(Clone, Copy, Debug)]
pub enum MathType {
    Default,
    TensorOp,
    TensorOpAllowConversion,
}

impl MathType {
    fn to_sys(self) -> sys::cudnnMathType_t {
        match self {
            Self::Default => sys::cudnnMathType_t::CUDNN_DEFAULT_MATH,
            Self::TensorOp => sys::cudnnMathType_t::CUDNN_TENSOR_OP_MATH,
            Self::TensorOpAllowConversion => {
                sys::cudnnMathType_t::CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION
            }
        }
    }
}

/// Data layout for RNN sequences.
#[derive(Clone, Copy, Debug)]
pub enum DataLayout {
    SeqMajorUnpacked,
    SeqMajorPacked,
    BatchMajorUnpacked,
}

impl DataLayout {
    fn to_sys(self) -> sys::cudnnRNNDataLayout_t {
        match self {
            Self::SeqMajorUnpacked => {
                sys::cudnnRNNDataLayout_t::CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED
            }
            Self::SeqMajorPacked => {
                sys::cudnnRNNDataLayout_t::CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_PACKED
            }
            Self::BatchMajorUnpacked => {
                sys::cudnnRNNDataLayout_t::CUDNN_RNN_DATA_LAYOUT_BATCH_MAJOR_UNPACKED
            }
        }
    }
}

/// Forward pass mode.
#[derive(Clone, Copy, Debug)]
pub enum ForwardMode {
    Inference,
    Training,
}

impl ForwardMode {
    fn to_sys(self) -> sys::cudnnForwardMode_t {
        match self {
            Self::Inference => {
                sys::cudnnForwardMode_t::CUDNN_FWD_MODE_INFERENCE
            }
            Self::Training => sys::cudnnForwardMode_t::CUDNN_FWD_MODE_TRAINING,
        }
    }
}

/// cuDNN data type mapping for compile-time type safety.
pub trait CudnnDataType {
    #[doc(hidden)]
    const SYS_DATA_TYPE: sys::cudnnDataType_t;
}

impl CudnnDataType for f32 {
    const SYS_DATA_TYPE: sys::cudnnDataType_t =
        sys::cudnnDataType_t::CUDNN_DATA_FLOAT;
}

impl CudnnDataType for f64 {
    const SYS_DATA_TYPE: sys::cudnnDataType_t =
        sys::cudnnDataType_t::CUDNN_DATA_DOUBLE;
}

/// Owns a cuDNN handle tied to a CUDA stream.
pub struct CudnnHandle {
    handle: sys::cudnnHandle_t,
    stream: Arc<CudaStream>,
}

impl CudnnHandle {
    /// Create a new cuDNN handle on the given stream.
    pub fn new(stream: Arc<CudaStream>) -> Result<Self, CudnnError> {
        let mut raw_handle = MaybeUninit::uninit();
        unsafe {
            to_result(sys::cudnnCreate(raw_handle.as_mut_ptr()))?;
        }
        let this = Self {
            handle: unsafe { raw_handle.assume_init() },
            stream,
        };
        unsafe {
            to_result(sys::cudnnSetStream(
                this.handle,
                this.stream.cu_stream() as *mut _,
            ))?;
        }
        Ok(this)
    }
}

impl Drop for CudnnHandle {
    fn drop(&mut self) {
        let handle = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        if !handle.is_null() {
            unsafe { sys::cudnnDestroy(handle) };
        }
    }
}

// cuDNN handles are GPU resources tied to a CUDA context, not a CPU thread.
// Send is safe because ownership transfer between threads does not affect
// the GPU-side state. Concurrent access must be prevented by the caller
// (e.g., via Mutex).
unsafe impl Send for CudnnHandle {}

/// Safe wrapper around `cudnnTensorDescriptor_t`.
pub struct TensorDescriptor<T: CudnnDataType> {
    desc: sys::cudnnTensorDescriptor_t,
    buffer_size: usize,
    marker: PhantomData<T>,
}

impl<T: CudnnDataType> TensorDescriptor<T> {
    /// Create a 3D tensor descriptor for hidden/cell state:
    /// [num_layers, batch_size, hidden_size].
    pub fn new_3d(
        dims: [i32; 3],
        strides: [i32; 3],
    ) -> Result<Self, CudnnError> {
        let mut raw_desc = MaybeUninit::uninit();
        unsafe {
            to_result(sys::cudnnCreateTensorDescriptor(
                raw_desc.as_mut_ptr(),
            ))?;
        }
        let element_count =
            dims[0] as usize * dims[1] as usize * dims[2] as usize;
        let this = Self {
            desc: unsafe { raw_desc.assume_init() },
            buffer_size: element_count * size_of::<T>(),
            marker: PhantomData,
        };
        unsafe {
            to_result(sys::cudnnSetTensorNdDescriptor(
                this.desc,
                T::SYS_DATA_TYPE,
                3,
                dims.as_ptr(),
                strides.as_ptr(),
            ))?;
        }
        Ok(this)
    }

    /// Create an uninitialized descriptor for use as an output
    /// parameter (e.g., `cudnnGetRNNWeightParams`).
    fn empty() -> Result<Self, CudnnError> {
        let mut raw_desc = MaybeUninit::uninit();
        unsafe {
            to_result(sys::cudnnCreateTensorDescriptor(
                raw_desc.as_mut_ptr(),
            ))?;
        }
        Ok(Self {
            desc: unsafe { raw_desc.assume_init() },
            buffer_size: 0,
            marker: PhantomData,
        })
    }

    /// Minimum buffer size in bytes for this tensor.
    pub fn buffer_size(&self) -> usize {
        self.buffer_size
    }
}

impl<T: CudnnDataType> Drop for TensorDescriptor<T> {
    fn drop(&mut self) {
        let desc = std::mem::replace(&mut self.desc, std::ptr::null_mut());
        if !desc.is_null() {
            unsafe {
                sys::cudnnDestroyTensorDescriptor(desc);
            }
        }
    }
}

unsafe impl<T: CudnnDataType> Send for TensorDescriptor<T> {}

/// Manages a cuDNN dropout descriptor and its device state memory.
pub struct DropoutDescriptor {
    // Drop order: desc first (releases cuDNN reference), then GPU memory.
    desc: sys::cudnnDropoutDescriptor_t,
    _states: CudaSlice<u8>,
}

impl DropoutDescriptor {
    /// Create a disabled dropout descriptor (dropout rate = 0).
    /// Still required by `cudnnSetRNNDescriptor_v8`.
    pub fn disabled(cudnn: &CudnnHandle) -> Result<Self, CudnnError> {
        let mut state_size_out = [0usize];
        unsafe {
            to_result(sys::cudnnDropoutGetStatesSize(
                cudnn.handle,
                state_size_out.as_mut_ptr(),
            ))?;
        }
        let state_size = state_size_out[0];

        let states_buffer: CudaSlice<u8> =
            cudnn.stream.alloc_zeros(state_size).map_err(|_| {
                CudnnError(sys::cudnnStatus_t::CUDNN_STATUS_ALLOC_FAILED)
            })?;

        let mut raw_desc = MaybeUninit::uninit();
        unsafe {
            to_result(sys::cudnnCreateDropoutDescriptor(
                raw_desc.as_mut_ptr(),
            ))?;
        }

        let mut this = Self {
            desc: unsafe { raw_desc.assume_init() },
            _states: states_buffer,
        };

        {
            let (states_ptr, _guard) =
                DevicePtrMut::device_ptr_mut(&mut this._states, &cudnn.stream);
            unsafe {
                to_result(sys::cudnnSetDropoutDescriptor(
                    this.desc,
                    cudnn.handle,
                    0.0,
                    states_ptr as *mut c_void,
                    state_size,
                    0,
                ))?;
            }
        }

        Ok(this)
    }
}

impl Drop for DropoutDescriptor {
    fn drop(&mut self) {
        let desc = std::mem::replace(&mut self.desc, std::ptr::null_mut());
        if !desc.is_null() {
            unsafe {
                sys::cudnnDestroyDropoutDescriptor(desc);
            }
        }
    }
}

unsafe impl Send for DropoutDescriptor {}

bitflags::bitflags! {
    /// Auxiliary flags for [`RNNDescriptor`] configuration.
    #[derive(Clone, Copy, Debug)]
    pub struct AuxFlags: u32 {
        /// Required for `BatchMajorUnpacked` and `SeqMajorUnpacked`
        /// data layouts. Safe to set unconditionally.
        const PADDED_IO_ENABLED = 1;
    }
}

/// Configuration for creating an [`RNNDescriptor`].
pub struct RNNConfig<'a> {
    pub cudnn: &'a CudnnHandle,
    pub dropout: &'a DropoutDescriptor,
    pub algo: Algorithm,
    pub cell_mode: CellMode,
    pub bias_mode: BiasMode,
    pub direction: Direction,
    pub input_mode: InputMode,
    pub math_type: MathType,
    pub input_size: i32,
    pub hidden_size: i32,
    pub projection_size: i32,
    pub num_layers: i32,
    pub aux_flags: AuxFlags,
}

/// Simplified configuration for creating an LSTM descriptor.
pub struct LSTMConfig<'a> {
    pub cudnn: &'a CudnnHandle,
    pub dropout: &'a DropoutDescriptor,
    pub input_size: i32,
    pub hidden_size: i32,
}

impl<'a> From<LSTMConfig<'a>> for RNNConfig<'a> {
    fn from(lstm: LSTMConfig<'a>) -> Self {
        Self {
            cudnn: lstm.cudnn,
            dropout: lstm.dropout,
            algo: Algorithm::Standard,
            cell_mode: CellMode::Lstm,
            bias_mode: BiasMode::Double,
            direction: Direction::Unidirectional,
            input_mode: InputMode::Linear,
            math_type: MathType::Default,
            input_size: lstm.input_size,
            hidden_size: lstm.hidden_size,
            projection_size: lstm.hidden_size,
            num_layers: 1,
            aux_flags: AuxFlags::PADDED_IO_ENABLED,
        }
    }
}

/// Safe wrapper around `cudnnRNNDescriptor_t`.
pub struct RNNDescriptor<T: CudnnDataType> {
    desc: sys::cudnnRNNDescriptor_t,
    weight_space_size: usize,
    marker: PhantomData<T>,
}

impl<T: CudnnDataType> RNNDescriptor<T> {
    /// Create and configure an RNN descriptor.
    ///
    /// Queries `weight_space_size` from cuDNN at construction time
    /// (depends only on topology, not on sequence length or batch size).
    pub fn new<'a>(
        config: impl Into<RNNConfig<'a>>,
    ) -> Result<Self, CudnnError> {
        let config = config.into();
        let mut raw_desc = MaybeUninit::uninit();
        unsafe {
            to_result(sys::cudnnCreateRNNDescriptor(raw_desc.as_mut_ptr()))?;
        }
        let mut this = Self {
            desc: unsafe { raw_desc.assume_init() },
            weight_space_size: 0,
            marker: PhantomData,
        };
        unsafe {
            to_result(sys::cudnnSetRNNDescriptor_v8(
                this.desc,
                config.algo.to_sys(),
                config.cell_mode.to_sys(),
                config.bias_mode.to_sys(),
                config.direction.to_sys(),
                config.input_mode.to_sys(),
                T::SYS_DATA_TYPE,
                T::SYS_DATA_TYPE,
                config.math_type.to_sys(),
                config.input_size,
                config.hidden_size,
                config.projection_size,
                config.num_layers,
                config.dropout.desc,
                config.aux_flags.bits(),
            ))?;
        }

        let mut ws_size = [0usize];
        unsafe {
            to_result(sys::cudnnGetRNNWeightSpaceSize(
                config.cudnn.handle,
                this.desc,
                ws_size.as_mut_ptr(),
            ))?;
        }
        this.weight_space_size = ws_size[0];

        Ok(this)
    }

    /// Packed weight buffer size in bytes.
    pub fn weight_space_size(&self) -> usize {
        self.weight_space_size
    }

    /// Query weight/bias byte offset within the packed weight_space.
    pub fn weight_param_offset(
        &self,
        cudnn: &CudnnHandle,
        query: WeightParamQuery<'_>,
    ) -> Result<WeightParamOffset, CudnnError> {
        let stream = &*cudnn.stream;
        let mat_desc = TensorDescriptor::<T>::empty()?;
        let bias_desc = TensorDescriptor::<T>::empty()?;

        let (base_ptr, _base_guard) = query.weight_space.device_ptr(stream);
        let mut mat_ptr: *mut c_void = std::ptr::null_mut();
        let mut bias_ptr: *mut c_void = std::ptr::null_mut();

        unsafe {
            to_result(sys::cudnnGetRNNWeightParams(
                cudnn.handle,
                self.desc,
                query.pseudo_layer,
                self.weight_space_size,
                base_ptr,
                query.lin_layer_id,
                mat_desc.desc,
                &mut mat_ptr,
                bias_desc.desc,
                &mut bias_ptr,
            ))?;
        }

        let matrix =
            (!mat_ptr.is_null()).then(|| mat_ptr as usize - base_ptr as usize);
        let bias = (!bias_ptr.is_null())
            .then(|| bias_ptr as usize - base_ptr as usize);
        Ok(WeightParamOffset { matrix, bias })
    }
}

impl<T: CudnnDataType> Drop for RNNDescriptor<T> {
    fn drop(&mut self) {
        let desc = std::mem::replace(&mut self.desc, std::ptr::null_mut());
        if !desc.is_null() {
            unsafe { sys::cudnnDestroyRNNDescriptor(desc) };
        }
    }
}

unsafe impl<T: CudnnDataType> Send for RNNDescriptor<T> {}

/// Configuration for creating an [`RNNDataDescriptor`].
pub struct RNNDataConfig<'a> {
    pub layout: DataLayout,
    pub max_seq_length: i32,
    pub batch_size: i32,
    pub vector_size: i32,
    pub seq_lengths: &'a [i32],
}

/// Safe wrapper around `cudnnRNNDataDescriptor_t`.
pub struct RNNDataDescriptor<T: CudnnDataType> {
    desc: sys::cudnnRNNDataDescriptor_t,
    batch_size: i32,
    buffer_size: usize,
    marker: PhantomData<T>,
}

impl<T: CudnnDataType> RNNDataDescriptor<T> {
    /// Create and configure an RNN data descriptor.
    ///
    /// `config.seq_lengths` specifies the actual sequence length per
    /// batch element. All values must be <= `config.max_seq_length`.
    pub fn new(config: &RNNDataConfig) -> Result<Self, CudnnError> {
        assert_eq!(
            config.seq_lengths.len(),
            config.batch_size as usize,
            "seq_lengths must have batch_size elements"
        );
        let mut raw_desc = MaybeUninit::uninit();
        unsafe {
            to_result(sys::cudnnCreateRNNDataDescriptor(
                raw_desc.as_mut_ptr(),
            ))?;
        }
        let element_count = config.max_seq_length as usize
            * config.batch_size as usize
            * config.vector_size as usize;
        let this = Self {
            desc: unsafe { raw_desc.assume_init() },
            batch_size: config.batch_size,
            buffer_size: element_count * size_of::<T>(),
            marker: PhantomData,
        };
        unsafe {
            to_result(sys::cudnnSetRNNDataDescriptor(
                this.desc,
                T::SYS_DATA_TYPE,
                config.layout.to_sys(),
                config.max_seq_length,
                config.batch_size,
                config.vector_size,
                config.seq_lengths.as_ptr(),
                std::ptr::null_mut(),
            ))?;
        }
        Ok(this)
    }

    /// Number of sequences in the batch.
    pub fn batch_size(&self) -> i32 {
        self.batch_size
    }

    /// Minimum buffer size in bytes for the sequence data.
    pub fn buffer_size(&self) -> usize {
        self.buffer_size
    }
}

impl<T: CudnnDataType> Drop for RNNDataDescriptor<T> {
    fn drop(&mut self) {
        let desc = std::mem::replace(&mut self.desc, std::ptr::null_mut());
        if !desc.is_null() {
            unsafe { sys::cudnnDestroyRNNDataDescriptor(desc) };
        }
    }
}

unsafe impl<T: CudnnDataType> Send for RNNDataDescriptor<T> {}

/// Device buffers for an RNN forward pass.
pub struct RNNForwardParams<'a, T: CudnnDataType> {
    pub dev_seq_lengths: &'a dyn GpuBuffer<i32>,
    pub x: &'a dyn GpuBuffer<T>,
    pub hx: &'a dyn GpuBuffer<T>,
    pub cx: &'a dyn GpuBuffer<T>,
    pub weight_space: &'a dyn GpuBuffer<u8>,
    pub y: &'a mut dyn GpuBufferMut<T>,
    pub hy: &'a mut dyn GpuBufferMut<T>,
    pub cy: &'a mut dyn GpuBufferMut<T>,
    pub workspace: &'a mut dyn GpuBufferMut<u8>,
    pub reserve_space: &'a mut dyn GpuBufferMut<u8>,
}

/// Device buffers for backward data pass.
pub struct RNNBackwardDataParams<'a, T: CudnnDataType> {
    pub dev_seq_lengths: &'a dyn GpuBuffer<i32>,
    /// Forward output (read-only).
    pub y: &'a dyn GpuBuffer<T>,
    /// Gradient of loss w.r.t. y.
    pub dy: &'a dyn GpuBuffer<T>,
    /// Initial hidden state (read-only).
    pub hx: &'a dyn GpuBuffer<T>,
    /// Gradient of loss w.r.t. final hidden state.
    pub dhy: &'a dyn GpuBuffer<T>,
    /// Initial cell state (read-only).
    pub cx: &'a dyn GpuBuffer<T>,
    /// Gradient of loss w.r.t. final cell state.
    pub dcy: &'a dyn GpuBuffer<T>,
    /// Weight buffer (read-only, same as forward).
    pub weight_space: &'a dyn GpuBuffer<u8>,
    /// Gradient of loss w.r.t. input (output).
    pub dx: &'a mut dyn GpuBufferMut<T>,
    /// Gradient of loss w.r.t. initial hidden state (output).
    pub dhx: &'a mut dyn GpuBufferMut<T>,
    /// Gradient of loss w.r.t. initial cell state (output).
    pub dcx: &'a mut dyn GpuBufferMut<T>,
    /// Workspace from forward pass (mutated).
    pub workspace: &'a mut dyn GpuBufferMut<u8>,
    /// Reserve space from forward pass (mutated).
    pub reserve_space: &'a mut dyn GpuBufferMut<u8>,
}

/// Device buffers for backward weights pass.
pub struct RNNBackwardWeightsParams<'a, T: CudnnDataType> {
    pub dev_seq_lengths: &'a dyn GpuBuffer<i32>,
    /// Forward input (read-only).
    pub x: &'a dyn GpuBuffer<T>,
    /// Initial hidden state (read-only).
    pub hx: &'a dyn GpuBuffer<T>,
    /// Forward output (read-only).
    pub y: &'a dyn GpuBuffer<T>,
    /// Weight gradient buffer (output).
    pub dweight_space: &'a mut dyn GpuBufferMut<u8>,
    /// Workspace from forward pass (mutated).
    pub workspace: &'a mut dyn GpuBufferMut<u8>,
    /// Reserve space from forward pass (mutated).
    pub reserve_space: &'a mut dyn GpuBufferMut<u8>,
}

/// Configuration for constructing an [`RNNRuntime`].
///
/// Bundles descriptor references and the forward mode.
pub struct RNNRuntimeConfig<'a, T: CudnnDataType> {
    pub cudnn: &'a CudnnHandle,
    pub rnn: &'a RNNDescriptor<T>,
    pub x: &'a RNNDataDescriptor<T>,
    pub y: &'a RNNDataDescriptor<T>,
    pub hx: &'a TensorDescriptor<T>,
    pub hy: &'a TensorDescriptor<T>,
    pub cx: &'a TensorDescriptor<T>,
    pub cy: &'a TensorDescriptor<T>,
    pub mode: ForwardMode,
}

/// Byte offsets of a weight matrix and bias within `weight_space`.
pub struct WeightParamOffset {
    /// Offset of the weight matrix, or `None` if absent.
    pub matrix: Option<usize>,
    /// Offset of the bias vector, or `None` if absent.
    pub bias: Option<usize>,
}

/// Identifies a specific weight matrix or bias within `weight_space`.
pub struct WeightParamQuery<'a> {
    pub weight_space: &'a dyn GpuBuffer<u8>,
    /// 0 for input-to-hidden, 1 for hidden-to-hidden
    /// (single-layer unidirectional).
    pub pseudo_layer: i32,
    /// Gate index (LSTM: 0=input, 1=forget, 2=cell, 3=output).
    pub lin_layer_id: i32,
}

/// RNN execution context for forward and backward passes.
///
/// Constructed via [`RNNRuntime::new`], which queries cuDNN for
/// the required buffer sizes.
pub struct RNNRuntime<'a, T: CudnnDataType> {
    config: RNNRuntimeConfig<'a, T>,
    workspace_size: usize,
    reserve_size: usize,
}

impl<T: CudnnDataType> RNNRuntime<'_, T> {
    /// Create a runtime, querying cuDNN for sequence-dependent buffer sizes.
    pub fn new(
        config: RNNRuntimeConfig<'_, T>,
    ) -> Result<RNNRuntime<'_, T>, CudnnError> {
        let mut workspace_size = [0usize];
        let mut reserve_size = [0usize];
        unsafe {
            to_result(sys::cudnnGetRNNTempSpaceSizes(
                config.cudnn.handle,
                config.rnn.desc,
                config.mode.to_sys(),
                config.x.desc,
                workspace_size.as_mut_ptr(),
                reserve_size.as_mut_ptr(),
            ))?;
        }

        Ok(RNNRuntime {
            config,
            workspace_size: workspace_size[0],
            reserve_size: reserve_size[0],
        })
    }

    /// Use [`RNNDescriptor::weight_space_size`] instead.
    #[deprecated(
        since = "0.4.0",
        note = "use RNNDescriptor::weight_space_size"
    )]
    pub fn weight_space_size(&self) -> usize {
        self.config.rnn.weight_space_size()
    }

    /// Required workspace buffer size in bytes.
    pub fn workspace_size(&self) -> usize {
        self.workspace_size
    }

    /// Required reserve space buffer size in bytes.
    ///
    /// Zero for inference mode.
    pub fn reserve_size(&self) -> usize {
        self.reserve_size
    }

    /// Get the byte offset of a weight matrix and bias within
    /// `weight_space`.
    ///
    /// Use [`RNNDescriptor::weight_param_offset`] instead.
    #[deprecated(
        since = "0.4.0",
        note = "use RNNDescriptor::weight_param_offset"
    )]
    pub fn get_weight_offset(
        &self,
        query: WeightParamQuery<'_>,
    ) -> Result<WeightParamOffset, CudnnError> {
        self.config
            .rnn
            .weight_param_offset(self.config.cudnn, query)
    }

    fn query_weight_space_size(&self) -> usize {
        self.config.rnn.weight_space_size()
    }

    /// Execute the RNN forward pass.
    pub fn launch_forward(
        &self,
        params: RNNForwardParams<'_, T>,
    ) -> Result<(), CudnnError> {
        let batch_size = self.config.x.batch_size;
        assert_eq!(
            self.config.y.batch_size, batch_size,
            "xDesc batch_size ({batch_size}) != yDesc batch_size ({})",
            self.config.y.batch_size,
        );
        assert!(
            params.dev_seq_lengths.len() >= batch_size as usize,
            "dev_seq_lengths ({}) shorter than batch_size ({batch_size})",
            params.dev_seq_lengths.len(),
        );
        let element_size = size_of::<T>();
        assert!(
            params.x.len() * element_size >= self.config.x.buffer_size,
            "x buffer too small: {} < {} bytes",
            params.x.len() * element_size,
            self.config.x.buffer_size,
        );
        assert!(
            params.y.len() * element_size >= self.config.y.buffer_size,
            "y buffer too small: {} < {} bytes",
            params.y.len() * element_size,
            self.config.y.buffer_size,
        );
        assert!(
            params.hx.len() * element_size >= self.config.hx.buffer_size,
            "hx buffer too small: {} < {} bytes",
            params.hx.len() * element_size,
            self.config.hx.buffer_size,
        );
        assert!(
            params.hy.len() * element_size >= self.config.hy.buffer_size,
            "hy buffer too small: {} < {} bytes",
            params.hy.len() * element_size,
            self.config.hy.buffer_size,
        );
        assert!(
            params.cx.len() * element_size >= self.config.cx.buffer_size,
            "cx buffer too small: {} < {} bytes",
            params.cx.len() * element_size,
            self.config.cx.buffer_size,
        );
        assert!(
            params.cy.len() * element_size >= self.config.cy.buffer_size,
            "cy buffer too small: {} < {} bytes",
            params.cy.len() * element_size,
            self.config.cy.buffer_size,
        );
        assert!(
            params.weight_space.len() >= self.query_weight_space_size(),
            "weight_space too small: {} < {} bytes",
            params.weight_space.len(),
            self.query_weight_space_size(),
        );
        assert!(
            params.workspace.len() >= self.workspace_size,
            "workspace too small: {} < {} bytes",
            params.workspace.len(),
            self.workspace_size,
        );
        assert!(
            params.reserve_space.len() >= self.reserve_size,
            "reserve_space too small: {} < {} bytes",
            params.reserve_space.len(),
            self.reserve_size,
        );

        let stream = &*self.config.cudnn.stream;

        // Capture actual buffer sizes before mutable borrows
        let actual_weight_size = params.weight_space.len();
        let actual_workspace_size = params.workspace.len();
        let actual_reserve_size = params.reserve_space.len();

        let (seq_ptr, _seq_guard) = params.dev_seq_lengths.device_ptr(stream);
        let (x_ptr, _x_guard) = params.x.device_ptr(stream);
        let (hx_ptr, _hx_guard) = params.hx.device_ptr(stream);
        let (cx_ptr, _cx_guard) = params.cx.device_ptr(stream);
        let (w_ptr, _w_guard) = params.weight_space.device_ptr(stream);

        let (y_ptr, _y_guard) = params.y.device_ptr_mut(stream);
        let (hy_ptr, _hy_guard) = params.hy.device_ptr_mut(stream);
        let (cy_ptr, _cy_guard) = params.cy.device_ptr_mut(stream);
        let (ws_ptr, _ws_guard) = params.workspace.device_ptr_mut(stream);
        let (rs_ptr, _rs_guard) = params.reserve_space.device_ptr_mut(stream);

        unsafe {
            to_result(sys::cudnnRNNForward(
                self.config.cudnn.handle,
                self.config.rnn.desc,
                self.config.mode.to_sys(),
                seq_ptr as *const i32,
                self.config.x.desc,
                x_ptr,
                self.config.y.desc,
                y_ptr,
                self.config.hx.desc,
                hx_ptr,
                hy_ptr,
                self.config.cx.desc,
                cx_ptr,
                cy_ptr,
                actual_weight_size,
                w_ptr,
                actual_workspace_size,
                ws_ptr,
                actual_reserve_size,
                rs_ptr,
            ))
        }
    }

    /// Compute gradients w.r.t. input, hidden, and cell states.
    ///
    /// Must be called after `launch_forward()` with the same
    /// `workspace` and `reserve_space` buffers.
    pub fn launch_backward_data(
        &self,
        params: RNNBackwardDataParams<'_, T>,
    ) -> Result<(), CudnnError> {
        let element_size = size_of::<T>();
        assert!(
            params.y.len() * element_size >= self.config.y.buffer_size,
            "y buffer too small: {} < {} bytes",
            params.y.len() * element_size,
            self.config.y.buffer_size,
        );
        assert!(
            params.dy.len() * element_size >= self.config.y.buffer_size,
            "dy buffer too small: {} < {} bytes",
            params.dy.len() * element_size,
            self.config.y.buffer_size,
        );
        assert!(
            params.dx.len() * element_size >= self.config.x.buffer_size,
            "dx buffer too small: {} < {} bytes",
            params.dx.len() * element_size,
            self.config.x.buffer_size,
        );
        assert!(
            params.hx.len() * element_size >= self.config.hx.buffer_size,
            "hx buffer too small: {} < {} bytes",
            params.hx.len() * element_size,
            self.config.hx.buffer_size,
        );
        assert!(
            params.dhy.len() * element_size >= self.config.hy.buffer_size,
            "dhy buffer too small: {} < {} bytes",
            params.dhy.len() * element_size,
            self.config.hy.buffer_size,
        );
        assert!(
            params.dhx.len() * element_size >= self.config.hx.buffer_size,
            "dhx buffer too small: {} < {} bytes",
            params.dhx.len() * element_size,
            self.config.hx.buffer_size,
        );
        assert!(
            params.cx.len() * element_size >= self.config.cx.buffer_size,
            "cx buffer too small: {} < {} bytes",
            params.cx.len() * element_size,
            self.config.cx.buffer_size,
        );
        assert!(
            params.dcy.len() * element_size >= self.config.cy.buffer_size,
            "dcy buffer too small: {} < {} bytes",
            params.dcy.len() * element_size,
            self.config.cy.buffer_size,
        );
        assert!(
            params.dcx.len() * element_size >= self.config.cx.buffer_size,
            "dcx buffer too small: {} < {} bytes",
            params.dcx.len() * element_size,
            self.config.cx.buffer_size,
        );
        assert!(
            params.weight_space.len() >= self.query_weight_space_size(),
            "weight_space too small: {} < {} bytes",
            params.weight_space.len(),
            self.query_weight_space_size(),
        );
        assert!(
            params.workspace.len() >= self.workspace_size,
            "workspace too small: {} < {} bytes",
            params.workspace.len(),
            self.workspace_size,
        );
        assert!(
            params.reserve_space.len() >= self.reserve_size,
            "reserve_space too small: {} < {} bytes",
            params.reserve_space.len(),
            self.reserve_size,
        );

        let stream = &*self.config.cudnn.stream;

        let actual_weight_size = params.weight_space.len();
        let actual_workspace_size = params.workspace.len();
        let actual_reserve_size = params.reserve_space.len();

        let (seq_ptr, _seq_guard) = params.dev_seq_lengths.device_ptr(stream);
        let (y_ptr, _y_guard) = params.y.device_ptr(stream);
        let (dy_ptr, _dy_guard) = params.dy.device_ptr(stream);
        let (hx_ptr, _hx_guard) = params.hx.device_ptr(stream);
        let (dhy_ptr, _dhy_guard) = params.dhy.device_ptr(stream);
        let (cx_ptr, _cx_guard) = params.cx.device_ptr(stream);
        let (dcy_ptr, _dcy_guard) = params.dcy.device_ptr(stream);
        let (w_ptr, _w_guard) = params.weight_space.device_ptr(stream);

        let (dx_ptr, _dx_guard) = params.dx.device_ptr_mut(stream);
        let (dhx_ptr, _dhx_guard) = params.dhx.device_ptr_mut(stream);
        let (dcx_ptr, _dcx_guard) = params.dcx.device_ptr_mut(stream);
        let (ws_ptr, _ws_guard) = params.workspace.device_ptr_mut(stream);
        let (rs_ptr, _rs_guard) = params.reserve_space.device_ptr_mut(stream);

        unsafe {
            to_result(sys::cudnnRNNBackwardData_v8(
                self.config.cudnn.handle,
                self.config.rnn.desc,
                seq_ptr as *const i32,
                self.config.y.desc,
                y_ptr,
                dy_ptr,
                self.config.x.desc,
                dx_ptr,
                self.config.hx.desc,
                hx_ptr,
                dhy_ptr,
                dhx_ptr,
                self.config.cx.desc,
                cx_ptr,
                dcy_ptr,
                dcx_ptr,
                actual_weight_size,
                w_ptr,
                actual_workspace_size,
                ws_ptr,
                actual_reserve_size,
                rs_ptr,
            ))
        }
    }

    /// Compute gradients w.r.t. weights.
    ///
    /// Gradients are **added** to `dweight_space`. Zero the buffer
    /// before calling if you need a fresh gradient.
    ///
    /// Must be called after `launch_backward_data()` with the same
    /// `workspace` and `reserve_space` buffers.
    pub fn launch_backward_weights(
        &self,
        params: RNNBackwardWeightsParams<'_, T>,
    ) -> Result<(), CudnnError> {
        let element_size = size_of::<T>();
        assert!(
            params.x.len() * element_size >= self.config.x.buffer_size,
            "x buffer too small: {} < {} bytes",
            params.x.len() * element_size,
            self.config.x.buffer_size,
        );
        assert!(
            params.hx.len() * element_size >= self.config.hx.buffer_size,
            "hx buffer too small: {} < {} bytes",
            params.hx.len() * element_size,
            self.config.hx.buffer_size,
        );
        assert!(
            params.y.len() * element_size >= self.config.y.buffer_size,
            "y buffer too small: {} < {} bytes",
            params.y.len() * element_size,
            self.config.y.buffer_size,
        );
        assert!(
            params.dweight_space.len() >= self.query_weight_space_size(),
            "dweight_space too small: {} < {} bytes",
            params.dweight_space.len(),
            self.query_weight_space_size(),
        );
        assert!(
            params.workspace.len() >= self.workspace_size,
            "workspace too small: {} < {} bytes",
            params.workspace.len(),
            self.workspace_size,
        );
        assert!(
            params.reserve_space.len() >= self.reserve_size,
            "reserve_space too small: {} < {} bytes",
            params.reserve_space.len(),
            self.reserve_size,
        );

        let stream = &*self.config.cudnn.stream;

        let actual_dweight_size = params.dweight_space.len();
        let actual_workspace_size = params.workspace.len();
        let actual_reserve_size = params.reserve_space.len();

        let (seq_ptr, _seq_guard) = params.dev_seq_lengths.device_ptr(stream);
        let (x_ptr, _x_guard) = params.x.device_ptr(stream);
        let (hx_ptr, _hx_guard) = params.hx.device_ptr(stream);
        let (y_ptr, _y_guard) = params.y.device_ptr(stream);

        let (dw_ptr, _dw_guard) = params.dweight_space.device_ptr_mut(stream);
        let (ws_ptr, _ws_guard) = params.workspace.device_ptr_mut(stream);
        let (rs_ptr, _rs_guard) = params.reserve_space.device_ptr_mut(stream);

        unsafe {
            to_result(sys::cudnnRNNBackwardWeights_v8(
                self.config.cudnn.handle,
                self.config.rnn.desc,
                sys::cudnnWgradMode_t::CUDNN_WGRAD_MODE_ADD,
                seq_ptr as *const i32,
                self.config.x.desc,
                x_ptr,
                self.config.hx.desc,
                hx_ptr,
                self.config.y.desc,
                y_ptr,
                actual_dweight_size,
                dw_ptr,
                actual_workspace_size,
                ws_ptr,
                actual_reserve_size,
                rs_ptr,
            ))
        }
    }
}

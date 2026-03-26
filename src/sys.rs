//! Internal re-exports of cuDNN types from cudarc's sys layer.

pub use cudarc::cudnn::sys::{
    // Handle
    cudnnCreate,
    // Dropout descriptor
    cudnnCreateDropoutDescriptor,
    // RNN data descriptor
    cudnnCreateRNNDataDescriptor,
    // RNN descriptor
    cudnnCreateRNNDescriptor,
    // Tensor descriptor
    cudnnCreateTensorDescriptor,
    cudnnDataType_t,
    cudnnDestroy,
    cudnnDestroyDropoutDescriptor,
    cudnnDestroyRNNDataDescriptor,
    cudnnDestroyRNNDescriptor,
    cudnnDestroyTensorDescriptor,
    // Direction and math
    cudnnDirectionMode_t,
    cudnnDropoutDescriptor_t,
    cudnnDropoutGetStatesSize,
    // Forward mode
    cudnnForwardMode_t,
    // Query functions
    cudnnGetRNNTempSpaceSizes,
    cudnnGetRNNWeightParams,
    cudnnGetRNNWeightSpaceSize,
    cudnnHandle_t,
    cudnnMathType_t,
    cudnnRNNAlgo_t,
    // Operations
    cudnnRNNBackwardData_v8,
    cudnnRNNBackwardWeights_v8,
    cudnnRNNBiasMode_t,
    cudnnRNNDataDescriptor_t,
    cudnnRNNDataLayout_t,
    cudnnRNNDescriptor_t,
    cudnnRNNForward,
    cudnnRNNInputMode_t,
    cudnnRNNMode_t,
    cudnnSetDropoutDescriptor,
    cudnnSetRNNDataDescriptor,
    cudnnSetRNNDescriptor_v8,
    cudnnSetStream,
    cudnnSetTensorNdDescriptor,
    // Status and data types
    cudnnStatus_t,
    cudnnTensorDescriptor_t,
    // Weight gradient mode
    cudnnWgradMode_t,
};

use cudarc::driver::{CudaContext, CudaSlice};
use rnnarcuda::{
    CudnnHandle, DataLayout, DropoutDescriptor, ForwardMode, LSTMConfig,
    RNNBackwardDataParams, RNNBackwardWeightsParams, RNNDataConfig,
    RNNDataDescriptor, RNNDescriptor, RNNForwardParams, RNNRuntime,
    RNNRuntimeConfig, TensorDescriptor, WeightParamQuery,
};

#[test]
fn lstm_config_sets_defaults() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let cudnn = CudnnHandle::new(stream).unwrap();
    let dropout = DropoutDescriptor::disabled(&cudnn).unwrap();

    let config = LSTMConfig {
        cudnn: &cudnn,
        dropout: &dropout,
        input_size: 384,
        hidden_size: 128,
    };
    let rnn_config: rnnarcuda::RNNConfig = config.into();

    assert_eq!(rnn_config.input_size, 384);
    assert_eq!(rnn_config.hidden_size, 128);
    assert_eq!(rnn_config.num_layers, 1);
    assert_eq!(rnn_config.projection_size, 128);
}

#[test]
fn rnn_descriptor_accepts_lstm_config() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let cudnn = CudnnHandle::new(stream).unwrap();
    let dropout = DropoutDescriptor::disabled(&cudnn).unwrap();

    let _descriptor = RNNDescriptor::<f32>::new(LSTMConfig {
        cudnn: &cudnn,
        dropout: &dropout,
        input_size: 384,
        hidden_size: 128,
    })
    .unwrap();
}

#[test]
fn runtime_queries_nonzero_buffer_sizes() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let cudnn = CudnnHandle::new(stream).unwrap();
    let dropout = DropoutDescriptor::disabled(&cudnn).unwrap();

    let rnn = RNNDescriptor::<f32>::new(LSTMConfig {
        cudnn: &cudnn,
        dropout: &dropout,
        input_size: 384,
        hidden_size: 128,
    })
    .unwrap();

    let seq_lengths = [10i32];
    let x_desc = RNNDataDescriptor::<f32>::new(&RNNDataConfig {
        layout: DataLayout::SeqMajorUnpacked,
        max_seq_length: 10,
        batch_size: 1,
        vector_size: 384,
        seq_lengths: &seq_lengths,
    })
    .unwrap();
    let y_desc = RNNDataDescriptor::<f32>::new(&RNNDataConfig {
        layout: DataLayout::SeqMajorUnpacked,
        max_seq_length: 10,
        batch_size: 1,
        vector_size: 128,
        seq_lengths: &seq_lengths,
    })
    .unwrap();

    let hidden_dims = [1i32, 1, 128];
    let hidden_strides = [128i32, 128, 1];
    let hx =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let hy =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let cx =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let cy =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();

    let runtime = RNNRuntime::new(RNNRuntimeConfig {
        cudnn: &cudnn,
        rnn: &rnn,
        x: &x_desc,
        y: &y_desc,
        hx: &hx,
        hy: &hy,
        cx: &cx,
        cy: &cy,
        mode: ForwardMode::Training,
    })
    .unwrap();

    assert!(rnn.weight_space_size() > 0);
    assert!(runtime.workspace_size() > 0);
    assert!(runtime.reserve_size() > 0);
}

#[test]
fn forward_and_backward_launch_succeeds() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let cudnn = CudnnHandle::new(stream.clone()).unwrap();
    let dropout = DropoutDescriptor::disabled(&cudnn).unwrap();

    let input_size = 384;
    let hidden_size = 128;
    let batch_size = 2i32;
    let seq_length = 10i32;
    let num_layers = 1i32;

    let rnn = RNNDescriptor::<f32>::new(LSTMConfig {
        cudnn: &cudnn,
        dropout: &dropout,
        input_size,
        hidden_size,
    })
    .unwrap();

    let seq_lengths = vec![seq_length; batch_size as usize];
    let x_desc = RNNDataDescriptor::<f32>::new(&RNNDataConfig {
        layout: DataLayout::SeqMajorUnpacked,
        max_seq_length: seq_length,
        batch_size,
        vector_size: input_size,
        seq_lengths: &seq_lengths,
    })
    .unwrap();
    let y_desc = RNNDataDescriptor::<f32>::new(&RNNDataConfig {
        layout: DataLayout::SeqMajorUnpacked,
        max_seq_length: seq_length,
        batch_size,
        vector_size: hidden_size,
        seq_lengths: &seq_lengths,
    })
    .unwrap();

    let hidden_dims = [num_layers, batch_size, hidden_size];
    let hidden_strides = [batch_size * hidden_size, hidden_size, 1];
    let hx_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let hy_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let cx_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let cy_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();

    let runtime = RNNRuntime::new(RNNRuntimeConfig {
        cudnn: &cudnn,
        rnn: &rnn,
        x: &x_desc,
        y: &y_desc,
        hx: &hx_desc,
        hy: &hy_desc,
        cx: &cx_desc,
        cy: &cy_desc,
        mode: ForwardMode::Training,
    })
    .unwrap();

    let x_elems = (batch_size * seq_length * input_size) as usize;
    let h_elems = (num_layers * batch_size * hidden_size) as usize;
    let y_elems = (batch_size * seq_length * hidden_size) as usize;

    let x_buf: CudaSlice<f32> = stream.alloc_zeros(x_elems).unwrap();
    let hx_buf: CudaSlice<f32> = stream.alloc_zeros(h_elems).unwrap();
    let cx_buf: CudaSlice<f32> = stream.alloc_zeros(h_elems).unwrap();
    let ws_size = rnn.weight_space_size();
    let w_buf: CudaSlice<u8> = stream.alloc_zeros(ws_size).unwrap();

    let mut y_buf: CudaSlice<f32> = stream.alloc_zeros(y_elems).unwrap();
    let mut hy_buf: CudaSlice<f32> = stream.alloc_zeros(h_elems).unwrap();
    let mut cy_buf: CudaSlice<f32> = stream.alloc_zeros(h_elems).unwrap();
    let mut ws_buf: CudaSlice<u8> =
        stream.alloc_zeros(runtime.workspace_size()).unwrap();
    let mut rs_buf: CudaSlice<u8> =
        stream.alloc_zeros(runtime.reserve_size()).unwrap();

    let dev_seq_lengths: CudaSlice<i32> =
        stream.clone_htod(&seq_lengths).unwrap();

    let params = RNNForwardParams {
        dev_seq_lengths: &dev_seq_lengths,
        x: &x_buf,
        hx: &hx_buf,
        cx: &cx_buf,
        weight_space: &w_buf,
        y: &mut y_buf,
        hy: &mut hy_buf,
        cy: &mut cy_buf,
        workspace: &mut ws_buf,
        reserve_space: &mut rs_buf,
    };

    runtime.launch_forward(params).unwrap();

    // -- backward data --
    let mut dx_buf: CudaSlice<f32> = stream.alloc_zeros(x_elems).unwrap();
    let mut dhx_buf: CudaSlice<f32> = stream.alloc_zeros(h_elems).unwrap();
    let mut dcx_buf: CudaSlice<f32> = stream.alloc_zeros(h_elems).unwrap();
    let dy_buf: CudaSlice<f32> = stream.alloc_zeros(y_elems).unwrap();
    let dhy_buf: CudaSlice<f32> = stream.alloc_zeros(h_elems).unwrap();
    let dcy_buf: CudaSlice<f32> = stream.alloc_zeros(h_elems).unwrap();

    runtime
        .launch_backward_data(RNNBackwardDataParams {
            dev_seq_lengths: &dev_seq_lengths,
            y: &y_buf,
            dy: &dy_buf,
            hx: &hx_buf,
            dhy: &dhy_buf,
            cx: &cx_buf,
            dcy: &dcy_buf,
            weight_space: &w_buf,
            dx: &mut dx_buf,
            dhx: &mut dhx_buf,
            dcx: &mut dcx_buf,
            workspace: &mut ws_buf,
            reserve_space: &mut rs_buf,
        })
        .unwrap();

    // -- backward weights --
    let mut dw_buf: CudaSlice<u8> = stream.alloc_zeros(ws_size).unwrap();

    runtime
        .launch_backward_weights(RNNBackwardWeightsParams {
            dev_seq_lengths: &dev_seq_lengths,
            x: &x_buf,
            hx: &hx_buf,
            y: &y_buf,
            dweight_space: &mut dw_buf,
            workspace: &mut ws_buf,
            reserve_space: &mut rs_buf,
        })
        .unwrap();
}

#[test]
fn forward_produces_known_output_for_known_weights() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let cudnn = CudnnHandle::new(stream.clone()).unwrap();
    let dropout = DropoutDescriptor::disabled(&cudnn).unwrap();

    let input_size = 1;
    let hidden_size = 1;
    let batch_size = 1i32;
    let seq_length = 1i32;

    let rnn = RNNDescriptor::<f32>::new(LSTMConfig {
        cudnn: &cudnn,
        dropout: &dropout,
        input_size,
        hidden_size,
    })
    .unwrap();

    let seq_lengths = [seq_length];
    let x_desc = RNNDataDescriptor::<f32>::new(&RNNDataConfig {
        layout: DataLayout::SeqMajorUnpacked,
        max_seq_length: seq_length,
        batch_size,
        vector_size: input_size,
        seq_lengths: &seq_lengths,
    })
    .unwrap();
    let y_desc = RNNDataDescriptor::<f32>::new(&RNNDataConfig {
        layout: DataLayout::SeqMajorUnpacked,
        max_seq_length: seq_length,
        batch_size,
        vector_size: hidden_size,
        seq_lengths: &seq_lengths,
    })
    .unwrap();

    let hidden_dims = [1i32, batch_size, hidden_size];
    let hidden_strides = [batch_size * hidden_size, hidden_size, 1];
    let hx_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let hy_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let cx_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let cy_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();

    let runtime = RNNRuntime::new(RNNRuntimeConfig {
        cudnn: &cudnn,
        rnn: &rnn,
        x: &x_desc,
        y: &y_desc,
        hx: &hx_desc,
        hy: &hy_desc,
        cx: &cx_desc,
        cy: &cy_desc,
        mode: ForwardMode::Inference,
    })
    .unwrap();

    // Set all weight matrices to 0.1, all biases to 0.0
    let weight_val: f32 = 0.1;
    let weight_bytes = weight_val.to_ne_bytes();
    let ws_size = rnn.weight_space_size();
    let mut w_buf: CudaSlice<u8> = stream.alloc_zeros(ws_size).unwrap();

    // LSTM has 8 linLayerIDs (4 gates × {input, hidden})
    // pseudoLayer 0 = input weights, pseudoLayer 1 = recurrent weights
    // But cuDNN v8 API uses pseudoLayer=0 for all in single-layer
    // and linLayerID 0..7 for the 8 weight matrices
    for lin_id in 0..8 {
        let offsets = rnn
            .weight_param_offset(
                &cudnn,
                WeightParamQuery {
                    weight_space: &w_buf,
                    pseudo_layer: 0,
                    lin_layer_id: lin_id,
                },
            )
            .unwrap();
        if let Some(offset) = offsets.matrix {
            let mut view = w_buf.slice_mut(offset..offset + 4);
            stream.memcpy_htod(&weight_bytes, &mut view).unwrap();
        }
    }

    // Input: x=1.0, hx=0.0, cx=0.0
    let x_buf: CudaSlice<f32> = stream.clone_htod(&[1.0f32]).unwrap();
    let hx_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let cx_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();

    let mut y_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut hy_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut cy_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut ws_buf: CudaSlice<u8> =
        stream.alloc_zeros(runtime.workspace_size()).unwrap();
    let mut rs_buf: CudaSlice<u8> =
        stream.alloc_zeros(runtime.reserve_size()).unwrap();

    let dev_seq_lengths: CudaSlice<i32> =
        stream.clone_htod(&seq_lengths).unwrap();

    runtime
        .launch_forward(RNNForwardParams {
            dev_seq_lengths: &dev_seq_lengths,
            x: &x_buf,
            hx: &hx_buf,
            cx: &cx_buf,
            weight_space: &w_buf,
            y: &mut y_buf,
            hy: &mut hy_buf,
            cy: &mut cy_buf,
            workspace: &mut ws_buf,
            reserve_space: &mut rs_buf,
        })
        .unwrap();

    // Read results back to host
    let y_host = stream.clone_dtoh(&y_buf).unwrap();
    let cy_host = stream.clone_dtoh(&cy_buf).unwrap();

    // Expected values (LSTM equations with all weights=0.1, biases=0,
    // x=1, hx=0, cx=0):
    //   i = σ(0.1*1 + 0.1*0) = σ(0.1)
    //   f = σ(0.1)
    //   g = tanh(0.1)
    //   o = σ(0.1)
    //   c' = f*0 + i*g = σ(0.1)*tanh(0.1)
    //   h' = o*tanh(c')
    let sigmoid_01 = 1.0 / (1.0 + (-0.1f64).exp());
    let tanh_01 = 0.1f64.tanh();
    let expected_cy = sigmoid_01 * tanh_01;
    let expected_hy = sigmoid_01 * expected_cy.tanh();

    let tolerance = 1e-5;
    assert!(
        (y_host[0] as f64 - expected_hy).abs() < tolerance,
        "y mismatch: got {}, expected {expected_hy}",
        y_host[0],
    );
    assert!(
        (cy_host[0] as f64 - expected_cy).abs() < tolerance,
        "cy mismatch: got {}, expected {expected_cy}",
        cy_host[0],
    );
}

#[test]
fn backward_produces_known_gradients_for_known_weights() {
    let context = CudaContext::new(0).unwrap();
    let stream = context.default_stream();
    let cudnn = CudnnHandle::new(stream.clone()).unwrap();
    let dropout = DropoutDescriptor::disabled(&cudnn).unwrap();

    let input_size = 1;
    let hidden_size = 1;
    let batch_size = 1i32;
    let seq_length = 1i32;

    let rnn = RNNDescriptor::<f32>::new(LSTMConfig {
        cudnn: &cudnn,
        dropout: &dropout,
        input_size,
        hidden_size,
    })
    .unwrap();

    let seq_lengths = [seq_length];
    let x_desc = RNNDataDescriptor::<f32>::new(&RNNDataConfig {
        layout: DataLayout::SeqMajorUnpacked,
        max_seq_length: seq_length,
        batch_size,
        vector_size: input_size,
        seq_lengths: &seq_lengths,
    })
    .unwrap();
    let y_desc = RNNDataDescriptor::<f32>::new(&RNNDataConfig {
        layout: DataLayout::SeqMajorUnpacked,
        max_seq_length: seq_length,
        batch_size,
        vector_size: hidden_size,
        seq_lengths: &seq_lengths,
    })
    .unwrap();

    let hidden_dims = [1i32, batch_size, hidden_size];
    let hidden_strides = [batch_size * hidden_size, hidden_size, 1];
    let hx_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let hy_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let cx_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();
    let cy_desc =
        TensorDescriptor::<f32>::new_3d(hidden_dims, hidden_strides).unwrap();

    let runtime = RNNRuntime::new(RNNRuntimeConfig {
        cudnn: &cudnn,
        rnn: &rnn,
        x: &x_desc,
        y: &y_desc,
        hx: &hx_desc,
        hy: &hy_desc,
        cx: &cx_desc,
        cy: &cy_desc,
        mode: ForwardMode::Training,
    })
    .unwrap();

    // Set all weight matrices to 0.1, biases to 0.0
    let weight_val: f32 = 0.1;
    let weight_bytes = weight_val.to_ne_bytes();
    let ws_size = rnn.weight_space_size();
    let mut w_buf: CudaSlice<u8> = stream.alloc_zeros(ws_size).unwrap();
    for lin_id in 0..8 {
        let offsets = rnn
            .weight_param_offset(
                &cudnn,
                WeightParamQuery {
                    weight_space: &w_buf,
                    pseudo_layer: 0,
                    lin_layer_id: lin_id,
                },
            )
            .unwrap();
        if let Some(offset) = offsets.matrix {
            let mut view = w_buf.slice_mut(offset..offset + 4);
            stream.memcpy_htod(&weight_bytes, &mut view).unwrap();
        }
    }

    // Forward pass (x=1.0, hx=0, cx=0)
    let x_buf: CudaSlice<f32> = stream.clone_htod(&[1.0f32]).unwrap();
    let hx_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let cx_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut y_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut hy_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut cy_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut ws_buf: CudaSlice<u8> =
        stream.alloc_zeros(runtime.workspace_size()).unwrap();
    let mut rs_buf: CudaSlice<u8> =
        stream.alloc_zeros(runtime.reserve_size()).unwrap();
    let dev_seq_lengths: CudaSlice<i32> =
        stream.clone_htod(&seq_lengths).unwrap();

    runtime
        .launch_forward(RNNForwardParams {
            dev_seq_lengths: &dev_seq_lengths,
            x: &x_buf,
            hx: &hx_buf,
            cx: &cx_buf,
            weight_space: &w_buf,
            y: &mut y_buf,
            hy: &mut hy_buf,
            cy: &mut cy_buf,
            workspace: &mut ws_buf,
            reserve_space: &mut rs_buf,
        })
        .unwrap();

    // Backward data (dy=1.0, dhy=0, dcy=0)
    let dy_buf: CudaSlice<f32> = stream.clone_htod(&[1.0f32]).unwrap();
    let dhy_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let dcy_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut dx_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut dhx_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();
    let mut dcx_buf: CudaSlice<f32> = stream.alloc_zeros(1).unwrap();

    runtime
        .launch_backward_data(RNNBackwardDataParams {
            dev_seq_lengths: &dev_seq_lengths,
            y: &y_buf,
            dy: &dy_buf,
            hx: &hx_buf,
            dhy: &dhy_buf,
            cx: &cx_buf,
            dcy: &dcy_buf,
            weight_space: &w_buf,
            dx: &mut dx_buf,
            dhx: &mut dhx_buf,
            dcx: &mut dcx_buf,
            workspace: &mut ws_buf,
            reserve_space: &mut rs_buf,
        })
        .unwrap();

    let dx_host = stream.clone_dtoh(&dx_buf).unwrap();

    // Hand-computed expected dx:
    //   Forward intermediates:
    //   i = f = o = σ(0.1), g = tanh(0.1), c' = i*g, h' = o*tanh(c')
    let w = 0.1f64;
    let sig = 1.0 / (1.0 + (-w).exp()); // σ(0.1)
    let g = w.tanh(); // tanh(0.1)
    let c_prime = sig * g;
    let tanh_c = c_prime.tanh();
    //   Backward through output gate:
    //   do_raw = dy * tanh(c') * o * (1-o)
    let do_raw = 1.0 * tanh_c * sig * (1.0 - sig);
    //   dc' = dy * o * (1 - tanh²(c'))
    let dc_prime = 1.0 * sig * (1.0 - tanh_c * tanh_c);
    //   di_raw = dc' * g * i * (1-i)
    let di_raw = dc_prime * g * sig * (1.0 - sig);
    //   df_raw = dc' * cx * f * (1-f) = 0 (cx=0)
    let df_raw = 0.0;
    //   dg_raw = dc' * i * (1 - g²)
    let dg_raw = dc_prime * sig * (1.0 - g * g);
    //   dx = W_ii * di_raw + W_if * df_raw + W_ig * dg_raw + W_io * do_raw
    let expected_dx = w * di_raw + w * df_raw + w * dg_raw + w * do_raw;

    let tolerance = 1e-5;
    assert!(
        (dx_host[0] as f64 - expected_dx).abs() < tolerance,
        "dx mismatch: got {}, expected {expected_dx}",
        dx_host[0],
    );

    // Backward weights
    let mut dw_buf: CudaSlice<u8> = stream.alloc_zeros(ws_size).unwrap();
    runtime
        .launch_backward_weights(RNNBackwardWeightsParams {
            dev_seq_lengths: &dev_seq_lengths,
            x: &x_buf,
            hx: &hx_buf,
            y: &y_buf,
            dweight_space: &mut dw_buf,
            workspace: &mut ws_buf,
            reserve_space: &mut rs_buf,
        })
        .unwrap();

    // dW_ii = di_raw * x = di_raw (x=1.0)
    let offsets = rnn
        .weight_param_offset(
            &cudnn,
            WeightParamQuery {
                weight_space: &dw_buf,
                pseudo_layer: 0,
                lin_layer_id: 0,
            },
        )
        .unwrap();
    let dw_offset = offsets.matrix.expect("input gate weight exists");
    let dw_view = dw_buf.slice(dw_offset..dw_offset + 4);
    let dw_host = stream.clone_dtoh(&dw_view).unwrap();
    let dw_ii =
        f32::from_ne_bytes([dw_host[0], dw_host[1], dw_host[2], dw_host[3]]);
    assert!(
        (dw_ii as f64 - di_raw).abs() < tolerance,
        "dW_ii mismatch: got {dw_ii}, expected {di_raw}",
    );
}

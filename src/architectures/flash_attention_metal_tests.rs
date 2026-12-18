use candle_core::{DType, Device, Tensor};

use super::{FLASH_ATTENTION_MSL, try_flash_attention, try_flash_attention_token_major_f16};

fn metal() -> Option<Device> {
    let device = crate::test_metal_device()?;
    super::super::tensor_qmatmul_metal::supports_tensor_batch_attention(&device)
        .ok()?
        .then_some(device)
}

/// Exact attention in F32 on the host over the same F16 inputs.
fn reference(q: &Tensor, k: &Tensor, v: &Tensor, window: usize, scale: f32) -> Vec<f32> {
    let (batch, heads, q_seq, dim) = q.dims4().unwrap();
    let (_, kv_heads, kv_seq, _) = k.dims4().unwrap();
    let read = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let (q, k, v) = (read(q), read(k), read(v));
    let gqa = heads / kv_heads;
    let mut out = vec![0f32; batch * heads * q_seq * dim];
    for b in 0..batch {
        for h in 0..heads {
            let kvh = h / gqa;
            for i in 0..q_seq {
                let position = kv_seq - q_seq + i;
                let qrow = &q[((b * heads + h) * q_seq + i) * dim..][..dim];
                let keys: Vec<usize> = (0..=position)
                    .filter(|&j| window == 0 || j + window > position)
                    .collect();
                let scores: Vec<f32> = keys
                    .iter()
                    .map(|&j| {
                        let krow = &k[((b * kv_heads + kvh) * kv_seq + j) * dim..][..dim];
                        qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f32 = weights.iter().sum();
                let orow = &mut out[((b * heads + h) * q_seq + i) * dim..][..dim];
                for (&j, w) in keys.iter().zip(&weights) {
                    let vrow = &v[((b * kv_heads + kvh) * kv_seq + j) * dim..][..dim];
                    for (o, x) in orow.iter_mut().zip(vrow) {
                        *o += w / sum * x;
                    }
                }
            }
        }
    }
    out
}

fn inputs(
    device: &Device,
    (batch, heads, kv_heads, q_seq, kv_seq, dim): (usize, usize, usize, usize, usize, usize),
) -> candle_core::Result<(Tensor, Tensor, Tensor)> {
    let q = Tensor::randn(0f32, 1.0, (batch, heads, q_seq, dim), device)?.to_dtype(DType::F16)?;
    // Keys and values live in a larger cache, as the KV cache hands them out.
    let capacity = kv_seq + 37;
    let k = Tensor::randn(0f32, 1.0, (batch, kv_heads, capacity, dim), device)?
        .to_dtype(DType::F16)?
        .narrow(2, 0, kv_seq)?;
    let v = Tensor::randn(0f32, 1.0, (batch, kv_heads, capacity, dim), device)?
        .to_dtype(DType::F16)?
        .narrow(2, 0, kv_seq)?;
    Ok((q, k, v))
}

#[test]
fn flash_attention_matches_reference_for_verify_and_prompt_shapes() -> candle_core::Result<()> {
    let Some(device) = metal() else {
        return Ok(());
    };
    for &(shape, window) in &[
        // Verify-sized: a few queries over a long cache, grouped heads.
        ((1, 24, 4, 8, 3000, 256), 0),
        ((1, 24, 4, 8, 3000, 256), 700),
        ((1, 12, 2, 5, 1100, 256), 0),
        ((2, 8, 2, 3, 300, 256), 0),
        ((1, 4, 1, 16, 2100, 512), 0),
        ((1, 8, 8, 2, 4000, 256), 0),
        // Prompt chunks (including windows >= kv_seq and u32::MAX).
        ((1, 24, 4, 70, 1200, 256), 0),
        ((1, 8, 2, 64, 64, 256), 0),
        ((1, 8, 2, 64, 64, 256), 64),
        ((1, 8, 2, 64, 64, 256), u32::MAX as usize),
        ((1, 8, 2, 100, 900, 256), 333),
    ] {
        let (q, k, v) = inputs(&device, shape)?;
        let scale = 1.0 / (shape.5 as f32).sqrt();
        let actual = try_flash_attention(&q, &k, &v, window, scale)?
            .expect("flash attention applies")
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let expected = reference(&q, &k, &v, window, scale);
        let worst = actual
            .iter()
            .zip(&expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0f32, f32::max);
        assert!(worst < 4e-3, "{shape:?} window {window}: max error {worst}");
    }
    Ok(())
}

/// cargo test --release -p dinf-engine flash_attention_verify_timing -- --ignored --nocapture
#[test]
#[ignore = "timing"]
fn flash_attention_verify_timing() -> candle_core::Result<()> {
    let Some(device) = metal() else {
        return Ok(());
    };
    for q_seq in [8, 16, 512] {
        for kv_seq in [1024, 4096, 12288, 30720] {
            let (q, k, v) = inputs(&device, (1, 24, 4, q_seq, kv_seq, 256))?;
            for _ in 0..3 {
                try_flash_attention(&q, &k, &v, 0, 0.0625)?;
            }
            device.synchronize()?;
            let runs = 20;
            let started = std::time::Instant::now();
            for _ in 0..runs {
                try_flash_attention(&q, &k, &v, 0, 0.0625)?;
            }
            device.synchronize()?;
            let each = started.elapsed().as_secs_f64() * 1e3 / runs as f64;
            println!(
                "q_seq {q_seq:4} kv {kv_seq:6}: {each:7.3} ms/layer, {:7.1} ms per pass over 16 layers",
                each * 16.0
            );
        }
    }
    Ok(())
}

#[test]
fn flash_attention_msl_uses_unsigned_window_arithmetic_and_safe_collapse() {
    // Regression guard for C5: `int(p.window)` wraps to negative when window >= 2^31.
    assert!(
        !FLASH_ATTENTION_MSL.contains("int(p.window)"),
        "flash attention MSL must not cast u32 window to signed int"
    );
    assert!(FLASH_ATTENTION_MSL.contains("uint(position - key) < p.window"));
    assert!(FLASH_ATTENTION_MSL.contains("uint(first_position) >= p.window"));
}

#[test]
fn flash_attention_guards_zero_dims_and_noncontiguous_stride() -> candle_core::Result<()> {
    // M13: key_splits(0, ...) must never panic on div_ceil(0).
    assert_eq!(super::key_splits(0, 0), 1);
    assert_eq!(super::key_splits(0, 4_096), 1);

    let cpu = Device::Cpu;
    // Degenerate zero-batch / zero-head shapes return Ok(None) cleanly.
    let q_zero_batch = Tensor::zeros((0, 4, 2, 256), DType::F16, &cpu)?;
    let kv_zero_batch = Tensor::zeros((0, 4, 2, 256), DType::F16, &cpu)?;
    assert!(
        try_flash_attention(&q_zero_batch, &kv_zero_batch, &kv_zero_batch, 0, 0.0625)?.is_none()
    );

    let q_zero_heads = Tensor::zeros((1, 0, 2, 256), DType::F16, &cpu)?;
    let kv_zero_heads = Tensor::zeros((1, 0, 2, 256), DType::F16, &cpu)?;
    assert!(
        try_flash_attention(&q_zero_heads, &kv_zero_heads, &kv_zero_heads, 0, 0.0625)?.is_none()
    );

    // Non-contiguous head row stride (stride[3] != 1) falls back cleanly via Ok(None).
    let q = Tensor::zeros((1, 2, 2, 256), DType::F16, &cpu)?;
    let kv_transposed = Tensor::zeros((1, 2, 256, 2), DType::F16, &cpu)?.transpose(2, 3)?;
    assert_ne!(kv_transposed.stride()[3], 1);
    assert!(try_flash_attention(&q, &kv_transposed, &kv_transposed, 0, 0.0625)?.is_none());
    Ok(())
}

#[test]
fn flash_attention_token_major_f16_matches_head_major_reference() -> candle_core::Result<()> {
    let Some(device) = metal() else {
        return Ok(());
    };
    for &(shape, window) in &[
        ((1, 8, 2, 70, 200, 256), 0),
        ((1, 8, 2, 100, 300, 256), 64),
        ((1, 4, 1, 64, 128, 512), 0),
    ] {
        let (q, k, v) = inputs(&device, shape)?;
        let scale = 1.0 / (shape.5 as f32).sqrt();
        let expected = try_flash_attention(&q, &k, &v, window, scale)?
            .expect("head-major flash attention applies")
            .transpose(1, 2)?
            .contiguous()?
            .reshape((shape.0, shape.3, shape.1 * shape.5))?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let actual = try_flash_attention_token_major_f16(&q, &k, &v, window, scale)?
            .expect("token-major flash attention applies")
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(actual.len(), expected.len());
        let worst = actual
            .iter()
            .zip(&expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0f32, f32::max);
        assert!(
            worst < 1e-3,
            "token-major {shape:?} window {window}: max error {worst}"
        );
    }
    Ok(())
}

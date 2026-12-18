//! Bounded attention without the text engine's implicit f16 conversion.

use candle_core::{D, DType, Result, Tensor};

const QUERY_TILE: usize = 32;
const KEY_TILE: usize = 256;

fn metal_sdpa_dim_supported(dim: usize) -> bool {
    matches!(dim, 32 | 64 | 72 | 80 | 96 | 128 | 256)
}

fn metal_sdpa_vector_dim_supported(dim: usize) -> bool {
    // Metal's sdpa_vector / sdpa_vector_2pass kernels partition head dims by
    // 32 and reject 72 and 80 with SdpaHeadSizeMismatch.
    matches!(dim, 32 | 64 | 96 | 128 | 256)
}

fn ensure_metal_sdpa_inputs(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rows: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    if rows == 1 {
        let (batch, heads, keys, dim) = k.dims4()?;
        // sdpa_vector / sdpa_vector_2pass assume contiguous Q (`head_idx * D`),
        // unit inner stride, K/V row stride == D, and batch stride == heads * head_stride.
        let vector_kv_ok = |t: &Tensor| {
            let s = t.stride();
            s.len() == 4
                && s[3] == 1
                && (keys == 1 || s[2] == dim)
                && (batch == 1 || s[0] == heads * s[1])
        };
        let q = q.contiguous()?;
        let k = if vector_kv_ok(k) {
            k.clone()
        } else {
            k.contiguous()?
        };
        let v = if vector_kv_ok(v) {
            v.clone()
        } else {
            v.contiguous()?
        };
        Ok((q, k, v))
    } else {
        // steel_attention reads strides[0..3] but requires unit stride along head_dim.
        let ensure_unit_inner = |t: &Tensor| -> Result<Tensor> {
            if t.stride().get(3) == Some(&1) {
                Ok(t.clone())
            } else {
                t.contiguous()
            }
        };
        Ok((
            ensure_unit_inner(q)?,
            ensure_unit_inner(k)?,
            ensure_unit_inner(v)?,
        ))
    }
}

/// Scaled attention on [batch, heads, sequence, head_dim] tensors.
/// `query_start` locates the first query in the key sequence for causal masks.
pub(crate) fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    query_start: usize,
) -> Result<Tensor> {
    let (batch, heads, queries, dim) = q.dims4()?;
    let (kb, kh, keys, kd) = k.dims4()?;
    let (vb, vh, vk, vd) = v.dims4()?;
    if batch == 0
        || heads == 0
        || queries == 0
        || keys == 0
        || dim == 0
        || (kb, kh, kd) != (batch, heads, dim)
        || (vb, vh, vk, vd) != (batch, heads, keys, dim)
        || !matches!(q.dtype(), DType::F32 | DType::BF16)
        || k.dtype() != q.dtype()
        || v.dtype() != q.dtype()
        || !q.device().same_device(k.device())
        || !q.device().same_device(v.device())
        || (causal
            && query_start
                .checked_add(queries)
                .is_none_or(|end| end > keys))
    {
        candle_core::bail!("invalid diffusion attention shapes, precision or causal range");
    }
    let scale = 1.0 / (dim as f64).sqrt();
    // Candle's native Metal kernels support BF16 and F32. Do not use the
    // autoregressive engine's f16 helper: BF16 -> F16 would change the model.
    let direct_metal_sdpa = !causal || (query_start == 0 && queries == keys);
    let uses_vector_sdpa = if direct_metal_sdpa {
        queries == 1
    } else {
        queries % QUERY_TILE == 1
    };
    if q.device().is_metal()
        && metal_sdpa_dim_supported(dim)
        && (!uses_vector_sdpa || metal_sdpa_vector_dim_supported(dim))
    {
        if direct_metal_sdpa {
            let (q, k, v) = ensure_metal_sdpa_inputs(q, k, v, queries)?;
            return candle_nn::ops::sdpa(&q, &k, &v, None, causal, scale as f32, 1.0);
        }
        let mut outputs = Vec::new();
        for start in (0..queries).step_by(QUERY_TILE) {
            let rows = QUERY_TILE.min(queries - start);
            let allowed = query_start + start + rows;
            let qt = q.narrow(2, start, rows)?;
            let kt = k.narrow(2, 0, allowed)?;
            let vt = v.narrow(2, 0, allowed)?;
            let (qt, kt, vt) = ensure_metal_sdpa_inputs(&qt, &kt, &vt, rows)?;
            // The vector kernel ignores masks; bounding K/V makes its only
            // query exact. Multi-query kernels receive an explicit offset mask.
            let mask = if rows == 1 {
                None
            } else {
                let values = (0..rows)
                    .flat_map(|row| {
                        (0..allowed).map(move |column| {
                            if column <= query_start + start + row {
                                0_f32
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                Some(
                    Tensor::from_vec(values, (1, 1, rows, allowed), q.device())?
                        .to_dtype(q.dtype())?
                        .broadcast_as((batch, heads, rows, allowed))?,
                )
            };
            outputs.push(candle_nn::ops::sdpa(
                &qt,
                &kt,
                &vt,
                mask.as_ref(),
                false,
                scale as f32,
                1.0,
            )?);
        }
        return Tensor::cat(&outputs, 2);
    }
    tiled_attention(q, k, v, causal, query_start, scale)
}

fn tiled_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    causal: bool,
    query_start: usize,
    scale: f64,
) -> Result<Tensor> {
    let (batch, heads, queries, dim) = q.dims4()?;
    let keys = k.dim(2)?;
    let mut outputs = Vec::new();
    for start in (0..queries).step_by(QUERY_TILE) {
        let rows = QUERY_TILE.min(queries - start);
        let qt = q
            .narrow(2, start, rows)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let mut max = Tensor::full(f32::NEG_INFINITY, (batch, heads, rows, 1), q.device())?;
        let mut sum = Tensor::zeros((batch, heads, rows, 1), DType::F32, q.device())?;
        let mut out = Tensor::zeros((batch, heads, rows, dim), DType::F32, q.device())?;
        let end = if causal {
            (query_start + start + rows).min(keys)
        } else {
            keys
        };
        for key_start in (0..end).step_by(KEY_TILE) {
            let cols = KEY_TILE.min(end - key_start);
            let kt = k
                .narrow(2, key_start, cols)?
                .to_dtype(DType::F32)?
                .contiguous()?;
            let vt = v
                .narrow(2, key_start, cols)?
                .to_dtype(DType::F32)?
                .contiguous()?;
            let mut scores = (qt.matmul(&kt.transpose(2, 3)?)? * scale)?;
            if causal {
                let values = (0..rows)
                    .flat_map(|row| {
                        (0..cols).map(move |col| {
                            if key_start + col <= query_start + start + row {
                                0_f32
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                scores = scores.broadcast_add(&Tensor::from_vec(
                    values,
                    (1, 1, rows, cols),
                    q.device(),
                )?)?;
            }
            let next_max = max.maximum(&scores.max_keepdim(D::Minus1)?)?;
            let rescale = (&max - &next_max)?.exp()?;
            let probability = scores.broadcast_sub(&next_max)?.exp()?;
            sum = (sum * &rescale)?.add(&probability.sum_keepdim(D::Minus1)?)?;
            out = out
                .broadcast_mul(&rescale)?
                .add(&probability.matmul(&vt)?)?;
            max = next_max;
        }
        outputs.push(out.broadcast_div(&sum)?.to_dtype(q.dtype())?);
        // Bound live Metal command buffers as well as Tensor shapes. The
        // 1152-wide VAE fallback otherwise queues all query/key tiles before
        // releasing their temporary K/V and softmax buffers at native 2K.
        if q.device().is_metal() {
            q.device().synchronize()?;
        }
    }
    Tensor::cat(&outputs, 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn check(device: &Device, dtype: DType, dim: usize) -> Result<()> {
        let q = Tensor::from_vec(
            (0..3 * dim)
                .map(|x| (x as f32 * 0.031).sin())
                .collect::<Vec<_>>(),
            (1, 1, 3, dim),
            device,
        )?
        .to_dtype(dtype)?;
        let k = Tensor::from_vec(
            (0..7 * dim)
                .map(|x| (x as f32 * 0.043).cos())
                .collect::<Vec<_>>(),
            (1, 1, 7, dim),
            device,
        )?
        .to_dtype(dtype)?;
        let v = (&k * 0.3)?;
        for (causal, offset) in [(false, 0), (true, 4)] {
            let got = attention(&q, &k, &v, causal, offset)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let expected = tiled_attention(
                &q.to_device(&Device::Cpu)?,
                &k.to_device(&Device::Cpu)?,
                &v.to_device(&Device::Cpu)?,
                causal,
                offset,
                1.0 / (dim as f64).sqrt(),
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
            for (a, b) in got.iter().zip(expected) {
                assert!(
                    (a - b).abs() < if dtype == DType::BF16 { 0.004 } else { 1e-5 },
                    "{a} != {b}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn diffusion_attention_cpu() -> Result<()> {
        check(&Device::Cpu, DType::F32, 32)
    }

    #[test]
    fn tiled_softmax_matches_dense_across_tile_boundaries() -> Result<()> {
        let device = &Device::Cpu;
        let q = Tensor::from_vec(
            (0..35 * 8)
                .map(|i| (i as f32 * 0.11).sin())
                .collect::<Vec<_>>(),
            (1, 1, 35, 8),
            device,
        )?;
        let k = Tensor::from_vec(
            (0..513 * 8)
                .map(|i| (i as f32 * 0.013).cos())
                .collect::<Vec<_>>(),
            (1, 1, 513, 8),
            device,
        )?;
        let v = (&k * 0.7)?;
        for (causal, offset) in [(false, 0), (true, 250)] {
            let mut scores = (q.matmul(&k.transpose(2, 3)?)? / 8_f64.sqrt())?;
            if causal {
                let mask = (0..35)
                    .flat_map(|r| {
                        (0..513).map(move |c| {
                            if c <= offset + r {
                                0_f32
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                scores = scores.add(&Tensor::from_vec(mask, (1, 1, 35, 513), device)?)?;
            }
            let dense = candle_nn::ops::softmax_last_dim(&scores)?
                .matmul(&v)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let tiled = attention(&q, &k, &v, causal, offset)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(dense.iter().zip(tiled).all(|(a, b)| (a - b).abs() < 1e-6));
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn diffusion_attention_metal_preserves_precision() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        // Exercise both native SDPA and the tiled fallback used by the VAE.
        for dim in [8, 32, 1152] {
            check(&device, DType::F32, dim)?;
            check(&device, DType::BF16, dim)?;
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn diffusion_attention_metal_handles_dims_72_80_and_strided_views() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let assert_close = |got: &Tensor, expected: &Tensor, tol: f32, label: &str| -> Result<()> {
            let a = got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let b = expected
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(a.len(), b.len(), "{label}: length mismatch");
            for (x, y) in a.iter().zip(b.iter()) {
                assert!(
                    x.is_finite() && (x - y).abs() <= tol,
                    "{label}: {x} != {y} (tol {tol})"
                );
            }
            Ok(())
        };

        // 1. Head dims 72 and 80 must not crash on single-query or causal
        //    32-row-tiled (33 queries -> final 1-row tile) dispatches.
        for dim in [72, 80] {
            for dtype in [DType::F32, DType::BF16] {
                let tol = if dtype == DType::BF16 { 0.006 } else { 1e-4 };
                for (queries, keys, causal, offset) in
                    [(1, 5, false, 0), (1, 1, true, 0), (33, 37, true, 4)]
                {
                    let q = Tensor::from_vec(
                        (0..2 * queries * dim)
                            .map(|i| (i as f32 * 0.023).sin())
                            .collect::<Vec<_>>(),
                        (1, 2, queries, dim),
                        &device,
                    )?
                    .to_dtype(dtype)?;
                    let k = Tensor::from_vec(
                        (0..2 * keys * dim)
                            .map(|i| (i as f32 * 0.017).cos())
                            .collect::<Vec<_>>(),
                        (1, 2, keys, dim),
                        &device,
                    )?
                    .to_dtype(dtype)?;
                    let v = (&k * 0.4)?;
                    let got = attention(&q, &k, &v, causal, offset)?;
                    let expected = tiled_attention(
                        &q.to_device(&Device::Cpu)?,
                        &k.to_device(&Device::Cpu)?,
                        &v.to_device(&Device::Cpu)?,
                        causal,
                        offset,
                        1.0 / (dim as f64).sqrt(),
                    )?;
                    assert_close(
                        &got,
                        &expected,
                        tol,
                        &format!("dim={dim} dtype={dtype:?} q={queries} k={keys}"),
                    )?;
                }
            }
        }

        // 2. Non-contiguous narrowed 1-token query across multiple heads (transformer prefix)
        //    and chunked QKV (VAE) must match contiguous reference on sdpa_vector & full SDPA.
        let dim = 64;
        let full_q = Tensor::from_vec(
            (0..4 * 5 * dim)
                .map(|i| (i as f32 * 0.037).sin())
                .collect::<Vec<_>>(),
            (1, 4, 5, dim),
            &device,
        )?;
        let q_narrow = full_q.narrow(2, 0, 1)?;
        let k_narrow = full_q.narrow(2, 0, 1)?;
        let v_narrow = (&full_q.narrow(2, 0, 1)? * 0.5)?;
        let got_narrow = attention(&q_narrow, &k_narrow, &v_narrow, true, 0)?;
        let expected_narrow = tiled_attention(
            &q_narrow.to_device(&Device::Cpu)?,
            &k_narrow.to_device(&Device::Cpu)?,
            &v_narrow.to_device(&Device::Cpu)?,
            true,
            0,
            1.0 / (dim as f64).sqrt(),
        )?;
        assert_close(&got_narrow, &expected_narrow, 1e-5, "narrowed-1q-multihead")?;

        for seq in [1, 4] {
            let qkv = Tensor::from_vec(
                (0..2 * seq * 3 * dim)
                    .map(|i| (i as f32 * 0.019).sin())
                    .collect::<Vec<_>>(),
                (2, 1, seq, 3 * dim),
                &device,
            )?;
            let pieces = qkv.chunk(3, 3)?;
            let got_chunked = attention(&pieces[0], &pieces[1], &pieces[2], false, 0)?;
            let expected_chunked = tiled_attention(
                &pieces[0].to_device(&Device::Cpu)?,
                &pieces[1].to_device(&Device::Cpu)?,
                &pieces[2].to_device(&Device::Cpu)?,
                false,
                0,
                1.0 / (dim as f64).sqrt(),
            )?;
            assert_close(
                &got_chunked,
                &expected_chunked,
                1e-5,
                &format!("vae-chunked-seq={seq}"),
            )?;
        }

        // 3. Transposed inner dimension (stride[3] != 1) on multi-query full SDPA.
        let q_tr = Tensor::from_vec(
            (0..2 * dim * 4)
                .map(|i| (i as f32 * 0.029).cos())
                .collect::<Vec<_>>(),
            (1, 2, dim, 4),
            &device,
        )?
        .transpose(2, 3)?;
        let k_tr = (&q_tr * 0.8)?;
        let v_tr = (&q_tr * 0.3)?;
        let got_tr = attention(&q_tr, &k_tr, &v_tr, false, 0)?;
        let expected_tr = tiled_attention(
            &q_tr.to_device(&Device::Cpu)?,
            &k_tr.to_device(&Device::Cpu)?,
            &v_tr.to_device(&Device::Cpu)?,
            false,
            0,
            1.0 / (dim as f64).sqrt(),
        )?;
        assert_close(&got_tr, &expected_tr, 1e-5, "transposed-inner-stride")?;
        Ok(())
    }

    #[test]
    fn diffusion_attention_causal_does_not_see_future() -> Result<()> {
        let q = Tensor::zeros((1, 1, 2, 4), DType::F32, &Device::Cpu)?;
        let k = Tensor::zeros((1, 1, 4, 4), DType::F32, &Device::Cpu)?;
        let v = Tensor::from_vec(
            vec![
                1_f32, 1., 1., 1., 3., 3., 3., 3., 9., 9., 9., 9., 99., 99., 99., 99.,
            ],
            (1, 1, 4, 4),
            &Device::Cpu,
        )?;
        let got = attention(&q, &k, &v, true, 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(
            got.iter()
                .zip([2., 2., 2., 2., 13. / 3., 13. / 3., 13. / 3., 13. / 3.])
                .all(|(a, b)| (a - b).abs() < 1e-6)
        );
        assert!(attention(&q, &k, &v, true, 3).is_err());
        Ok(())
    }
}

//! Component tests for the native prefill matmul kernels. They run real Metal
//! kernels against synthetic fixtures and FP64 oracles; no model is loaded.
use super::*;
use serde_json::json;
#[path = "deepseek4_prefill_mm_calibration.rs"]
mod calibration;
fn errors(actual: &[f32], oracle: &[f64]) -> Result<serde_json::Value> {
    let mut se = 0f64;
    let mut energy = 0f64;
    let mut maximum = 0f64;
    for (&a, &b) in actual.iter().zip(oracle) {
        anyhow::ensure!(
            a.is_finite() && b.is_finite(),
            "nonfinite finite-domain result"
        );
        let e = a as f64 - b;
        se += e * e;
        energy += b * b;
        maximum = maximum.max(e.abs());
    }
    let nmse = se / energy;
    let relative_l2 = nmse.sqrt();
    let normalized_max = maximum / (energy / oracle.len() as f64).sqrt();
    eprintln!(
        "half MM NMSE={nmse:e} relative_L2={relative_l2:e} max_abs={maximum:e} normalized_max={normalized_max:e}"
    );
    // Fixed before execution: half operand rounding, F32 accumulation. No
    // per-element relative denominator at cancellation zeros or output clamps.
    anyhow::ensure!(
        nmse <= 2e-6 && normalized_max <= 0.015,
        "half MM precision gate"
    );
    Ok(
        json!({"nmse":nmse,"relative_l2":relative_l2,"max_abs":maximum,"normalized_max":normalized_max,"nmse_limit":2e-6,"normalized_max_limit":0.015}),
    )
}
fn fixture(device: &Device, out: usize, k: usize, slot: usize) -> Result<DeepSeek4QMatMul> {
    let prefix = 50 * (slot + 1);
    let mut bytes = vec![0xff; prefix];
    for r in 0..out {
        for b in 0..k / 256 {
            bytes.extend_from_slice(
                &half::f16::from_f32(0.00390625 * (1 + (r + b + slot) % 7) as f32).to_le_bytes(),
            );
            for j in 0..48 {
                bytes.push(((r * 17 + b * 31 + j * 7 + slot * 53) % 256) as u8);
            }
        }
    }
    let len = bytes.len();
    let view = Tensor::from_vec(bytes, len, device)?.narrow(0, prefix, out * (k / 256 * 50))?;
    DeepSeek4QMatMul::new(Arc::new(RawTensor::new(
        vec![out, k],
        DeepSeek4DType::IQ1S,
        view,
    )?))
}
#[test]
#[ignore = "requires a Metal device; synthetic fixtures, no model"]
fn native_llama_prefill_components() -> Result<()> {
    let d = Device::new_metal(0)?;
    let selected = pipelines(d.as_metal_device()?)?;
    let tensor_supported = d
        .as_metal_device()?
        .metal_device()
        .as_ref()
        .supportsFamily(MTLGPUFamily::Apple10);
    if tensor_supported && !PORTABLE_TEST.with(|v| v.get()) {
        // A tensor compiler failure must be visible to this gate, not masked by
        // the production-safe portable fallback.
        pipeline_variant(d.as_metal_device()?, true)?;
        assert!(selected.tensor);
    }
    let mut dense_results = Vec::new();
    let mut upstream_calibration = Vec::new();
    for (n, m, k) in [(32, 64, 256), (33, 65, 288), (2, 7, 32)] {
        let mut packed = vec![0u8; 2];
        let mut decoded = Vec::new();
        for r in 0..m {
            for b in 0..k / 32 {
                let scale = half::f16::from_f32((1 + (r + b) % 7) as f32 / 128.);
                packed.extend_from_slice(&scale.to_le_bytes());
                for j in 0..32 {
                    let q = ((r * 17 + b * 31 + j * 7) % 255) as i32 - 127;
                    packed.push(q as i8 as u8);
                    decoded.push(q as f64 * scale.to_f32() as f64);
                }
            }
        }
        let len = packed.len();
        let w = Tensor::from_vec(packed, len, &d)?.narrow(0, 2, m * k / 32 * 34)?;
        let input: Vec<f32> = (0..n * k)
            .map(|i| ((i * 37 % 257) as f32 - 128.) / 137.)
            .collect();
        let mut offset = vec![99f32; 3];
        offset.extend_from_slice(&input);
        let len = offset.len();
        let x = Tensor::from_vec(offset, len, &d)?
            .narrow(0, 3, n * k)?
            .reshape((n, k))?;
        let actual = dense(&w, &x, k, m)?.flatten_all()?.to_vec1::<f32>()?;
        let oracle = (0..n * m)
            .map(|i| {
                (0..k)
                    .map(|j| input[i / m * k + j] as f64 * decoded[i % m * k + j])
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        dense_results.push(json!({"shape":[n,m,k],"errors":errors(&actual,&oracle)?}));
        let pinned = calibration::upstream_mm(&w, &x, k, m, false)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        upstream_calibration
            .push(json!({"type":"Q8","shape":[n,m,k],"errors":errors(&pinned,&oracle)?}));
        assert!(dense(&w, &x.t()?, k, m).is_err());
    }
    let md = d.as_metal_device()?;
    let tail_weight = fixture(&d, 65, 256, 0)?;
    let mut tail_input = vec![99f32; 3];
    tail_input.extend((0..33 * 256).map(|i| ((i * 37 % 257) as f32 - 128.) / 137.));
    let len = tail_input.len();
    let tail_input = Tensor::from_vec(tail_input, len, &d)?
        .narrow(0, 3, 33 * 256)?
        .reshape((33, 256))?;
    let tx = operand(&tail_input, md, DType::F32, 33 * 256)?;
    let tw = operand(tail_weight.weights.bytes(), md, DType::U8, 65 * 50)?;
    let tail_output = private(md, (33, 65), DType::F32)?;
    let ty = operand(&tail_output, md, DType::F32, 33 * 65)?;
    {
        let e = md.command_encoder()?;
        e.as_ref().set_output_buffer(2, Some(&ty.0), ty.1);
        for slot in 6..17 {
            e.as_ref().set_input_buffer(slot, Some(&tw.0), tw.1);
        }
        encode(
            e.as_ref(),
            &selected.iq1,
            &tw,
            &tx,
            &tw,
            Args {
                k: 256,
                m: 65,
                n: 33,
                row_bytes: 50,
                mode: 0,
                expert: 0,
                kind: 0,
                stride: 0,
            },
            33,
        );
    }
    let tail_actual = tail_output.flatten_all()?.to_vec1::<f32>()?;
    let tail_old = tail_weight
        .forward(&tail_input)?
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(f64::from)
        .collect::<Vec<_>>();
    let iq1_channel_tail = errors(&tail_actual, &tail_old)?;
    let pinned = calibration::upstream_mm(tail_weight.weights.bytes(), &tail_input, 256, 65, true)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    upstream_calibration
        .push(json!({"type":"IQ1","shape":[33,65,256],"errors":errors(&pinned,&tail_old)?}));
    let prior_counts = counts();
    assert!(operand(&tail_input, md, DType::F32, 33 * 256 + 1).is_err());
    assert!(
        operand(
            &Tensor::zeros((33, 256), DType::F32, &Device::Cpu)?,
            md,
            DType::F32,
            33 * 256
        )
        .is_err()
    );
    let other = Device::new_metal(0)?;
    assert!(operand(&tail_input, other.as_metal_device()?, DType::F32, 33 * 256).is_err());
    let bad = Tensor::zeros(51, DType::U8, &d)?.narrow(0, 1, 50)?;
    assert!(operand(&bad, md, DType::U8, 50).is_err());
    assert_eq!(counts(), prior_counts);
    // Same input/bias for CPU oracle and GPU sorting, including exact ties,
    // underflow, extreme finite logits and negative biased scores.
    let t = 33;
    let bias: Vec<f32> = (0..384).map(|i| if i < 6 { 10. } else { -10. }).collect();
    let values: Vec<f32> = (0..t * 384)
        .map(|i| match i / 384 {
            0 => 0.,
            1 => -100.,
            2 => 1e30,
            _ => ((i * 17 % 101) as f32 - 50.) / 13.,
        })
        .collect();
    let logits = Tensor::from_vec(values.clone(), (t, 384), &d)?;
    let gpu = route(&logits, &bias)?;
    let records = gpu.compact.flatten_all()?.to_vec1::<u32>()?;
    let mut route_weight_max = 0f32;
    let mut routes = Vec::new();
    for r in 0..t {
        let old = crate::architectures::deepseek41::math::router_top6(
            &values[r * 384..(r + 1) * 384],
            Some(&bias),
        )?;
        let row = &records[r * 13..(r + 1) * 13];
        assert_eq!(row[12], 0);
        for s in 0..6 {
            assert_eq!(row[s] as usize, old.indices[s]);
            route_weight_max =
                route_weight_max.max((f32::from_bits(row[6 + s]) - old.weights[s]).abs());
        }
        routes.push(old.indices);
    }
    assert!(route_weight_max <= 2e-6);
    let map = gpu.map.flatten_all()?.to_vec1::<u32>()?;
    for expert in 0..384 {
        let expected: Vec<u32> = routes
            .iter()
            .enumerate()
            .flat_map(|(r, ids)| {
                ids.iter()
                    .enumerate()
                    .filter_map(move |(s, &id)| (id == expert).then_some((6 * r + s) as u32))
            })
            .collect();
        let base = expert * (1 + 6 * t);
        assert_eq!(map[base] as usize, expected.len());
        assert_eq!(
            &map[base + 1..base + 1 + expected.len()],
            expected.as_slice()
        );
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut v = vec![0f32; 2 * 384];
        v[17] = bad;
        let r = route(&Tensor::from_vec(v, (2, 384), &d)?, &bias)?;
        assert_eq!(r.compact.to_vec2::<u32>()?[0][12], 1);
        assert!(r.validate().is_err());
    }
    let mut bad_bias = bias.clone();
    bad_bias[83] = f32::INFINITY;
    let invalid = route(&logits, &bad_bias)?;
    assert_eq!(invalid.compact.to_vec2::<u32>()?[0][12], 1);
    assert!(invalid.validate().is_err());
    // 18 distinct experts, three distinct banks each: counts33 (full32+tail1),
    // 31 and1. Both gate/up36 and down18 bindings cross the12-buffer boundary.
    let t = 65;
    let values = (0..t * 384)
        .map(|i| {
            let row = i / 384;
            let base = if row < 33 {
                0
            } else if row < 64 {
                6
            } else {
                12
            };
            if (base..base + 6).contains(&(i % 384)) {
                10.
            } else {
                -10.
            }
        })
        .collect::<Vec<f32>>();
    let gpu = route(&Tensor::from_vec(values, (t, 384), &d)?, &vec![0.; 384])?;
    let records = gpu.compact.flatten_all()?.to_vec1::<u32>()?;
    for (column, value) in [
        (0, 384),
        (1, records[0]),
        (6, f32::NAN.to_bits()),
        (12, u32::MAX),
    ] {
        let mut invalid = records.clone();
        invalid[column] = value;
        let invalid = Routes {
            compact: Tensor::from_vec(invalid, (t, 13), &d)?,
            map: gpu.map.clone(),
        };
        assert!(invalid.validate().is_err());
    }
    let validated = gpu.validate()?;
    assert_eq!(
        &validated.counts[..18],
        &[
            33, 33, 33, 33, 33, 33, 31, 31, 31, 31, 31, 31, 1, 1, 1, 1, 1, 1
        ]
    );
    let routes = validated
        .selections()
        .iter()
        .map(|r| r.indices)
        .collect::<Vec<_>>();
    let weights = (0..18 * 3)
        .map(|slot| {
            fixture(
                &d,
                if slot % 3 == 2 { 5120 } else { 2304 },
                if slot % 3 == 2 { 2304 } else { 5120 },
                slot,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let select = |expert: usize, kind: usize| -> Result<&DeepSeek4QMatMul> {
        Ok(&weights[3 * expert + kind])
    };
    let mut indexed_results = Vec::new();
    for down in [false, true] {
        let (rows, k) = if down { (6 * t, 2304) } else { (t, 5120) };
        let input: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 37 % 257) as f32 - 128.) / 137.)
            .collect();
        let mut offset = vec![999f32; 3];
        offset.extend_from_slice(&input);
        let len = offset.len();
        let x = Tensor::from_vec(offset, len, &d)?
            .narrow(0, 3, rows * k)?
            .reshape((rows, k))?;
        let before = counts()[0];
        assert!(
            indexed(&x, &validated, down, |expert, kind| {
                if expert == 17 {
                    Ok(&tail_weight)
                } else {
                    select(expert, kind)
                }
            })
            .is_err()
        );
        assert_eq!(
            counts()[0],
            before,
            "late bank rejection must precede all enqueue"
        );
        let actual = indexed(&x, &validated, down, select)?;
        assert_eq!(counts()[0] - before, if down { 2 } else { 3 });
        let plan = super::super::iq1_packets::Plan::new(&routes)?;
        let old = super::super::iq1_packets::forward(
            &x,
            &plan,
            if down {
                super::super::iq1_packets::Phase::Down
            } else {
                super::super::iq1_packets::Phase::GateUp
            },
            select,
        )?;
        let a = actual.flatten_all()?.to_vec1::<f32>()?;
        let o = old
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
        indexed_results.push(json!({"down":down,"errors":errors(&a,&o)?,"distinct_experts":18,"distinct_banks":54,"counts":[33,31,1],"dispatches":counts()[0]-before}));
        if down {
            let c = combine(&actual, &gpu.compact)?.to_vec2::<f32>()?;
            for row in [0, 32, 33, 63, 64] {
                for col in [0, 17, 5119] {
                    let mut expected = 0f32;
                    for s in 0..6 {
                        let weighted = a[(6 * row + s) * 5120 + col]
                            .mul_add(f32::from_bits(records[13 * row + 6 + s]), 0.);
                        expected += weighted;
                    }
                    assert_eq!(c[row][col].to_bits(), expected.to_bits());
                }
            }
        }
    }
    // Conversion policy is explicit: finite F32 beyond F16 range produces a
    // nonfinite result, never saturation/recompute; NaN/Inf are not hidden.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&half::f16::ONE.to_le_bytes());
    bytes.extend_from_slice(&[1u8; 32]);
    let w = Tensor::from_vec(bytes, 34, &d)?;
    for value in [70000f32, f32::INFINITY, f32::NAN] {
        let x = Tensor::full(value, (2, 32), &d)?;
        assert!(
            dense(&w, &x, 32, 1)?
                .to_vec2::<f32>()?
                .iter()
                .flatten()
                .all(|v| !v.is_finite())
        );
    }
    let mut overflow = half::f16::MAX.to_le_bytes().to_vec();
    overflow.extend_from_slice(&[127u8; 32]);
    let overflow = Tensor::from_vec(overflow, 34, &d)?;
    assert!(
        dense(&overflow, &Tensor::ones((2, 32), DType::F32, &d)?, 32, 1)?
            .to_vec2::<f32>()?
            .iter()
            .flatten()
            .all(|v| !v.is_finite())
    );
    let before = counts();
    {
        let _request = TestScope::new(Some(true));
        let _scope = Scope::enter(&d, true);
        assert!(active());
    }
    assert!(!active());
    {
        let _old = TestScope::new(Some(false));
        let _scope = Scope::enter(&d, true);
        assert!(!active());
    }
    {
        let _request = TestScope::new(Some(true));
        let _scope = Scope::enter(&Device::Cpu, true);
        assert!(!active());
    }
    assert_eq!(requested(), QUALIFIED_M5_PREFILL_DEFAULT);
    {
        let _default = TestScope::new(None);
        let _scope = Scope::enter(&d, true);
        assert!(active());
    }
    {
        let _request = TestScope::new(Some(true));
        let _scope = Scope::enter(&d, false);
        assert!(!active());
    }
    let policy = crate::architectures::deepseek41::native_prefill_policy_checks(&d)?;
    let admission = {
        let _request = TestScope::new(Some(true));
        let _scope = Scope::enter(&d, true);
        let plans=[0,64852,1_048_448].into_iter().map(|start| {
            let p=crate::architectures::deepseek41::profile::prefill_tile_plan(128,start,128)?;
            assert_eq!(p.requested,128);assert_eq!(p.end,start+128);
            assert!(p.scratch_bound_bytes<=crate::architectures::deepseek41::FIXED_CACHE_BYTES);
            Ok(json!({"start":start,"requested":p.requested,"effective":p.effective,"fixed_bound":p.scratch_bound_bytes}))
        }).collect::<Result<Vec<_>>>()?;
        json!({"plans":plans,"additional_candidate_carrier_bytes_at128":carrier_bytes(128),
            "production_default_requested":crate::architectures::deepseek41::profile::DEFAULT_PREFILL_TILE})
    };
    d.synchronize()?;
    let report = json!({"passed":true,"geometry":"64x32 K32 half/F32","tensor_selected":selected.tensor,"tensor_device_supported":tensor_supported,"dense":dense_results,"indexed":indexed_results,"iq1_33x65_channel_tail":iq1_channel_tail,"admission":admission,"negative_guards":["shape","span","noncontiguous","unaligned","CPU storage","different device ID","unsupported whole-policy fallback"],"same_input_router_max_weight_error":route_weight_max,"dispatch_counts_iq1_dense_route":before,"nonfinite_policy":"GPU error flag for router; IEEE overflow/NaN propagation for half operands; no clamp","precision_bounds":"fixed before execution NMSE2e-6/normalized_max0.015; calibrated against actual pinned portable mul_mm body and dequantizers on same fixtures, Q8 FP64 and IQ1 old F32 oracles","upstream_calibration":upstream_calibration,"model_loaded":false});
    let mut report = report;
    report["whole_candidate_policy"] = policy;
    report["provenance_negative_guards"] = json!([
        "ID384",
        "duplicateID",
        "nonfiniteweight",
        "signedstatus-1",
        "latebankshape-before-any-enqueue"
    ]);
    eprintln!("{report}");
    Ok(())
}

#[test]
#[ignore = "requires a Metal device; forces the portable SIMD-group pipeline"]
fn native_llama_prefill_components_portable() -> Result<()> {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PORTABLE_TEST.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(PORTABLE_TEST.with(|v| v.replace(true)));
    native_llama_prefill_components()
}

/// Synthetic packed matrix whose half scales are finite: each format's scale
/// field is overwritten with a small constant after random filling.
fn packed_fixture(
    device: &Device,
    dtype: DeepSeek4DType,
    out: usize,
    k: usize,
    seed: u64,
) -> Result<DeepSeek4QMatMul> {
    let (block, block_elems, scale_fixup): (usize, usize, fn(&mut [u8])) = match dtype {
        DeepSeek4DType::Q5K => (176, 256, |b| {
            b[0..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            b[2..4].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
        }),
        DeepSeek4DType::IQ1M => (56, 256, |b| {
            // The f16 scale is the top nibble of each of four u16 scales.
            b[49] &= 0x0f;
            b[51] &= 0x0f;
            b[53] = (b[53] & 0x0f) | 0xc0;
            b[55] = (b[55] & 0x0f) | 0x20;
        }),
        DeepSeek4DType::IQ1S => (50, 256, |b| {
            b[0..2].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
        }),
        DeepSeek4DType::IQ2XXS => (66, 256, |b| {
            b[0..2].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
        }),
        DeepSeek4DType::IQ2XS => (74, 256, |b| {
            b[0..2].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
        }),
        DeepSeek4DType::Q8_0 => (34, 32, |b| {
            b[0..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        }),
        DeepSeek4DType::Q2K => (84, 256, |b| {
            // Q2_K layout: scales[16], qs[64], d (f16 at 80..82), dmin (f16 at 82..84)
            b[80..82].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            b[82..84].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
        }),
        _ => anyhow::bail!("not a packed prefill format"),
    };
    let byte_len = out * k / block_elems * block;
    anyhow::ensure!(weight_byte_len(dtype, out, k)? == byte_len);
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut bytes = (0..byte_len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        })
        .collect::<Vec<_>>();
    for b in bytes.chunks_exact_mut(block) {
        scale_fixup(b);
    }
    let len = bytes.len();
    DeepSeek4QMatMul::new(Arc::new(RawTensor::new(
        vec![out, k],
        dtype,
        Tensor::from_vec(bytes, len, device)?,
    )?))
}

fn rows(device: &Device, count: usize, k: usize, seed: usize) -> Result<Tensor> {
    let values = (0..count * k)
        .map(|i| (((i * 7919 + seed * 104729) % 2003) as f32 / 1001.0 - 1.0) * 0.75)
        .collect::<Vec<_>>();
    Ok(Tensor::from_vec(values, (count, k), device)?)
}

#[test]
fn packed_coder_prefill_matches_row_kernels_and_ignores_chunking() -> Result<()> {
    let Some(device) = crate::test_metal_device() else {
        return Ok(());
    };
    if !qualified_device(device.as_metal_device()?) {
        return Ok(());
    }
    pipelines(device.as_metal_device()?)?;
    let (out, k, count) = (200usize, 1024usize, 37usize);
    for (index, dtype) in [
        DeepSeek4DType::Q5K,
        DeepSeek4DType::IQ1M,
        DeepSeek4DType::IQ1S,
        DeepSeek4DType::IQ2XXS,
        DeepSeek4DType::IQ2XS,
        DeepSeek4DType::Q8_0,
    ]
    .into_iter()
    .enumerate()
    {
        let matrix = packed_fixture(&device, dtype, out, k, index as u64)?;
        let input = rows(&device, count, k, index)?;
        let reference = matrix.forward_decode_rows(&input)?;
        let tiled = matrix.forward_prefill_rows(&input)?;
        let diff = (&tiled - &reference)?
            .sqr()?
            .sum_all()?
            .to_scalar::<f32>()?;
        let energy = reference.sqr()?.sum_all()?.to_scalar::<f32>()?;
        anyhow::ensure!(energy > 0.0, "{dtype:?} reference is all zeros");
        anyhow::ensure!(
            diff / energy <= 1e-5,
            "{dtype:?} tiled NMSE {} exceeds half-operand bound",
            diff / energy
        );
        // Rows do not depend on how many share a dispatch.
        let whole = tiled.flatten_all()?.to_vec1::<f32>()?;
        for chunk in [1usize, 5, 16, 33] {
            let mut start = 0;
            while start < count {
                let len = chunk.min(count - start);
                let part = matrix
                    .forward_prefill_rows(&input.narrow(0, start, len)?.contiguous()?)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                anyhow::ensure!(
                    part == whole[start * out..(start + len) * out],
                    "{dtype:?} rows changed with chunk {chunk}"
                );
                start += len;
            }
        }
        // Several experts in one dispatch match their separate projections.
        let other = packed_fixture(&device, dtype, out, k, 100 + index as u64)?;
        let lists = vec![vec![3u32, 0, 36, 7], vec![1u32], vec![5u32, 6]];
        let matrices = [&matrix, &other, &matrix];
        let grouped = DeepSeek4QMatMul::forward_experts_prefill(&matrices, &lists, &input)?
            .context("expert dispatch unavailable")?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut offset = 0;
        for (m, list) in matrices.iter().zip(&lists) {
            let ids = Tensor::new(list.as_slice(), &device)?;
            let separate = m
                .forward_prefill_rows(&input.index_select(&ids, 0)?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            anyhow::ensure!(
                separate == grouped[offset..offset + separate.len()],
                "{dtype:?} grouped experts differ from separate projections"
            );
            offset += separate.len();
        }
    }
    Ok(())
}

#[test]
#[ignore = "synthetic Metal roofline microbenchmark for DeepSeek V4.1 Q8_0 and Q2_K"]
fn bench_v41_kernel_roofline() -> Result<()> {
    let d = Device::new_metal(0)?;
    let md = d.as_metal_device()?;
    pipelines(md)?;

    fn bench(
        d: &Device,
        name: &str,
        bytes: f64,
        flops: f64,
        warmup: usize,
        iters: usize,
        mut f: impl FnMut() -> Result<()>,
    ) -> Result<f64> {
        for _ in 0..warmup {
            f()?;
        }
        d.synchronize()?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f()?;
        }
        d.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let gbps = (bytes / 1e9) / (ms / 1e3);
        let tflops = (flops / 1e12) / (ms / 1e3);
        eprintln!("{name:<46} {ms:7.3} ms | {gbps:6.1} GB/s | {tflops:6.2} TFLOPS");
        Ok(ms)
    }

    eprintln!("=== DECODE B=1 ROOFLINE (exact V4.1 Q2_K_S shapes) ===");
    let x5120 = rows(&d, 1, 5120, 1)?;
    let x1280 = rows(&d, 1, 1280, 2)?;
    let x8192 = rows(&d, 1, 8192, 3)?;
    let x2304 = rows(&d, 1, 2304, 4)?;
    let x_grp = rows(&d, 8, 4096, 5)?;
    let x_e6_2304 = rows(&d, 6, 2304, 6)?;

    let v41_fix =
        |dtype: DeepSeek4DType, out: usize, k: usize, seed: u64| -> Result<DeepSeek4QMatMul> {
            let m = packed_fixture(&d, dtype, out, k, seed)?;
            DeepSeek4QMatMul::new_v41_on_device(Arc::clone(&m.weights), &d)
        };
    let w_qa = v41_fix(DeepSeek4DType::Q8_0, 1280, 5120, 10)?;
    let w_kv = v41_fix(DeepSeek4DType::Q8_0, 512, 5120, 11)?;
    let w_qb = v41_fix(DeepSeek4DType::Q8_0, 32768, 1280, 12)?;
    let w_oa = v41_fix(DeepSeek4DType::Q8_0, 8192, 4096, 13)?;
    let w_ob = v41_fix(DeepSeek4DType::Q8_0, 5120, 8192, 14)?;
    let w_sg = v41_fix(DeepSeek4DType::Q8_0, 2304, 5120, 15)?;
    let w_su = v41_fix(DeepSeek4DType::Q8_0, 2304, 5120, 16)?;
    let w_sd = v41_fix(DeepSeek4DType::Q8_0, 5120, 2304, 17)?;
    let w_out = v41_fix(DeepSeek4DType::Q8_0, 129280, 5120, 18)?;

    // Warm up GPU DVFS P-state (~30ms burn on 703 MB output_head) before timing.
    for _ in 0..20 {
        let _ = w_out.forward_v41_decode(&x5120, false)?;
    }
    d.synchronize()?;

    let mut dec_layer_ms = 0.0;
    dec_layer_ms += bench(
        &d,
        "dec Q8 pair qa+kv [1792x5120]",
        (1280 + 512) as f64 * 5120.0 / 32.0 * 34.0,
        2.0 * 1792.0 * 5120.0,
        5,
        40,
        || {
            assert!(DeepSeek4QMatMul::forward_v41_q8_pair_bf16(&w_qa, &w_kv, &x5120)?.is_some());
            Ok(())
        },
    )?;
    dec_layer_ms += bench(
        &d,
        "dec Q8 qb [32768x1280]",
        32768.0 * 1280.0 / 32.0 * 34.0,
        2.0 * 32768.0 * 1280.0,
        5,
        40,
        || {
            let _ = w_qb.forward_v41_decode(&x1280, true)?;
            Ok(())
        },
    )?;
    dec_layer_ms += bench(
        &d,
        "dec Q8 out_a grp8 [8192x4096]",
        8192.0 * 4096.0 / 32.0 * 34.0,
        2.0 * 8192.0 * 4096.0,
        5,
        40,
        || {
            let _ = w_oa.forward_grouped_packed_bf16(&x_grp, 8)?;
            Ok(())
        },
    )?;
    dec_layer_ms += bench(
        &d,
        "dec Q8 out_b [5120x8192]",
        5120.0 * 8192.0 / 32.0 * 34.0,
        2.0 * 5120.0 * 8192.0,
        5,
        40,
        || {
            let _ = w_ob.forward_v41_decode(&x8192, true)?;
            Ok(())
        },
    )?;
    dec_layer_ms += bench(
        &d,
        "dec Q8 shared_gu [2x2304x5120]",
        2.0 * 2304.0 * 5120.0 / 32.0 * 34.0,
        4.0 * 2304.0 * 5120.0,
        5,
        40,
        || {
            assert!(
                DeepSeek4QMatMul::forward_v41_pair_swiglu_bf16(&w_sg, &w_su, &x5120)?.is_some()
            );
            Ok(())
        },
    )?;
    dec_layer_ms += bench(
        &d,
        "dec Q8 shared_down [5120x2304]",
        5120.0 * 2304.0 / 32.0 * 34.0,
        2.0 * 5120.0 * 2304.0,
        5,
        40,
        || {
            let _ = w_sd.forward_v41_decode(&x2304, true)?;
            Ok(())
        },
    )?;

    let e_gu: Vec<DeepSeek4QMatMul> = (0..12)
        .map(|i| v41_fix(DeepSeek4DType::Q2K, 2304, 5120, 100 + i))
        .collect::<Result<_>>()?;
    let e_dn: Vec<DeepSeek4QMatMul> = (0..6)
        .map(|i| v41_fix(DeepSeek4DType::Q2K, 5120, 2304, 200 + i))
        .collect::<Result<_>>()?;
    let gu_refs: [&DeepSeek4QMatMul; 12] = std::array::from_fn(|i| &e_gu[i]);
    let dn_refs: [&DeepSeek4QMatMul; 6] = std::array::from_fn(|i| &e_dn[i]);
    let rws = [0.25f32; 6];

    dec_layer_ms += bench(
        &d,
        "dec Q2K 6x gu_swiglu [12x2304x5120]",
        12.0 * 2304.0 * 5120.0 / 256.0 * 84.0,
        2.0 * 12.0 * 2304.0 * 5120.0,
        5,
        40,
        || {
            assert!(
                DeepSeek4QMatMul::forward_v41_experts_gate_up_swiglu(&x5120, &gu_refs)?.is_some()
            );
            Ok(())
        },
    )?;
    dec_layer_ms += bench(
        &d,
        "dec Q2K 6x down_add [6x5120x2304]",
        6.0 * 5120.0 * 2304.0 / 256.0 * 84.0,
        2.0 * 6.0 * 5120.0 * 2304.0,
        5,
        40,
        || {
            assert!(
                DeepSeek4QMatMul::forward_v41_experts_down_add_bf16(
                    &x_e6_2304, &dn_refs, &rws, &x5120
                )?
                .is_some()
            );
            Ok(())
        },
    )?;
    let out_ms = bench(
        &d,
        "dec Q8 output_head [129280x5120]",
        129280.0 * 5120.0 / 32.0 * 34.0,
        2.0 * 129280.0 * 5120.0,
        3,
        15,
        || {
            let _ = w_out.forward_v41_decode(&x5120, false)?;
            Ok(())
        },
    )?;
    eprintln!(
        "=> Projected 40L linear + output head = {:.2} ms ({:.1} tok/s)",
        40.0 * dec_layer_ms + out_ms,
        1000.0 / (40.0 * dec_layer_ms + out_ms)
    );

    eprintln!(
        "\n=== PREFILL ROOFLINE (T=512 dense Q8_0 + routed Q2_K, with PrefillScratchScope) ==="
    );
    let _scratch = PrefillScratchScope::enter(&d)?;
    let _ = k64_pipelines(md)?;
    let t = 512usize;
    let xp5120 = rows(&d, t, 5120, 20)?;
    let xp1280 = rows(&d, t, 1280, 21)?;
    let xp8192 = rows(&d, t, 8192, 22)?;
    let xp2304 = rows(&d, t, 2304, 23)?;
    let xp_grp = rows(&d, t * 8, 4096, 24)?;
    let mut pf_layer_ms = 0.0;
    pf_layer_ms += bench(
        &d,
        "pf512 Q8 qa [1280x5120]",
        1280.0 * 5120.0 / 32.0 * 34.0,
        2.0 * t as f64 * 1280.0 * 5120.0,
        3,
        15,
        || {
            let _ = w_qa.forward_prefill_rows_bf16(&xp5120)?;
            Ok(())
        },
    )?;
    pf_layer_ms += bench(
        &d,
        "pf512 Q8 qb [32768x1280]",
        32768.0 * 1280.0 / 32.0 * 34.0,
        2.0 * t as f64 * 32768.0 * 1280.0,
        3,
        15,
        || {
            let _ = w_qb.forward_prefill_rows_bf16(&xp1280)?;
            Ok(())
        },
    )?;
    pf_layer_ms += bench(
        &d,
        "pf512 Q8 out_a grp8 [8192x4096]",
        8192.0 * 4096.0 / 32.0 * 34.0,
        2.0 * t as f64 * 8192.0 * 4096.0,
        3,
        15,
        || {
            let _ = w_oa.forward_grouped_prefill_bf16(&xp_grp, 8, t)?;
            Ok(())
        },
    )?;
    pf_layer_ms += bench(
        &d,
        "pf512 Q8 out_b [5120x8192]",
        5120.0 * 8192.0 / 32.0 * 34.0,
        2.0 * t as f64 * 5120.0 * 8192.0,
        3,
        15,
        || {
            let _ = w_ob.forward_prefill_rows_bf16(&xp8192)?;
            Ok(())
        },
    )?;
    pf_layer_ms += bench(
        &d,
        "pf512 Q8 shared_gu [2x2304x5120]",
        2.0 * 2304.0 * 5120.0 / 32.0 * 34.0,
        4.0 * t as f64 * 2304.0 * 5120.0,
        3,
        15,
        || {
            let _ = DeepSeek4QMatMul::forward_prefill_pair_swiglu_bf16(&w_sg, &w_su, &xp5120)?;
            Ok(())
        },
    )?;
    pf_layer_ms += bench(
        &d,
        "pf512 Q8 shared_down [5120x2304]",
        5120.0 * 2304.0 / 32.0 * 34.0,
        2.0 * t as f64 * 5120.0 * 2304.0,
        3,
        15,
        || {
            let _ = w_sd.forward_prefill_rows_bf16(&xp2304)?;
            Ok(())
        },
    )?;
    let _ = bench(
        &d,
        "pf512 Q8 shared F16-chained GU+DN",
        3.0 * 2304.0 * 5120.0 / 32.0 * 34.0,
        6.0 * t as f64 * 2304.0 * 5120.0,
        3,
        15,
        || {
            let mid = dense_q8_pair_swiglu_bf16_f16out(
                w_sg.raw_bytes(),
                w_su.raw_bytes(),
                &xp5120,
                5120,
                2304,
            )?
            .unwrap();
            let _ = dense_q8_bf16(w_sd.raw_bytes(), &mid, 2304, 5120)?.unwrap();
            Ok(())
        },
    )?;

    // Simulate routed Q2K at T=512 (3072 routes / 256e) and T=4096 (24576 routes / 384e).
    for (label, n_tok, n_exp) in [
        (
            "pf512 Q2K routed (3072r / 256e, avg 12)",
            512usize,
            256usize,
        ),
        (
            "pf4096 Q2K routed (24576r / 384e, avg 64)",
            4096usize,
            384usize,
        ),
    ] {
        let xp = rows(&d, n_tok, 5120, 30)?;
        let total_r = 6 * n_tok;
        let mut r_toks: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
        for r in 0..total_r {
            // Zipf-like skew: ~50% routes to top 25% experts, rest spread over tail
            let e = if (r % 2) == 0 {
                (r * 131 + (r / 7) * 17) % (n_exp / 4)
            } else {
                (r * 131 + (r / 7) * 17) % n_exp
            };
            r_toks[e].push((r / 6) as u32);
        }
        let active: Vec<usize> = (0..n_exp).filter(|&i| !r_toks[i].is_empty()).collect();
        let active_rows: Vec<Vec<u32>> = active.iter().map(|&i| r_toks[i].clone()).collect();
        let gates_t: Vec<&Tensor> = active
            .iter()
            .map(|&i| e_gu[(i % 6) * 2].raw_bytes())
            .collect();
        let ups_t: Vec<&Tensor> = active
            .iter()
            .map(|&i| e_gu[(i % 6) * 2 + 1].raw_bytes())
            .collect();
        let dns_t: Vec<&Tensor> = active.iter().map(|&i| e_dn[i % 6].raw_bytes()).collect();
        let mlp_ms = bench(
            &d,
            &format!("{label} FUSED MLP(F16+BF16)"),
            active.len() as f64 * 3.0 * 2304.0 * 5120.0 / 256.0 * 84.0,
            2.0 * total_r as f64 * 3.0 * 2304.0 * 5120.0,
            2,
            8,
            || {
                let _ = experts_packed_q2k_mlp(
                    &gates_t,
                    &ups_t,
                    &dns_t,
                    &active_rows,
                    &xp,
                    5120,
                    2304,
                    true,
                )?
                .unwrap();
                Ok(())
            },
        )?;
        eprintln!(
            "   => {label} FUSED MLP = {:.2} ms/layer ({:.0} ms / 40L -> {:.0} tok/s MoE-only)",
            mlp_ms,
            40.0 * mlp_ms,
            n_tok as f64 * 1000.0 / (40.0 * mlp_ms)
        );
        if n_tok == 512 {
            pf_layer_ms += mlp_ms;
        }
    }
    eprintln!(
        "=> Projected 40L pf512 linear = {:.1} ms ({:.0} tok/s)",
        40.0 * pf_layer_ms,
        512.0 * 1000.0 / (40.0 * pf_layer_ms)
    );
    Ok(())
}

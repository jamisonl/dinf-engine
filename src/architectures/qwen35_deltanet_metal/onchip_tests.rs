use super::*;

struct Fixture {
    state: Tensor,
    conv: Tensor,
    alpha: Tensor,
    beta: Tensor,
    a: Tensor,
    dt: Tensor,
    rows: usize,
    key_heads: usize,
    value_heads: usize,
}

fn tensor_with_offset(device: &Device, len: usize, salt: usize, scale: f32) -> Result<Tensor> {
    let values = (0..len + 7)
        .map(|index| (((index * 17 + salt) % 53) as f32 - 26.) * scale)
        .collect::<Vec<_>>();
    Tensor::from_vec(values, len + 7, device)?.narrow(0, 7, len)
}

impl Fixture {
    fn new(device: &Device, rows: usize, key_heads: usize, value_heads: usize) -> Result<Self> {
        let conv_dim = key_heads * 256 + value_heads * 128;
        Ok(Self {
            state: tensor_with_offset(device, value_heads * 128 * 128, 3, 0.001)?,
            conv: tensor_with_offset(device, rows * conv_dim, 7, 0.03)?,
            // Include large positive/negative gates, exercising both softplus branches.
            alpha: tensor_with_offset(device, rows * value_heads, 11, 1.2)?,
            beta: tensor_with_offset(device, rows * value_heads, 19, 1.2)?,
            a: Tensor::full(-0.7f32, value_heads + 7, device)?.narrow(0, 7, value_heads)?,
            dt: tensor_with_offset(device, value_heads, 23, 0.01)?,
            rows,
            key_heads,
            value_heads,
        })
    }

    fn run(&self, onchip: bool, record_replay: bool) -> Result<Tensor> {
        self.scan(&self.state, 0, self.rows, onchip, record_replay)
    }

    fn scan(
        &self,
        state: &Tensor,
        start: usize,
        rows: usize,
        onchip: bool,
        record_replay: bool,
    ) -> Result<Tensor> {
        let conv_dim = self.key_heads * 256 + self.value_heads * 128;
        let conv = self.conv.narrow(0, start * conv_dim, rows * conv_dim)?;
        let alpha = self
            .alpha
            .narrow(0, start * self.value_heads, rows * self.value_heads)?;
        let beta = self
            .beta
            .narrow(0, start * self.value_heads, rows * self.value_heads)?;
        let op = DeltaNetPrefill {
            beta_raw: &beta,
            a: &self.a,
            dt_bias: &self.dt,
            gate: None,
            norm_weight: None,
            norm_eps: 0.0,
            gate_mode: 0,
            seq_len: rows,
            n_k_heads: self.key_heads,
            n_v_heads: self.value_heads,
            key_dim: 128,
            value_dim: 128,
            record_replay,
            pool_replay_terms: false,
            onchip_state: onchip,
            reuse_state_output: None,
            fused_conv: None,
            conv_state_output: Mutex::new(None),
            side_outputs: Mutex::new(None),
        };
        let next_state = state.apply_op3_no_bwd(&conv, &alpha, &op)?;
        let (y_storage, replay_storages, _output_gated) = op
            .side_outputs
            .into_inner()
            .unwrap_or_else(|error| error.into_inner())
            .expect("prefill op produced side outputs");
        let y = Tensor::from((
            Storage::Metal(y_storage),
            Shape::from(rows * self.value_heads * 128),
        ));
        let mut parts = vec![y, next_state.flatten_all()?];
        if let Some((keys, deltas, decays)) = replay_storages {
            parts.push(Tensor::from((
                Storage::Metal(keys),
                Shape::from(rows * self.value_heads * 128),
            )));
            parts.push(Tensor::from((
                Storage::Metal(deltas),
                Shape::from(rows * self.value_heads * 128),
            )));
            parts.push(Tensor::from((
                Storage::Metal(decays),
                Shape::from(rows * self.value_heads),
            )));
        }
        let refs = parts.iter().collect::<Vec<_>>();
        Tensor::cat(&refs, 0)
    }
}

// Metal can round differently when a state load changes address space, even
// with the same scalar reduction order. Keep this tighter than the existing
// recurrent-reference tolerance (2e-5); real-model token parity is a separate gate.
fn assert_parity(actual: &Tensor, expected: &Tensor, label: &str) -> Result<()> {
    let actual = actual.flatten_all()?.to_vec1::<f32>()?;
    let expected = expected.flatten_all()?.to_vec1::<f32>()?;
    assert_eq!(actual.len(), expected.len(), "{label} size");
    let mut max_error = 0_f32;
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            actual.is_finite() && expected.is_finite(),
            "{label}[{index}] nonfinite"
        );
        let error = (actual - expected).abs();
        max_error = max_error.max(error);
        assert!(
            error <= 1e-5,
            "{label}[{index}]: {actual} != {expected} (error {error})"
        );
    }
    eprintln!("onchip parity {label}: max_abs_error={max_error:e}");
    Ok(())
}

#[test]
fn onchip_prefill_outputs_state_and_replay() -> anyhow::Result<()> {
    let Some(device) = crate::test_metal_device() else {
        return Ok(());
    };
    anyhow::ensure!(
        onchip_prefill_pipeline(device.as_metal_device()?)?.is_some(),
        "on-chip pipeline unavailable"
    );
    for (key_heads, value_heads, lengths) in [
        (2, 4, vec![2, 7, 8, 17, 31, 32, 127, 128, 129, 257]),
        (16, 32, vec![8, 128]),
        (16, 48, vec![8, 129]),
    ] {
        for rows in lengths {
            let fixture = Fixture::new(&device, rows, key_heads, value_heads)?;
            for tape in [false, true] {
                let expected = fixture.run(false, tape)?;
                let actual = fixture.run(true, tape)?;
                assert_parity(
                    &actual,
                    &expected,
                    &format!("heads={value_heads}, rows={rows}, tape={tape}"),
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn onchip_prefill_split_carry_and_every_replay_prefix() -> anyhow::Result<()> {
    let Some(device) = crate::test_metal_device() else {
        return Ok(());
    };
    anyhow::ensure!(
        onchip_prefill_pipeline(device.as_metal_device()?)?.is_some(),
        "on-chip pipeline unavailable"
    );
    let fixture = Fixture::new(&device, 17, 2, 4)?;
    let full = fixture.run(true, true)?;
    let heads = fixture.value_heads;
    let y_count = fixture.rows * heads * 128;
    let state_count = heads * 128 * 128;
    let key_count = fixture.rows * heads * 128;
    let keys =
        full.narrow(0, y_count + state_count, key_count)?
            .reshape((fixture.rows, heads, 128))?;
    let deltas = full
        .narrow(0, y_count + state_count + key_count, key_count)?
        .reshape((fixture.rows, heads, 128))?;
    let decays = full
        .narrow(
            0,
            y_count + state_count + 2 * key_count,
            fixture.rows * heads,
        )?
        .reshape((fixture.rows, heads))?;
    let initial = fixture.state.reshape((heads, 128, 128))?;
    for prefix in 1..=fixture.rows {
        let generic = fixture.scan(&fixture.state, 0, prefix, false, false)?;
        let expected_state = generic.narrow(0, prefix * heads * 128, state_count)?;
        let replayed = replay(&initial, &keys, &deltas, &decays, prefix)?;
        assert_parity(&replayed, &expected_state, "replay prefix")?;
    }
    for prefix in [2, 7, 8, 15] {
        let first = fixture.scan(&fixture.state, 0, prefix, true, false)?;
        let state = first.narrow(0, prefix * heads * 128, state_count)?;
        let last = fixture.scan(&state, prefix, fixture.rows - prefix, true, false)?;
        assert_parity(
            &first.narrow(0, 0, prefix * heads * 128)?,
            &full.narrow(0, 0, prefix * heads * 128)?,
            "split prefix output",
        )?;
        assert_parity(
            &last,
            &full.narrow(
                0,
                prefix * heads * 128,
                (fixture.rows - prefix) * heads * 128 + state_count,
            )?,
            "split suffix and carry",
        )?;
    }
    Ok(())
}

#[test]
fn wy_chunkwise_prefill_matches_generic_across_exact_and_partial_chunks() -> anyhow::Result<()> {
    let Some(device) = crate::test_metal_device() else {
        return Ok(());
    };
    if wy_prefill_pipelines(device.as_metal_device()?).is_none() {
        return Ok(());
    }
    for rows in [64usize, 65, 128, 131] {
        let fixture = Fixture::new(&device, rows, 2, 6)?;
        let actual = fixture.run(true, false)?;
        let expected = fixture.run(false, false)?;
        assert_parity(&actual, &expected, &format!("wy chunkwise rows={rows}"))?;
    }
    Ok(())
}

#[test]
fn wy_chunkwise_prefill_fused_gate_f16_matches_separate() -> anyhow::Result<()> {
    let Some(device) = crate::test_metal_device() else {
        return Ok(());
    };
    if wy_prefill_pipelines(device.as_metal_device()?).is_none() {
        return Ok(());
    }
    let eps = 1e-6f32;
    for rows in [64usize, 97] {
        let fixture = Fixture::new(&device, rows, 2, 6)?;
        let total_value_dim = fixture.value_heads * 128;
        let gate_data: Vec<f32> = (0..rows * total_value_dim)
            .map(|i| (((i * 19 + 7) % 101) as f32 - 50.0) / 31.0)
            .collect();
        let norm_data: Vec<f32> = (0..128)
            .map(|i| 0.75 + ((i * 13) % 29) as f32 / 37.0)
            .collect();
        let gate = Tensor::from_vec(gate_data, (1, rows, total_value_dim), &device)?;
        let norm_weight = Tensor::from_vec(norm_data, 128, &device)?;

        let unfused_op = DeltaNetPrefill {
            beta_raw: &fixture.beta,
            a: &fixture.a,
            dt_bias: &fixture.dt,
            gate: None,
            norm_weight: None,
            norm_eps: 0.0,
            gate_mode: 0,
            seq_len: rows,
            n_k_heads: fixture.key_heads,
            n_v_heads: fixture.value_heads,
            key_dim: 128,
            value_dim: 128,
            record_replay: false,
            pool_replay_terms: false,
            onchip_state: true,
            reuse_state_output: None,
            fused_conv: None,
            conv_state_output: Mutex::new(None),
            side_outputs: Mutex::new(None),
        };
        let state_ref =
            fixture
                .state
                .apply_op3_no_bwd(&fixture.conv, &fixture.alpha, &unfused_op)?;
        let (y_ref_storage, _, gated_ref) = unfused_op
            .side_outputs
            .into_inner()
            .unwrap()
            .expect("unfused side output");
        assert!(!gated_ref);
        let y_ref = Tensor::from((
            Storage::Metal(y_ref_storage),
            Shape::from((rows, fixture.value_heads, 128)),
        ));
        let expected_f32 =
            crate::architectures::fused_norm_metal::try_fused_head_rms_norm_silu_gate(
                &y_ref,
                &gate,
                &norm_weight,
                rows,
                fixture.value_heads,
                128,
                eps,
            )?
            .expect("fused head rms norm silu gate");
        let expected_f16 = expected_f32.to_dtype(DType::F16)?.to_dtype(DType::F32)?;

        let fused_op = DeltaNetPrefill {
            beta_raw: &fixture.beta,
            a: &fixture.a,
            dt_bias: &fixture.dt,
            gate: Some(&gate),
            norm_weight: Some(&norm_weight),
            norm_eps: eps,
            gate_mode: 1,
            seq_len: rows,
            n_k_heads: fixture.key_heads,
            n_v_heads: fixture.value_heads,
            key_dim: 128,
            value_dim: 128,
            record_replay: false,
            pool_replay_terms: false,
            onchip_state: true,
            reuse_state_output: None,
            fused_conv: None,
            conv_state_output: Mutex::new(None),
            side_outputs: Mutex::new(None),
        };
        let state_act = fixture
            .state
            .apply_op3_no_bwd(&fixture.conv, &fixture.alpha, &fused_op)?;
        let (y_act_storage, _, gated_act) = fused_op
            .side_outputs
            .into_inner()
            .unwrap()
            .expect("fused side output");
        assert!(gated_act);
        let y_act = Tensor::from((
            Storage::Metal(y_act_storage),
            Shape::from((1, rows, total_value_dim)),
        ));
        assert_eq!(y_act.dtype(), DType::F16);
        assert_parity(
            &state_act.flatten_all()?,
            &state_ref.flatten_all()?,
            &format!("wy fused gate state rows={rows}"),
        )?;
        let act_vec = y_act
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let exp_vec = expected_f16.flatten_all()?.to_vec1::<f32>()?;
        let max_diff = act_vec
            .iter()
            .zip(&exp_vec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        anyhow::ensure!(
            max_diff <= 2e-3,
            "wy fused gate f16 rows={rows} drifted: max_diff={max_diff}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "manual synchronized Metal performance comparison"]
fn bench_onchip_prefill() -> anyhow::Result<()> {
    let Some(device) = crate::test_metal_device() else {
        return Ok(());
    };
    anyhow::ensure!(
        onchip_prefill_pipeline(device.as_metal_device()?)?.is_some(),
        "on-chip pipeline unavailable"
    );
    for rows in [2, 7, 8, 17, 32, 128, 257] {
        let fixture = Fixture::new(&device, rows, 16, 32)?;
        for _ in 0..2 {
            assert_parity(
                &fixture.run(true, false)?,
                &fixture.run(false, false)?,
                "benchmark parity",
            )?;
        }
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..7 {
            for enabled in if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let started = std::time::Instant::now();
                for _ in 0..10 {
                    let result = fixture.run(enabled, false)?;
                    device.synchronize()?;
                    std::hint::black_box(result);
                }
                times[usize::from(enabled)].push(started.elapsed().as_secs_f64() * 1000. / 10.);
            }
        }
        for time in &mut times {
            time.sort_by(f64::total_cmp);
        }
        println!(
            "onchip_prefill rows={rows} generic_ms={:.6} onchip_ms={:.6} speedup={:.3}",
            times[0][3],
            times[1][3],
            times[0][3] / times[1][3]
        );
    }
    Ok(())
}

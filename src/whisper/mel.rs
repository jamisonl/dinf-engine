//! Whisper audio resampling, STFT, and Slaney log-mel spectrogram frontend.
//!
//! Matches OpenAI Whisper and HuggingFace `WhisperFeatureExtractor`:
//! - 16 kHz mono PCM input
//! - 30-second chunks (`480_000` samples -> `3_000` frames)
//! - Periodic 400-sample Hann window, hop length 160, reflect padding 200
//! - Slaney-scaled & area-normalized mel filterbank (80 or 128 mel bins)
//! - Log10 compression clamped to `[max - 8, max]` and scaled by `(x + 4) / 4`

use std::f64::consts::PI;

use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};

/// Sample rate expected by all Whisper checkpoints (16 kHz).
pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
/// STFT window / FFT size (25 ms at 16 kHz).
pub const WHISPER_N_FFT: usize = 400;
/// STFT hop length (10 ms at 16 kHz).
pub const WHISPER_HOP_LENGTH: usize = 160;
/// Number of unique non-negative frequency bins (`N_FFT / 2 + 1`).
pub const WHISPER_N_FREQ_BINS: usize = WHISPER_N_FFT / 2 + 1;
/// Audio chunk duration in seconds.
pub const WHISPER_CHUNK_SECONDS: usize = 30;
/// Samples per 30-second chunk (`16_000 * 30`).
pub const WHISPER_CHUNK_SAMPLES: usize = WHISPER_SAMPLE_RATE as usize * WHISPER_CHUNK_SECONDS;
/// Mel spectrogram frames per 30-second chunk (`480_000 / 160`).
pub const WHISPER_N_FRAMES: usize = WHISPER_CHUNK_SAMPLES / WHISPER_HOP_LENGTH;

/// Linearly resample mono audio from `input_sample_rate` to 16 kHz.
///
/// For 16 kHz input this returns a direct clone with no distortion.
pub fn resample_to_16k(samples: &[f32], input_sample_rate: u32) -> Result<Vec<f32>> {
    ensure!(
        input_sample_rate > 0,
        "input sample rate must be greater than zero"
    );
    if samples.is_empty() || input_sample_rate == WHISPER_SAMPLE_RATE {
        return Ok(samples.to_vec());
    }
    let ratio = f64::from(input_sample_rate) / f64::from(WHISPER_SAMPLE_RATE);
    let output_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut output = Vec::with_capacity(output_len);
    let last_index = samples.len() - 1;
    for out_idx in 0..output_len {
        let src_pos = out_idx as f64 * ratio;
        let idx0 = (src_pos.floor() as usize).min(last_index);
        let idx1 = (idx0 + 1).min(last_index);
        let frac = (src_pos - idx0 as f64) as f32;
        output.push(samples[idx0] * (1.0 - frac) + samples[idx1] * frac);
    }
    Ok(output)
}

/// Compute root-mean-square energy of an audio slice.
pub fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = if s.is_finite() { f64::from(s) } else { 0.0 };
            v * v
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Precomputed frontend tables (Hann window, 400-pt FFT twiddles, Slaney mel filterbank).
pub(crate) struct MelFrontend {
    num_mel_bins: usize,
    hann_window: [f64; WHISPER_N_FFT],
    /// Row-major `[num_mel_bins, WHISPER_N_FREQ_BINS]` Slaney mel weights.
    mel_filters: Vec<f64>,
    /// Twiddle factors for 400 = 16 * 25 mixed-radix FFT.
    twiddle_re: [f64; WHISPER_N_FFT],
    twiddle_im: [f64; WHISPER_N_FFT],
}

impl MelFrontend {
    /// Build a mel frontend for `num_mel_bins` (80 for Whisper v1/v2, 128 for v3/turbo).
    pub(crate) fn new(num_mel_bins: usize) -> Result<Self> {
        ensure!(
            matches!(num_mel_bins, 80 | 128),
            "unsupported Whisper mel bin count {num_mel_bins}; expected 80 or 128"
        );
        let mut hann_window = [0.0_f64; WHISPER_N_FFT];
        for (n, slot) in hann_window.iter_mut().enumerate() {
            // Periodic Hann window matching `torch.hann_window(400, periodic=True)`.
            *slot = 0.5 * (1.0 - (2.0 * PI * n as f64 / WHISPER_N_FFT as f64).cos());
        }
        let mel_filters = build_slaney_mel_filterbank(
            num_mel_bins,
            WHISPER_N_FFT,
            f64::from(WHISPER_SAMPLE_RATE),
        );
        // Precompute W_400^(n1 * k2) for n1 in 0..16, k2 in 0..25.
        let mut twiddle_re = [0.0_f64; WHISPER_N_FFT];
        let mut twiddle_im = [0.0_f64; WHISPER_N_FFT];
        for n1 in 0..16 {
            for k2 in 0..25 {
                let angle = -2.0 * PI * (n1 * k2) as f64 / WHISPER_N_FFT as f64;
                let idx = n1 * 25 + k2;
                twiddle_re[idx] = angle.cos();
                twiddle_im[idx] = angle.sin();
            }
        }
        Ok(Self {
            num_mel_bins,
            hann_window,
            mel_filters,
            twiddle_re,
            twiddle_im,
        })
    }

    /// Convert a <= 30-second 16 kHz mono PCM chunk into a `[1, num_mel_bins, 3000]` F32 tensor.
    pub(crate) fn chunk_to_mel_tensor(&self, pcm_chunk: &[f32], device: &Device) -> Result<Tensor> {
        let data = self.chunk_to_mel_vec(pcm_chunk)?;
        Ok(Tensor::from_vec(
            data,
            (1, self.num_mel_bins, WHISPER_N_FRAMES),
            device,
        )?)
    }

    /// Compute the flattened `[num_mel_bins, 3000]` log-mel spectrogram for one <= 30s chunk.
    pub(crate) fn chunk_to_mel_vec(&self, pcm_chunk: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            pcm_chunk.len() <= WHISPER_CHUNK_SAMPLES,
            "audio chunk length {} exceeds maximum 30-second chunk {}",
            pcm_chunk.len(),
            WHISPER_CHUNK_SAMPLES
        );

        let pad = WHISPER_N_FFT / 2;
        let padded_len = WHISPER_CHUNK_SAMPLES + 2 * pad;
        let mut padded = vec![0.0_f64; padded_len];

        // Copy samples into the center window, sanitizing any non-finite inputs.
        for (dst, &sample) in padded[pad..pad + pcm_chunk.len()]
            .iter_mut()
            .zip(pcm_chunk.iter())
        {
            *dst = if sample.is_finite() {
                f64::from(sample).clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        // Reflect padding matching `torch.stft(..., center=True, pad_mode="reflect")`.
        for i in 0..pad {
            padded[i] = padded[2 * pad - i];
            padded[pad + WHISPER_CHUNK_SAMPLES + i] = padded[pad + WHISPER_CHUNK_SAMPLES - 2 - i];
        }

        let mut mel_spec = vec![0.0_f64; self.num_mel_bins * WHISPER_N_FRAMES];
        let mut windowed = [0.0_f64; WHISPER_N_FFT];
        let mut power = [0.0_f64; WHISPER_N_FREQ_BINS];
        let mut max_log = f64::NEG_INFINITY;

        for frame in 0..WHISPER_N_FRAMES {
            let start = frame * WHISPER_HOP_LENGTH;
            let slice = &padded[start..start + WHISPER_N_FFT];
            for i in 0..WHISPER_N_FFT {
                windowed[i] = slice[i] * self.hann_window[i];
            }
            self.rfft_400_power(&windowed, &mut power);

            for m in 0..self.num_mel_bins {
                let row = &self.mel_filters[m * WHISPER_N_FREQ_BINS..(m + 1) * WHISPER_N_FREQ_BINS];
                let mut acc = 0.0_f64;
                for k in 0..WHISPER_N_FREQ_BINS {
                    acc += row[k] * power[k];
                }
                let log_val = acc.max(1e-10).log10();
                if log_val > max_log {
                    max_log = log_val;
                }
                mel_spec[m * WHISPER_N_FRAMES + frame] = log_val;
            }
        }

        let floor = max_log - 8.0;
        let out = mel_spec
            .into_iter()
            .map(|v| ((v.max(floor) + 4.0) / 4.0) as f32)
            .collect();
        Ok(out)
    }

    /// Exact 400-point real-input DFT power spectrum (`|X[k]|^2` for `k = 0..201`)
    /// via Cooley-Tukey `400 = 16 * 25` mixed-radix decomposition.
    ///
    /// Index mapping:
    /// - Input: `n = 16 * n2 + n1` (`n1 in 0..16`, `n2 in 0..25`)
    /// - Output: `k = 25 * k1 + k2` (`k1 in 0..16`, `k2 in 0..25`)
    fn rfft_400_power(
        &self,
        input: &[f64; WHISPER_N_FFT],
        power_out: &mut [f64; WHISPER_N_FREQ_BINS],
    ) {
        // Stage 1: 16 independent 25-point real-input DFTs (via 5 x 5 Cooley-Tukey),
        // multiplied by twiddle factor W_400^(n1 * k2).
        let mut stage_re = [0.0_f64; WHISPER_N_FFT];
        let mut stage_im = [0.0_f64; WHISPER_N_FFT];

        let mut in25 = [0.0_f64; 25];
        let mut out25_re = [0.0_f64; 25];
        let mut out25_im = [0.0_f64; 25];

        for n1 in 0..16 {
            for n2 in 0..25 {
                in25[n2] = input[16 * n2 + n1];
            }
            dft25_real(&in25, &mut out25_re, &mut out25_im);
            let tw_base = n1 * 25;
            for k2 in 0..25 {
                let ar = out25_re[k2];
                let ai = out25_im[k2];
                let wr = self.twiddle_re[tw_base + k2];
                let wi = self.twiddle_im[tw_base + k2];
                let dst = k2 * 16 + n1;
                stage_re[dst] = ar * wr - ai * wi;
                stage_im[dst] = ar * wi + ai * wr;
            }
        }

        // Stage 2: 25 independent 16-point radix-2 FFTs.
        for k2 in 0..25 {
            let base = k2 * 16;
            let mut re = [0.0_f64; 16];
            let mut im = [0.0_f64; 16];
            re.copy_from_slice(&stage_re[base..base + 16]);
            im.copy_from_slice(&stage_im[base..base + 16]);
            fft16(&mut re, &mut im);
            for k1 in 0..16 {
                let k = 25 * k1 + k2;
                if k < WHISPER_N_FREQ_BINS {
                    power_out[k] = re[k1] * re[k1] + im[k1] * im[k1];
                }
            }
        }
    }
}

/// Exact 25-point DFT of a real vector using `25 = 5 * 5` Cooley-Tukey.
#[inline]
fn dft25_real(input: &[f64; 25], out_re: &mut [f64; 25], out_im: &mut [f64; 25]) {
    // Cosines/sines for 5-point DFT: W_5^1 and W_5^2.
    const C1: f64 = 0.309_016_994_374_947_45; // cos(2*pi/5)
    const S1: f64 = -0.951_056_516_295_153_5; // -sin(2*pi/5)
    const C2: f64 = -0.809_016_994_374_947_5; // cos(4*pi/5)
    const S2: f64 = -0.587_785_252_292_473_1; // -sin(4*pi/5)

    // Precomputed W_25^(n1 * k2) for n1, k2 in 0..5.
    // Angle = -2*pi*(n1*k2)/25.
    static TW25: std::sync::OnceLock<([f64; 25], [f64; 25])> = std::sync::OnceLock::new();
    let (tw_re, tw_im) = TW25.get_or_init(|| {
        let mut re = [0.0_f64; 25];
        let mut im = [0.0_f64; 25];
        for n1 in 0..5 {
            for k2 in 0..5 {
                let angle = -2.0 * PI * (n1 * k2) as f64 / 25.0;
                re[n1 * 5 + k2] = angle.cos();
                im[n1 * 5 + k2] = angle.sin();
            }
        }
        (re, im)
    });

    // 5 real-input 5-point DFTs across rows n2 = 0..5 for each n1 = 0..5.
    let mut mid_re = [0.0_f64; 25];
    let mut mid_im = [0.0_f64; 25];
    for n1 in 0..5 {
        let x0 = input[n1];
        let x1 = input[5 + n1];
        let x2 = input[10 + n1];
        let x3 = input[15 + n1];
        let x4 = input[20 + n1];

        let t1 = x1 + x4;
        let t2 = x2 + x3;
        let t3 = x1 - x4;
        let t4 = x2 - x3;

        let y_re = [
            x0 + t1 + t2,
            x0 + C1 * t1 + C2 * t2,
            x0 + C2 * t1 + C1 * t2,
            x0 + C2 * t1 + C1 * t2,
            x0 + C1 * t1 + C2 * t2,
        ];
        let y_im = [
            0.0,
            S1 * t3 + S2 * t4,
            S2 * t3 - S1 * t4,
            -(S2 * t3 - S1 * t4),
            -(S1 * t3 + S2 * t4),
        ];

        for k2 in 0..5 {
            let wr = tw_re[n1 * 5 + k2];
            let wi = tw_im[n1 * 5 + k2];
            let dst = k2 * 5 + n1;
            mid_re[dst] = y_re[k2] * wr - y_im[k2] * wi;
            mid_im[dst] = y_re[k2] * wi + y_im[k2] * wr;
        }
    }

    // 5 complex 5-point DFTs over n1 = 0..5 for each k2 = 0..5.
    for k2 in 0..5 {
        let b = k2 * 5;
        let (r0, i0) = (mid_re[b], mid_im[b]);
        let (r1, i1) = (mid_re[b + 1], mid_im[b + 1]);
        let (r2, i2) = (mid_re[b + 2], mid_im[b + 2]);
        let (r3, i3) = (mid_re[b + 3], mid_im[b + 3]);
        let (r4, i4) = (mid_re[b + 4], mid_im[b + 4]);

        let tr1 = r1 + r4;
        let tr2 = r2 + r3;
        let tr3 = r1 - r4;
        let tr4 = r2 - r3;

        let ti1 = i1 + i4;
        let ti2 = i2 + i3;
        let ti3 = i1 - i4;
        let ti4 = i2 - i3;

        // k1 = 0
        out_re[k2] = r0 + tr1 + tr2;
        out_im[k2] = i0 + ti1 + ti2;

        // k1 = 1, 4
        let a_r1 = r0 + C1 * tr1 + C2 * tr2;
        let a_i1 = i0 + C1 * ti1 + C2 * ti2;
        let b_r1 = S1 * ti3 + S2 * ti4;
        let b_i1 = S1 * tr3 + S2 * tr4;
        out_re[5 + k2] = a_r1 - b_r1;
        out_im[5 + k2] = a_i1 + b_i1;
        out_re[20 + k2] = a_r1 + b_r1;
        out_im[20 + k2] = a_i1 - b_i1;

        // k1 = 2, 3
        let a_r2 = r0 + C2 * tr1 + C1 * tr2;
        let a_i2 = i0 + C2 * ti1 + C1 * ti2;
        let b_r2 = S2 * ti3 - S1 * ti4;
        let b_i2 = S2 * tr3 - S1 * tr4;
        out_re[10 + k2] = a_r2 - b_r2;
        out_im[10 + k2] = a_i2 + b_i2;
        out_re[15 + k2] = a_r2 + b_r2;
        out_im[15 + k2] = a_i2 - b_i2;
    }
}

/// In-place 16-point radix-2 decimation-in-time FFT.
#[inline]
fn fft16(re: &mut [f64; 16], im: &mut [f64; 16]) {
    const BIT_REV: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
    let mut r = [0.0_f64; 16];
    let mut i = [0.0_f64; 16];
    for idx in 0..16 {
        r[idx] = re[BIT_REV[idx]];
        i[idx] = im[BIT_REV[idx]];
    }

    // Stage len = 2
    for start in (0..16).step_by(2) {
        let (ar, ai) = (r[start], i[start]);
        let (br, bi) = (r[start + 1], i[start + 1]);
        r[start] = ar + br;
        i[start] = ai + bi;
        r[start + 1] = ar - br;
        i[start + 1] = ai - bi;
    }

    // Stage len = 4 (twiddles: 1, -i)
    for start in (0..16).step_by(4) {
        let (ar, ai) = (r[start], i[start]);
        let (br, bi) = (r[start + 2], i[start + 2]);
        r[start] = ar + br;
        i[start] = ai + bi;
        r[start + 2] = ar - br;
        i[start + 2] = ai - bi;

        let (ar, ai) = (r[start + 1], i[start + 1]);
        let (br, bi) = (i[start + 3], -r[start + 3]); // * (-i)
        r[start + 1] = ar + br;
        i[start + 1] = ai + bi;
        r[start + 3] = ar - br;
        i[start + 3] = ai - bi;
    }

    // Stage len = 8
    const SQRT1_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const W8_RE: [f64; 4] = [1.0, SQRT1_2, 0.0, -SQRT1_2];
    const W8_IM: [f64; 4] = [0.0, -SQRT1_2, -1.0, -SQRT1_2];
    for start in (0..16).step_by(8) {
        for j in 0..4 {
            let wr = W8_RE[j];
            let wi = W8_IM[j];
            let tr = r[start + j + 4] * wr - i[start + j + 4] * wi;
            let ti = r[start + j + 4] * wi + i[start + j + 4] * wr;
            let ar = r[start + j];
            let ai = i[start + j];
            r[start + j] = ar + tr;
            i[start + j] = ai + ti;
            r[start + j + 4] = ar - tr;
            i[start + j + 4] = ai - ti;
        }
    }

    // Stage len = 16
    static W16: std::sync::OnceLock<([f64; 8], [f64; 8])> = std::sync::OnceLock::new();
    let (w16_re, w16_im) = W16.get_or_init(|| {
        let mut wr = [0.0_f64; 8];
        let mut wi = [0.0_f64; 8];
        for j in 0..8 {
            let angle = -2.0 * PI * j as f64 / 16.0;
            wr[j] = angle.cos();
            wi[j] = angle.sin();
        }
        (wr, wi)
    });
    for j in 0..8 {
        let wr = w16_re[j];
        let wi = w16_im[j];
        let tr = r[j + 8] * wr - i[j + 8] * wi;
        let ti = r[j + 8] * wi + i[j + 8] * wr;
        let ar = r[j];
        let ai = i[j];
        re[j] = ar + tr;
        im[j] = ai + ti;
        re[j + 8] = ar - tr;
        im[j + 8] = ai - ti;
    }
}

/// Build the Slaney-scaled, Slaney-area-normalized mel filterbank matching
/// `librosa.filters.mel(sr=16000, n_fft=400, n_mels=num_mel_bins, norm="slaney", htk=False)`.
pub(crate) fn build_slaney_mel_filterbank(
    num_mel_bins: usize,
    n_fft: usize,
    sample_rate: f64,
) -> Vec<f64> {
    const F_MIN: f64 = 0.0;
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = (MIN_LOG_HZ - F_MIN) / F_SP; // 15.0
    let logstep = 6.4_f64.ln() / 27.0;

    let hz_to_mel = |hz: f64| -> f64 {
        if hz >= MIN_LOG_HZ {
            MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
        } else {
            (hz - F_MIN) / F_SP
        }
    };
    let mel_to_hz = |mel: f64| -> f64 {
        if mel >= MIN_LOG_MEL {
            MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
        } else {
            F_MIN + F_SP * mel
        }
    };

    let f_max = sample_rate / 2.0;
    let min_mel = hz_to_mel(F_MIN);
    let max_mel = hz_to_mel(f_max);

    let n_points = num_mel_bins + 2;
    let mel_freqs: Vec<f64> = (0..n_points)
        .map(|i| {
            let mel = min_mel + (max_mel - min_mel) * (i as f64) / ((n_points - 1) as f64);
            mel_to_hz(mel)
        })
        .collect();

    let n_freq_bins = n_fft / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_freq_bins)
        .map(|k| (k as f64) * sample_rate / (n_fft as f64))
        .collect();

    let mut weights = vec![0.0_f64; num_mel_bins * n_freq_bins];
    for m in 0..num_mel_bins {
        let f_left = mel_freqs[m];
        let f_center = mel_freqs[m + 1];
        let f_right = mel_freqs[m + 2];
        let lower_slope = f_center - f_left;
        let upper_slope = f_right - f_center;
        let enorm = 2.0 / (f_right - f_left);
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - f_left) / lower_slope;
            let upper = (f_right - freq) / upper_slope;
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * n_freq_bins + k] = w;
        }
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_radix_400_matches_naive_dft() {
        let frontend = MelFrontend::new(80).unwrap();
        let mut signal = [0.0_f64; WHISPER_N_FFT];
        for (n, slot) in signal.iter_mut().enumerate() {
            // Deterministic multi-tone signal with non-periodic phase.
            let t = n as f64 / 400.0;
            *slot = (2.0 * PI * 7.3 * t).sin() + 0.4 * (2.0 * PI * 43.1 * t).cos() + 0.1 * t;
        }

        let mut fast_power = [0.0_f64; WHISPER_N_FREQ_BINS];
        frontend.rfft_400_power(&signal, &mut fast_power);

        let mut max_err = 0.0_f64;
        for (k, &got) in fast_power.iter().enumerate() {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (n, &x) in signal.iter().enumerate() {
                let angle = -2.0 * PI * (k * n) as f64 / WHISPER_N_FFT as f64;
                re += x * angle.cos();
                im += x * angle.sin();
            }
            let expected = re * re + im * im;
            max_err = max_err.max((got - expected).abs());
        }
        assert!(
            max_err < 1e-8,
            "400-pt FFT diverged from exact DFT by {max_err}"
        );
    }

    #[test]
    fn mel_spectrogram_detects_sine_frequency_and_shape() {
        for num_mel_bins in [80, 128] {
            let frontend = MelFrontend::new(num_mel_bins).unwrap();
            // 1 second of 1000 Hz tone at 16 kHz.
            let tone: Vec<f32> = (0..16_000)
                .map(|i| (2.0 * PI * 1000.0 * i as f64 / 16_000.0).sin() as f32 * 0.5)
                .collect();
            let mel = frontend.chunk_to_mel_vec(&tone).unwrap();
            assert_eq!(mel.len(), num_mel_bins * WHISPER_N_FRAMES);

            // Check frame 50 (0.5s, inside tone) vs frame 1000 (10s, zero-padded silence).
            let mut best_bin = 0;
            let mut best_val = f32::NEG_INFINITY;
            for m in 0..num_mel_bins {
                let v = mel[m * WHISPER_N_FRAMES + 50];
                assert!(v.is_finite());
                if v > best_val {
                    best_val = v;
                    best_bin = m;
                }
            }
            // At 1000 Hz, Slaney mel = 15.0 out of max_mel ~= 45.24 => bin ~ 1/3 of num_mel_bins.
            let expected_bin = ((num_mel_bins as f64) * 15.0 / 45.24).round() as usize;
            assert!(
                best_bin.abs_diff(expected_bin) <= 2,
                "1 kHz tone peaked at mel bin {best_bin}, expected near {expected_bin} (n_mels={num_mel_bins})"
            );
            // Frame 1000 (silent tail) must be strictly quieter than the active tone peak.
            let silent_val = mel[best_bin * WHISPER_N_FRAMES + 1000];
            assert!(best_val - silent_val > 1.0);
        }
    }

    #[test]
    fn resampler_handles_48k_to_16k() {
        let input: Vec<f32> = (0..480)
            .map(|i| (2.0 * PI * 440.0 * i as f64 / 48_000.0).sin() as f32)
            .collect();
        let output = resample_to_16k(&input, 48_000).unwrap();
        assert_eq!(output.len(), 160);
        // Every 3rd sample of 48k should match 16k directly.
        for (i, &v) in output.iter().enumerate() {
            assert!((v - input[i * 3]).abs() < 1e-5);
        }
    }
}

//! Stateless DSP helpers. Java threw unchecked IllegalArgumentException /
//! NullPointerException on validation failures; in Rust those become panics.

use std::borrow::Cow;

use rustfft::num_complex::Complex;

const DB_MULTIPLIER: f64 = 20.0;
const DB_MIN: f64 = -120.0;
const DOMINANT_FREQ_THRESHOLD_MULTIPLE: f64 = 3.0;

/// Compute the magnitude spectrum of a real signal.
///
/// Only the first N/2 + 1 bins (positive frequencies) are returned.
///
/// # Panics
/// Panics with "signal length must be >= 1, got {len}" if the signal is empty.
/// Panics with "signal contains non-finite value: {v}" if any value is not finite.
pub fn magnitude_spectrum(signal: &[f64]) -> Vec<f64> {
    if signal.is_empty() {
        panic!("signal length must be >= 1, got {}", signal.len());
    }
    for &v in signal {
        if !v.is_finite() {
            panic!("signal contains non-finite value: {}", v);
        }
    }
    let padded = zero_pad_to_power_of_two(signal);
    let fft = rustfft::FftPlanner::new().plan_fft_forward(padded.len());
    let mut buf: Vec<Complex<f64>> = padded.iter().map(|&v| Complex::new(v, 0.0)).collect();
    fft.process(&mut buf);
    let half = buf.len() / 2 + 1;
    buf[..half].iter().map(|c| c.norm()).collect()
}

/// Compute the power spectrum (magnitude²) of a real signal.
pub fn power_spectrum(signal: &[f64]) -> Vec<f64> {
    let mag = magnitude_spectrum(signal);
    mag.iter().map(|m| m * m).collect()
}

/// Compute the power spectrum in decibels (dBFS) relative to a reference level.
///
/// # Panics
/// Panics with "refLevel must be > 0" if ref_level <= 0 or is NaN.
pub fn power_spectrum_db(signal: &[f64], ref_level: f64) -> Vec<f64> {
    if ref_level <= 0.0 || ref_level.is_nan() {
        panic!("refLevel must be > 0");
    }
    let mag = magnitude_spectrum(signal);
    mag.iter()
        .map(|&m| {
            if m > 0.0 {
                (DB_MULTIPLIER * (m / ref_level).log10()).max(DB_MIN)
            } else {
                DB_MIN
            }
        })
        .collect()
}

/// Return the centre frequency (Hz) for each FFT bin.
///
/// # Panics
/// Panics with "Length must be a power of 2, got {fft_len}" if fft_len <= 0 or not a power of 2.
/// Panics with "Sample rate must be in (0, 384000], got {sampling_rate}" otherwise.
pub fn frequency_bins(fft_len: usize, sampling_rate: f64) -> Vec<f64> {
    if fft_len == 0 || (fft_len & (fft_len - 1)) != 0 {
        panic!("Length must be a power of 2, got {}", fft_len);
    }
    if sampling_rate <= 0.0 || sampling_rate > 384_000.0 {
        panic!("Sample rate must be in (0, 384000], got {}", sampling_rate);
    }
    let half = fft_len / 2 + 1;
    (0..half)
        .map(|i| i as f64 * sampling_rate / fft_len as f64)
        .collect()
}

/// Find the dominant frequency in a real signal using FFT peak detection.
///
/// Applies a Hamming window, performs FFT, and returns the frequency of the
/// bin with the highest magnitude above a noise threshold (3× mean magnitude).
///
/// # Panics
/// Panics with "signal length must be >= 2, got {len}" if the signal is too short.
/// Panics with "signal contains non-finite value: {v}" if any value is not finite.
/// Panics with "Sample rate must be in (0, 384000], got {sampling_rate}" otherwise.
pub fn dominant_frequency(signal: &[f64], sampling_rate: f64) -> f64 {
    if signal.len() < 2 {
        panic!("signal length must be >= 2, got {}", signal.len());
    }
    for &v in signal {
        if !v.is_finite() {
            panic!("signal contains non-finite value: {}", v);
        }
    }
    if sampling_rate <= 0.0 || sampling_rate > 384_000.0 {
        panic!("Sample rate must be in (0, 384000], got {}", sampling_rate);
    }

    let windowed = crate::window::WindowFunction::Hamming.apply_copy(signal);
    let padded = zero_pad_to_power_of_two(&windowed);
    let fft = rustfft::FftPlanner::new().plan_fft_forward(padded.len());
    let mut buf: Vec<Complex<f64>> = padded.iter().map(|&v| Complex::new(v, 0.0)).collect();
    fft.process(&mut buf);

    let half = buf.len() / 2;
    let mut max_mag = 0.0;
    let mut max_idx: Option<usize> = None;
    let mut sum = 0.0;
    for (i, c) in buf.iter().enumerate().skip(1).take(half - 1) {
        let mag = c.norm();
        sum += mag;
        if mag > max_mag {
            max_mag = mag;
            max_idx = Some(i);
        }
    }
    let mean = sum / (half - 1) as f64;
    let threshold = mean * DOMINANT_FREQ_THRESHOLD_MULTIPLE;
    match max_idx {
        Some(idx) if idx > 0 && max_mag > threshold => {
            idx as f64 * sampling_rate / buf.len() as f64
        }
        _ => 0.0,
    }
}

/// Detect dominant frequency, with optional window and noise-floor threshold.
///
/// `min_peak` is an absolute magnitude threshold (linear, on FFT magnitude).
/// Returns 0.0 when no peak clears the threshold.
pub fn detect_frequency(
    signal: &[f64],
    sampling_rate: f64,
    window: Option<crate::window::WindowFunction>,
    min_peak: Option<f64>,
) -> f64 {
    if signal.len() < 2 || sampling_rate <= 0.0 || sampling_rate > 384_000.0 {
        return 0.0;
    }
    let mut data = signal.to_vec();
    if let Some(w) = window {
        w.apply(&mut data);
    }
    let padded = zero_pad_to_power_of_two(&data);
    let fft = rustfft::FftPlanner::new().plan_fft_forward(padded.len());
    let mut buf: Vec<Complex<f64>> = padded.iter().map(|&v| Complex::new(v, 0.0)).collect();
    fft.process(&mut buf);
    let half = buf.len() / 2;
    let mut max_mag = 0.0;
    let mut max_idx: usize = 0;
    let mut sum = 0.0;
    for (i, c) in buf.iter().enumerate().take(half).skip(1) {
        let mag = c.norm();
        sum += mag;
        if mag > max_mag {
            max_mag = mag;
            max_idx = i;
        }
    }
    let mean = sum / (half.saturating_sub(1).max(1)) as f64;
    let floor = min_peak
        .unwrap_or(0.0)
        .max(mean * DOMINANT_FREQ_THRESHOLD_MULTIPLE);
    if max_idx > 0 && max_mag > floor {
        max_idx as f64 * sampling_rate / buf.len() as f64
    } else {
        0.0
    }
}

/// Normalized magnitude spectrum in [0, 1] over the positive frequencies.
pub fn normalized_power_spectrum(signal: &[f64]) -> Vec<f64> {
    let mag = magnitude_spectrum(signal);
    let max = mag.iter().cloned().fold(0.0f64, f64::max);
    if max <= 0.0 {
        return vec![0.0; mag.len()];
    }
    mag.into_iter().map(|m| m / max).collect()
}

/// Index of the dominant peak above a noise floor (mean * multiple), skipping bins below `min_bin`.
pub fn peak_bin_above_noise_floor(
    magnitudes: &[f64],
    multiple: f64,
    min_bin: usize,
) -> Option<usize> {
    if magnitudes.len() <= min_bin + 1 {
        return None;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for &m in magnitudes.iter().skip(min_bin) {
        sum += m;
        count += 1;
    }
    let threshold = (sum / count.max(1) as f64) * multiple;
    let mut max_i = None;
    let mut max_v = f64::NEG_INFINITY;
    for (i, &m) in magnitudes.iter().enumerate().skip(min_bin) {
        if m > threshold && m > max_v {
            max_v = m;
            max_i = Some(i);
        }
    }
    max_i
}

/// Zero-pad an array to the next power of two if it isn't one already.
///
/// Returns the input borrowed when it is already a power of two (length 1 is pow2).
/// Empty input stays empty.
pub fn zero_pad_to_power_of_two(data: &[f64]) -> Cow<'_, [f64]> {
    let n = data.len();
    if n == 0 {
        return Cow::Borrowed(data);
    }
    let padded = n.next_power_of_two().max(n);
    if padded == n {
        Cow::Borrowed(data)
    } else {
        let mut out = vec![0.0; padded];
        out[..n].copy_from_slice(data);
        Cow::Owned(out)
    }
}

/// Convert byte pairs (signed 16-bit) to raw double samples, averaged across channels.
///
/// # Panics
/// Panics with "channels must be 1 or 2" if channels is not 1 or 2.
/// Panics with "fftSize must be > 0" if fft_size <= 0.
/// Panics with "Only 16-bit (2-byte) samples are supported, got {bytes_per_sample}" otherwise.
/// Panics with "byte array too small: need {needed} bytes, got {actual}" if the buffer is too small.
pub fn bytes_to_samples(
    bytes: &[u8],
    channels: i32,
    fft_size: i32,
    bytes_per_sample: i32,
    big_endian: bool,
) -> Vec<f64> {
    if !(1..=2).contains(&channels) {
        panic!("channels must be 1 or 2");
    }
    if fft_size <= 0 {
        panic!("fftSize must be > 0");
    }
    if bytes_per_sample != 2 {
        panic!(
            "Only 16-bit (2-byte) samples are supported, got {}",
            bytes_per_sample
        );
    }
    let needed = (fft_size * channels * bytes_per_sample) as usize;
    if bytes.len() < needed {
        panic!(
            "byte array too small: need {} bytes, got {}",
            needed,
            bytes.len()
        );
    }

    let mut samples = Vec::with_capacity(fft_size as usize);
    let mut idx = 0usize;
    for _ in 0..fft_size {
        if channels == 2 {
            let left = read_i16(bytes, idx, big_endian) as f64;
            let right = read_i16(bytes, idx + 2, big_endian) as f64;
            samples.push((left + right) / 2.0);
            idx += 4;
        } else {
            samples.push(read_i16(bytes, idx, big_endian) as f64);
            idx += 2;
        }
    }
    samples
}

fn read_i16(bytes: &[u8], idx: usize, big_endian: bool) -> i16 {
    let b0 = bytes[idx];
    let b1 = bytes[idx + 1];
    let v = if big_endian {
        ((b0 as u16) << 8) | b1 as u16
    } else {
        ((b1 as u16) << 8) | b0 as u16
    };
    v as i16
}

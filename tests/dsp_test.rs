//! Tests for the DSP helpers.

use rust_dsp::dsp;
use std::borrow::Cow;

fn cosine(freq: f64, sample_rate: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate).cos())
        .collect()
}

fn sine(freq: f64, sample_rate: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate).sin())
        .collect()
}

fn sine_wave(freq: f64, sample_rate: f64, num_samples: usize) -> Vec<f64> {
    sine(freq, sample_rate, num_samples)
}

fn next_pow2(n: usize) -> usize {
    let mut p = 1;
    while p < n {
        p <<= 1;
    }
    p
}

#[test]
fn magnitude_spectrum_length() {
    let signal = vec![0.0; 1024];
    let mag = dsp::magnitude_spectrum(&signal);
    assert_eq!(513, mag.len(), "N/2 + 1 bins expected for N=1024");
}

#[test]
fn power_spectrum_of_silence_is_zero() {
    let silence = vec![0.0; 256];
    let power = dsp::power_spectrum(&silence);
    for v in &power {
        assert!((*v).abs() < 1e-20, "Silence should produce zero power");
    }
}

#[test]
fn cosine_at_exact_bin_peak_bin() {
    for (expected_bin, n, sample_rate) in [
        (5, 256usize, 48000.0),
        (10, 512, 44100.0),
        (20, 1024, 48000.0),
        (50, 2048, 96000.0),
    ] {
        let freq = expected_bin as f64 * sample_rate / n as f64;
        let signal = cosine(freq, sample_rate, n);
        let mag = dsp::magnitude_spectrum(&signal);
        let mut peak_bin = 0;
        let mut peak_val = 0.0;
        for (i, &m) in mag.iter().enumerate() {
            if m > peak_val {
                peak_val = m;
                peak_bin = i;
            }
        }
        assert_eq!(
            expected_bin, peak_bin,
            "Peak bin should match the cosine frequency bin"
        );
    }
}

#[test]
fn golden_value_exact_bin_magnitude_spectrum() {
    let sample_rate = 48000.0;
    let n = 2048;
    let expected_bin = 37;
    let freq = expected_bin as f64 * sample_rate / n as f64;

    let signal: Vec<f64> = (0..n)
        .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sample_rate).cos())
        .collect();

    let mag = dsp::magnitude_spectrum(&signal);

    let mut peak_bin = 0;
    let mut peak_val = 0.0;
    for (i, &m) in mag.iter().enumerate() {
        if m > peak_val {
            peak_val = m;
            peak_bin = i;
        }
    }
    assert_eq!(expected_bin, peak_bin, "Peak at exact bin");

    for (i, &m) in mag.iter().enumerate() {
        if i != expected_bin {
            assert!(m.abs() < 1e-10, "Bin {} should have near-zero magnitude", i);
        }
    }
}

#[test]
fn dominant_frequency_detects_440hz() {
    let sample_rate = 48_000.0;
    let n = 2048;
    let freq = 440.0;
    let signal = cosine(freq, sample_rate, n);

    let detected = dsp::dominant_frequency(&signal, sample_rate);
    assert!(
        (detected - freq).abs() <= sample_rate / n as f64,
        "Should detect 440 Hz within one bin resolution"
    );
}

#[test]
fn dominant_frequency_returns_zero_for_silence() {
    let silence = vec![0.0; 1024];
    assert_eq!(0.0, dsp::dominant_frequency(&silence, 48_000.0));
}

#[test]
#[should_panic]
fn dominant_frequency_nan_input_panics() {
    let signal = vec![1.0, f64::NAN, 3.0];
    let _ = dsp::dominant_frequency(&signal, 48000.0);
}

#[test]
fn frequency_bins_length_and_endpoints() {
    let bins = dsp::frequency_bins(1024, 48_000.0);
    assert_eq!(513, bins.len());
    assert!((bins[0] - 0.0).abs() < 1e-10);
    assert!(
        (bins[bins.len() - 1] - 24_000.0).abs() < 1e-6,
        "Last bin = Nyquist"
    );
}

#[test]
fn zero_pad_already_pow2_borrows() {
    let data = vec![0.0; 512];
    let padded = dsp::zero_pad_to_power_of_two(&data);
    assert!(matches!(padded, Cow::Borrowed(_)));
}

#[test]
fn zero_pad_non_pow2() {
    let mut data = vec![0.0; 500];
    data[0] = 42.0;
    let padded = dsp::zero_pad_to_power_of_two(&data);
    assert_eq!(512, padded.len());
    assert_eq!(42.0, padded[0]);
    assert_eq!(0.0, padded[511]);
}

#[test]
fn power_spectrum_db_silence_is_floor() {
    let silence = vec![0.0; 256];
    let db = dsp::power_spectrum_db(&silence, 1.0);
    for v in &db {
        assert!((*v - (-120.0)).abs() < 1e-10);
    }
}

#[test]
#[should_panic(expected = "refLevel must be > 0")]
fn power_spectrum_db_nan_ref_level_panics() {
    let signal = vec![1.0; 256];
    let _ = dsp::power_spectrum_db(&signal, f64::NAN);
}

#[test]
#[should_panic(expected = "refLevel must be > 0")]
fn power_spectrum_db_zero_ref_level_panics() {
    let signal = vec![1.0; 256];
    let _ = dsp::power_spectrum_db(&signal, 0.0);
}

#[test]
#[should_panic(expected = "refLevel must be > 0")]
fn power_spectrum_db_negative_ref_level_panics() {
    let signal = vec![1.0; 256];
    let _ = dsp::power_spectrum_db(&signal, -1.0);
}

#[test]
fn power_spectrum_db_clamps_to_floor() {
    // Very small signal relative to ref_level should clamp to -120 dB floor
    let signal = vec![1e-10; 256]; // Very small magnitude
    let db = dsp::power_spectrum_db(&signal, 1.0);
    for v in &db {
        assert!(*v >= -120.0, "Value {v} should not be below -120 dB floor");
    }
}

#[test]
fn bytes_to_samples_mono() {
    // 16-bit big-endian: 256 -> [0x01, 0x00]
    let bytes = [0x01u8, 0x00, 0x02, 0x00];
    let samples = dsp::bytes_to_samples(&bytes, 1, 2, 2, true);
    assert!((samples[0] - 256.0).abs() < 1e-10);
    assert!((samples[1] - 512.0).abs() < 1e-10);
}

#[test]
#[should_panic]
fn bytes_to_samples_rejects_non_16_bit() {
    let bytes = vec![0u8; 256];
    let _ = dsp::bytes_to_samples(&bytes, 1, 64, 1, true);
}

#[test]
#[should_panic]
fn bytes_to_samples_rejects_too_small_buffer() {
    let bytes = vec![0u8; 4];
    let _ = dsp::bytes_to_samples(&bytes, 1, 64, 2, true);
}

#[test]
#[should_panic]
fn null_signal_panics() {
    // In Rust, a null signal cannot be passed; the empty-slice case is the analog.
    let signal: &[f64] = &[];
    let _ = dsp::magnitude_spectrum(signal);
}

#[test]
#[should_panic]
fn magnitude_spectrum_nan_input_panics() {
    let signal = vec![1.0, f64::NAN, 3.0];
    let _ = dsp::magnitude_spectrum(&signal);
}

#[test]
#[should_panic]
fn invalid_sample_rate_panics() {
    let _ = dsp::dominant_frequency(&vec![0.0; 256], -1.0);
}

#[test]
fn test_tone_detection() {
    for (test_freq, sample_rate) in [
        (440.0, 48000.0),
        (1000.0, 48000.0),
        (440.0, 44100.0),
        (1000.0, 44100.0),
        (8000.0, 48000.0),
    ] {
        let num_samples = (sample_rate * 0.1) as usize; // 100ms of audio
        let tone = sine_wave(test_freq, sample_rate, num_samples);
        let detected = dsp::dominant_frequency(&tone, sample_rate);
        assert!(
            (detected - test_freq).abs() <= 5.0,
            "Should detect test tone frequency within 5 Hz"
        );
    }
}

#[test]
fn test_tone_440hz_power_spectrum() {
    let sample_rate = 48_000.0;
    let num_samples = 4096;
    let freq = 440.0;
    let tone = sine_wave(freq, sample_rate, num_samples);

    let power = dsp::power_spectrum(&tone);
    let freqs = dsp::frequency_bins(num_samples, sample_rate);

    let mut peak_bin = 0;
    let mut peak_power = 0.0;
    for (i, &p) in power.iter().enumerate() {
        if p > peak_power {
            peak_power = p;
            peak_bin = i;
        }
    }

    let expected_freq = freqs[peak_bin];
    assert!(
        (expected_freq - freq).abs() <= 15.0,
        "Peak in power spectrum should correspond to test tone frequency"
    );
}

#[test]
fn test_tone_multiple_frequencies() {
    let frequencies = [100.0, 440.0, 1000.0, 5000.0, 10000.0];
    let sample_rate = 48_000.0;
    let num_samples = 2048;

    for &freq in &frequencies {
        let tone = sine_wave(freq, sample_rate, num_samples);
        let detected = dsp::dominant_frequency(&tone, sample_rate);
        assert!(
            (detected - freq).abs() <= 10.0,
            "Should detect {} Hz tone",
            freq
        );
    }
}

// ---- property tests ----------------------------------------------------

#[test]
fn zero_pad_to_power_of_two_always_returns_power_of_two() {
    for len in [1usize, 3, 7, 15, 100, 511, 1000, 3000] {
        let data: Vec<f64> = (0..len).map(|i| i as f64 + 1.0).collect();
        let padded = dsp::zero_pad_to_power_of_two(&data);
        let n = padded.len();
        assert!(
            n > 0 && (n & (n - 1)) == 0,
            "Length {} must be a power of 2",
            n
        );
        assert!(n >= len);
        for (i, v) in padded.iter().take(len).enumerate() {
            assert!(
                (*v - (i as f64 + 1.0)).abs() < 1e-15,
                "Original value preserved at index {}",
                i
            );
        }
        for i in len..n {
            assert!(
                (padded[i] - 0.0).abs() < 1e-15,
                "Padded zeros at index {}",
                i
            );
        }
    }
}

#[test]
fn magnitude_spectrum_length_depends_on_next_pow2() {
    for len in [3usize, 7, 15, 100, 511, 1000, 3000] {
        let signal = vec![0.0; len];
        let mag = dsp::magnitude_spectrum(&signal);
        let expected = next_pow2(len) / 2 + 1;
        assert_eq!(expected, mag.len());
    }
}

#[test]
fn power_spectrum_of_silence_is_zero_property() {
    for len in [3usize, 7, 15, 100, 511, 1000, 3000] {
        let silence = vec![0.0; len];
        let power = dsp::power_spectrum(&silence);
        for v in &power {
            assert!(v.abs() < 1e-20);
        }
    }
}

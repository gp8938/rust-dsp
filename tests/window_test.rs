//! Tests for the Hamming window.

use rust_dsp::window::WindowFunction;

const SIZE: usize = 512;

#[test]
fn window_length_matches_input() {
    let coefficients = WindowFunction::Hamming.coefficients(SIZE);
    assert_eq!(SIZE, coefficients.len());
}

#[test]
fn window_coefficients_are_finite() {
    let coefficients = WindowFunction::Hamming.coefficients(SIZE);
    for c in &coefficients {
        assert!(c.is_finite(), "Coefficient must be finite");
    }
}

#[test]
fn hamming_golden_values() {
    let w = WindowFunction::Hamming.coefficients(8);
    let expected = [
        0.0800, 0.2532, 0.6424, 0.9544, 0.9544, 0.6424, 0.2532, 0.0800,
    ];
    for (i, &e) in expected.iter().enumerate() {
        assert!((w[i] - e).abs() <= 0.01, "Hamming at index {}", i);
    }
}

#[test]
fn hamming_edge_values() {
    let w = WindowFunction::Hamming.coefficients(SIZE);
    assert!((w[0] - 0.08).abs() <= 0.01, "Hamming edge ≈ 0.08");
    assert!((w[SIZE - 1] - 0.08).abs() <= 0.01, "Hamming edge ≈ 0.08");
}

#[test]
fn hamming_center() {
    let w = WindowFunction::Hamming.coefficients(SIZE);
    assert!(w[SIZE / 2] > 0.95, "Hamming centre should be near 1.0");
}

#[test]
fn window_is_symmetric() {
    let w = WindowFunction::Hamming.coefficients(SIZE);
    for i in 0..SIZE / 2 {
        assert!(
            (w[i] - w[SIZE - 1 - i]).abs() <= 1e-12,
            "HAMMING must be symmetric at index {}",
            i
        );
    }
}

#[test]
fn apply_modifies_in_place() {
    let mut original = vec![1.0, 1.0, 1.0, 1.0];
    WindowFunction::Hamming.apply(&mut original);
    assert!(
        (original[0] - 1.0).abs() > 0.0,
        "Edge should be reduced by Hamming"
    );
    assert!(original[0] < 1.0, "Edge should be reduced by Hamming");
}

#[test]
fn apply_copy_does_not_modify_original() {
    let original = vec![1.0, 1.0, 1.0, 1.0];
    let copy = WindowFunction::Hamming.apply_copy(&original);
    assert!(
        (original[0] - 1.0).abs() < 1e-15,
        "Original must not be modified"
    );
    assert!(copy[0] < 1.0, "Copy should be windowed");
}

#[test]
#[should_panic]
fn empty_array_panics() {
    let mut empty: [f64; 0] = [];
    WindowFunction::Hamming.apply(&mut empty);
}

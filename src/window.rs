//! Hamming window – good general-purpose choice for reducing spectral leakage.
//! `w(i) = 0.54 − 0.46 · cos(2π · i / (N − 1))`

/// Window function. Currently only the Hamming window is implemented.
pub enum WindowFunction {
    /// Hamming window: `w(i) = 0.54 − 0.46 · cos(2π · i / (N − 1))`.
    Hamming,
}

impl WindowFunction {
    /// Generate the full window-coefficient array of the given length.
    ///
    /// # Panics
    /// Panics with "Window length must be > 0, got {len}" if len == 0.
    pub fn coefficients(&self, len: usize) -> Vec<f64> {
        if len == 0 {
            panic!("Window length must be > 0, got {}", len);
        }
        if len == 1 {
            return vec![1.0]; // avoid 0/0; degenerate window
        }
        let denom = (len - 1) as f64;
        (0..len)
            .map(|i| match self {
                WindowFunction::Hamming => {
                    0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / denom).cos()
                }
            })
            .collect()
    }

    /// Apply this window to the given samples in place.
    ///
    /// # Panics
    /// Panics with "samples must not be empty" if samples is empty.
    pub fn apply(&self, samples: &mut [f64]) {
        if samples.is_empty() {
            panic!("samples must not be empty");
        }
        let coeffs = self.coefficients(samples.len());
        for (s, c) in samples.iter_mut().zip(coeffs) {
            *s *= c;
        }
    }

    /// Apply this window to a new copy of the given samples.
    pub fn apply_copy(&self, samples: &[f64]) -> Vec<f64> {
        let mut copy = samples.to_vec();
        self.apply(&mut copy);
        copy
    }
}

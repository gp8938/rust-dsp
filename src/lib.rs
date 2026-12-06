//! Idiomatic Rust port of gp8938/Java-DSP (`com.gpoole.dsp.signal`).
//!
//! Keep the API in the form Java gives you:
//! - `&[f64]` in, `Vec<f64>` (or `Cow`) out
//! - validation failures panic (Java threw unchecked IllegalArgumentException)
//! - stateless, no `Result` noise

pub mod dsp;
pub mod window;

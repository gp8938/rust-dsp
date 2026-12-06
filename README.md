# rust-dsp

Rust port of [gp8938/Java-DSP](https://github.com/gp8938/Java-DSP): a small DSP library plus a live microphone spectrum GUI.

- **Library (`rust_dsp`)**: magnitude/power spectrum, dB spectrum, frequency bins, dominant-frequency detection, zero-padding, 16-bit byte→sample decode, Hamming window.
- **GUI (`rust-dsp`)**: captures mic audio (cpal), runs Hamming → FFT → normalized dB spectrum, shows the dominant frequency. Controls for input device, sample rate, and FFT size.

## Build it yourself

Prereqs: [Rust toolchain](https://rustup.rs/) (`cargo`).

### Linux (Debian/Ubuntu)

Install audio/windowing dev packages (needed by `cpal`/ALSA and `eframe`/winit):

```sh
sudo apt install build-essential pkg-config libasound2-dev \
  libx11-dev libxcursor-dev libxrandr-dev libxi-dev \
  libxkbcommon-dev libwayland-dev libgl1-mesa-dev
```

### macOS / Windows

No extra system packages beyond the Rust toolchain (Xcode Command Line Tools on macOS; MSVC build tools on Windows).

### Build & run

```sh
cargo run --release --features gui
```

Build only:

```sh
cargo build --release --features gui
# binary: target/release/rust-dsp   (target/release/rust-dsp.exe on Windows)
```

> `--features gui` is required for the app (GUI/audio deps are optional). On Linux you may see harmless ALSA/JACK probe messages at startup.

### Tests

DSP tests (no GUI/audio system deps required):

```sh
cargo test --test dsp_test --test window_test
```

## CI / releases

GitHub Actions builds and tests on Linux, Windows, and macOS. Each run uploads the built binary as an artifact. Pushing a `v*` tag also publishes a GitHub Release with the binaries attached.

## License

See the upstream project for original context: [gp8938/Java-DSP](https://github.com/gp8938/Java-DSP).

#[cfg(feature = "gui")]
mod app {
    use cpal::Sample;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use eframe::egui;
    use egui_plot::{Line, Plot, PlotPoints};
    use rust_dsp::dsp;
    use rust_dsp::window::WindowFunction;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::sync_channel;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    const UI_MS: u64 = 50;
    const SMOOTH_N: usize = 5;

    #[derive(Clone)]
    struct Frame {
        spectrum: Vec<[f64; 2]>, // [freq_hz, db]
        freq: f64,
        channels: u16,
        bits: u16,
        exec_ms: f64,
        err: Option<String>,
    }

    impl Default for Frame {
        fn default() -> Self {
            Self {
                spectrum: Vec::new(),
                freq: 0.0,
                channels: 2,
                bits: 16,
                exec_ms: 0.0,
                err: None,
            }
        }
    }

    struct Audio {
        _stream: cpal::Stream,
        stop: Arc<AtomicBool>,
        processor_stop: Arc<AtomicBool>,
        processor_handle: Option<thread::JoinHandle<()>>,
        block_sender: std::sync::mpsc::SyncSender<Vec<f64>>,
    }

    pub struct App {
        devices: Vec<cpal::Device>,
        device_names: Vec<String>,
        device_idx: usize,
        sample_rate: u32,
        fft_size: usize,
        frame: Arc<Mutex<Frame>>,
        audio: Option<Audio>,
        last_ui: Instant,
        freq_hist: Vec<f64>,
        shown_freq: f64,
        status: String,
    }

    impl App {
        pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
            let host = cpal::default_host();
            let mut seen = std::collections::HashSet::new();
            let mut devices: Vec<cpal::Device> = Vec::new();
            let mut device_names: Vec<String> = Vec::new();
            if let Ok(it) = host.input_devices() {
                for d in it {
                    let name = d
                        .description()
                        .map(|x| x.name().to_string())
                        .unwrap_or_default();
                    let lname = name.to_lowercase();
                    let junk = name.is_empty()
                        || [
                            "dmix",
                            "surround",
                            "front:",
                            "rear:",
                            "center_lfe",
                            "iec958",
                            "spdif",
                            "hdmi",
                            "null",
                            "samplerate",
                            "speexrate",
                            "upmix",
                            "vdownmix",
                            "oss",
                            "lavrate",
                        ]
                        .iter()
                        .any(|k| lname.contains(k));
                    if junk || !seen.insert(name.clone()) || d.default_input_config().is_err() {
                        continue;
                    }
                    device_names.push(name);
                    devices.push(d);
                }
            }
            let default_idx = host
                .default_input_device()
                .and_then(|def| def.id().ok())
                .and_then(|id| devices.iter().position(|d| d.id().ok() == Some(id.clone())))
                .unwrap_or(0);
            Self {
                devices,
                device_names,
                device_idx: default_idx,
                sample_rate: 44_100,
                fft_size: 4096,
                frame: Arc::new(Mutex::new(Frame::default())),
                audio: None,
                last_ui: Instant::now(),
                freq_hist: Vec::new(),
                shown_freq: 0.0,
                status: String::from("Idle"),
            }
        }

        fn start(&mut self) {
            self.stop();
            let Some(device) = self.devices.get(self.device_idx).cloned() else {
                self.status = "No input device".into();
                return;
            };
            let supported = match device.supported_input_configs() {
                Ok(configs) => {
                    let target_rate = self.sample_rate;
                    let mut found_config = None;
                    for config_range in configs {
                        if config_range.min_sample_rate() <= target_rate
                            && config_range.max_sample_rate() >= target_rate
                        {
                            found_config = Some(config_range.with_sample_rate(target_rate));
                            break;
                        }
                    }
                    match found_config {
                        Some(c) => c,
                        None => {
                            self.status = format!(
                                "Sample rate {} Hz not supported by device",
                                self.sample_rate
                            );
                            return;
                        }
                    }
                }
                Err(e) => {
                    self.status = format!("No input configs: {e}");
                    return;
                }
            };
            let sample_format = supported.sample_format();
            let config = supported.config();
            let channels = config.channels;
            let rate = config.sample_rate as f64;
            let fft_size = self.fft_size;
            let stop = Arc::new(AtomicBool::new(false));
            let processor_stop = Arc::new(AtomicBool::new(false));
            let frame = self.frame.clone();

            // Channel for sending audio blocks to the processing thread.
            // Bounded to 4 blocks to limit memory and apply backpressure.
            let (block_sender, block_receiver): (
                std::sync::mpsc::SyncSender<Vec<f64>>,
                std::sync::mpsc::Receiver<Vec<f64>>,
            ) = sync_channel(4);

            // Spawn the DSP processing thread.
            let processor_stop_cb = processor_stop.clone();
            let processor_frame = frame.clone();
            let processor_handle = thread::spawn(move || {
                while !processor_stop_cb.load(Ordering::Relaxed) {
                    match block_receiver.recv() {
                        Ok(block) => {
                            if block.len() >= 2 {
                                process_block(
                                    &block,
                                    rate,
                                    channels,
                                    &processor_frame,
                                    &processor_stop_cb,
                                );
                            }
                        }
                        Err(_) => break, // Channel closed
                    }
                }
            });

            let err_fn = {
                let frame = self.frame.clone();
                move |e: cpal::Error| {
                    if let Ok(mut f) = frame.lock() {
                        f.err = Some(e.to_string());
                    }
                }
            };

            macro_rules! run {
                ($t:ty) => {{
                    let stop_cb = stop.clone();
                    let sender = block_sender.clone();
                    let mut accum: Vec<f64> = Vec::with_capacity(fft_size * 2);
                    device.build_input_stream(
                        config.clone(),
                        move |data: &[$t], _: &cpal::InputCallbackInfo| {
                            if stop_cb.load(Ordering::Relaxed) {
                                return;
                            }
                            let ch = channels as usize;
                            if ch == 0 {
                                return;
                            }
                            let mut i = 0;
                            while i + ch <= data.len() {
                                let mut sum = 0.0f64;
                                for c in 0..ch {
                                    sum += data[i + c].to_sample::<f32>() as f64;
                                }
                                accum.push(sum / ch as f64);
                                i += ch;
                            }
                            while accum.len() >= fft_size {
                                let block: Vec<f64> = accum[..fft_size].to_vec();
                                accum.drain(..fft_size);
                                // Non-blocking send; drop block if processor is backed up.
                                let _ = sender.try_send(block);
                                if stop_cb.load(Ordering::Relaxed) {
                                    break;
                                }
                            }
                        },
                        err_fn,
                        None,
                    )
                }};
            }

            let stream = match sample_format {
                cpal::SampleFormat::F32 => run!(f32),
                cpal::SampleFormat::I16 => run!(i16),
                cpal::SampleFormat::U16 => run!(u16),
                cpal::SampleFormat::I32 => run!(i32),
                cpal::SampleFormat::U32 => run!(u32),
                cpal::SampleFormat::F64 => run!(f64),
                cpal::SampleFormat::I8 => run!(i8),
                cpal::SampleFormat::U8 => run!(u8),
                other => {
                    self.status = format!("Unsupported sample format: {other:?}");
                    return;
                }
            };

            let stream = match stream {
                Ok(s) => s,
                Err(e) => {
                    processor_stop.store(true, Ordering::Relaxed);
                    drop(block_sender); // Close channel to unblock processor thread
                    let _ = processor_handle.join();
                    self.status = format!("Stream error: {e}");
                    return;
                }
            };
            if let Err(e) = stream.play() {
                processor_stop.store(true, Ordering::Relaxed);
                drop(block_sender);
                let _ = processor_handle.join();
                self.status = format!("Play error: {e}");
                return;
            }
            self.freq_hist.clear();
            self.shown_freq = 0.0;
            self.status = "Capturing".into();
            self.audio = Some(Audio {
                _stream: stream,
                stop,
                processor_stop,
                processor_handle: Some(processor_handle),
                block_sender,
            });
        }

        fn stop(&mut self) {
            if let Some(a) = self.audio.take() {
                a.stop.store(true, Ordering::Relaxed);
                a.processor_stop.store(true, Ordering::Relaxed);
                // Close the channel to unblock the processor thread
                drop(a.block_sender);
                // Wait for processor thread to finish
                if let Some(handle) = a.processor_handle {
                    let _ = handle.join();
                }
                // stream dropped here
            }
            self.status = "Stopped".into();
        }
    }

    fn process_block(
        block: &[f64],
        sample_rate: f64,
        channels: u16,
        frame: &Arc<Mutex<Frame>>,
        stop: &Arc<AtomicBool>,
    ) {
        if stop.load(Ordering::Relaxed) || block.len() < 2 {
            return;
        }
        let t0 = Instant::now();
        let mut buf = block.to_vec();
        WindowFunction::Hamming.apply(&mut buf);
        let mag = dsp::magnitude_spectrum(&buf);
        let peak = dsp::peak_bin_above_noise_floor(&mag, 3.0, 1);
        let freq = peak
            .map(|i| i as f64 * sample_rate / buf.len().next_power_of_two() as f64)
            .unwrap_or(0.0);
        let peak_mag = mag.iter().cloned().fold(0.0f64, f64::max).max(1e-12);
        let nyquist = sample_rate / 2.0;
        let n = mag.len();
        let spectrum: Vec<[f64; 2]> = mag
            .iter()
            .enumerate()
            .map(|(i, &m)| {
                let f = i as f64 * nyquist / (n.saturating_sub(1).max(1)) as f64;
                let db = if m > 0.0 {
                    20.0 * (m / peak_mag).log10()
                } else {
                    -120.0
                };
                [f, db.max(-120.0)]
            })
            .collect();
        let exec_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Ok(mut fr) = frame.lock() {
            fr.spectrum = spectrum;
            fr.freq = freq;
            fr.channels = channels;
            fr.bits = 16; // display; actual varies
            fr.exec_ms = exec_ms;
            fr.err = None; // Clear any previous error on successful processing
        }
    }

    impl eframe::App for App {
        fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
            let ctx = ui.ctx().clone();
            ctx.request_repaint_after(Duration::from_millis(UI_MS));
            let now = Instant::now();
            let mut snapshot = None;
            if now.duration_since(self.last_ui) >= Duration::from_millis(UI_MS) {
                self.last_ui = now;
                if let Ok(f) = self.frame.lock() {
                    snapshot = Some(f.clone());
                }
            }
            if let Some(f) = snapshot {
                if let Some(err) = f.err {
                    self.status = format!("Error: {err}");
                } else if self.status.starts_with("Error:") {
                    self.status = "Capturing".into();
                }
                // smooth only valid detections; hold last value on silence/noise
                if f.freq > 0.0 {
                    self.freq_hist.push(f.freq);
                    if self.freq_hist.len() > SMOOTH_N {
                        self.freq_hist.remove(0);
                    }
                    let sum: f64 = self.freq_hist.iter().sum();
                    self.shown_freq = sum / self.freq_hist.len() as f64;
                }
            }

            let (spectrum, channels, bits, exec_ms) = {
                let f = self.frame.lock().ok();
                f.map(|fr| (fr.spectrum.clone(), fr.channels, fr.bits, fr.exec_ms))
                    .unwrap_or((Vec::new(), 2, 16, 0.0))
            };

            let capturing = self.audio.is_some();

            egui::Panel::left("controls")
                .default_size(260.0)
                .show(ui, |ui| {
                    ui.heading("Audio DSP");
                    ui.add_space(8.0);
                    ui.label("Input device");
                    egui::ComboBox::from_id_salt("device")
                        .selected_text(
                            self.device_names
                                .get(self.device_idx)
                                .cloned()
                                .unwrap_or_else(|| "None".into()),
                        )
                        .show_ui(ui, |ui| {
                            for (i, name) in self.device_names.iter().enumerate() {
                                if !capturing {
                                    ui.selectable_value(&mut self.device_idx, i, name);
                                } else {
                                    ui.label(name);
                                }
                            }
                        });
                    ui.add_space(6.0);
                    ui.label("Sample rate (Hz)");
                    egui::ComboBox::from_id_salt("rate")
                        .selected_text(format!("{}", self.sample_rate))
                        .show_ui(ui, |ui| {
                            for &r in &[8000u32, 16000, 22050, 44100, 48000, 96000] {
                                if !capturing {
                                    ui.selectable_value(&mut self.sample_rate, r, format!("{r}"));
                                } else {
                                    ui.label(format!("{r}"));
                                }
                            }
                        });
                    ui.add_space(6.0);
                    ui.label("FFT size");
                    egui::ComboBox::from_id_salt("fft")
                        .selected_text(format!("{}", self.fft_size))
                        .show_ui(ui, |ui| {
                            for &n in &[512usize, 1024, 2048, 4096, 8192, 16384] {
                                if !capturing {
                                    ui.selectable_value(&mut self.fft_size, n, format!("{n}"));
                                } else {
                                    ui.label(format!("{n}"));
                                }
                            }
                        });
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let capturing = self.audio.is_some();
                        if ui
                            .add_enabled(!capturing, egui::Button::new("Start"))
                            .clicked()
                        {
                            self.start();
                        }
                        if ui
                            .add_enabled(capturing, egui::Button::new("Stop"))
                            .clicked()
                        {
                            self.stop();
                        }
                    });
                    ui.add_space(10.0);
                    ui.separator();
                    ui.label(format!("Status: {}", self.status));
                    ui.label(format!("Main frequency: {:.1} Hz", self.shown_freq));
                    ui.label(format!("Channels: {}", channels));
                    ui.label(format!("Bits/sample (display): {}", bits));
                    ui.label(format!("Exec: {:.2} ms", exec_ms));
                    ui.add_space(10.0);
                    ui.small(
                        "Hamming window → FFT → normalized dB spectrum. Peak uses noise floor.",
                    );
                });

            egui::CentralPanel::default().show(ui, |ui| {
                Plot::new("spectrum")
                    .x_axis_label("Frequency (Hz)")
                    .y_axis_label("Magnitude (dB)")
                    .include_y(0.0)
                    .include_y(-100.0)
                    .allow_scroll(false)
                    .allow_drag(false)
                    .allow_zoom(false)
                    .show(ui, |plot_ui| {
                        if !spectrum.is_empty() {
                            let pts: PlotPoints = spectrum.iter().map(|p| [p[0], p[1]]).collect();
                            plot_ui.line(Line::new("magnitude", pts));
                        }
                    });
            });
        }
    }

    pub fn run() -> eframe::Result<()> {
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default().with_inner_size([1100.0, 650.0]),
            ..Default::default()
        };
        eframe::run_native(
            "Rust DSP",
            options,
            Box::new(|cc| Ok(Box::new(App::new(cc)))),
        )
    }
}

#[cfg(feature = "gui")]
fn main() -> eframe::Result<()> {
    app::run()
}

#[cfg(not(feature = "gui"))]
fn main() {
    eprintln!("Built without the `gui` feature. Run with: cargo run --features gui");
}

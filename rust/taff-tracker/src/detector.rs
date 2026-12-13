//! Pose detectors behind one trait: a mock for tests and latency runs without
//! a GPU, and ONNX Runtime (TensorRT EP first) behind the `onnx` feature.

use anyhow::Result;
use taff_core::types::Detections;
use taff_core::yolo::Letterbox;

use crate::capture::Frame;

/// Time split of one detector call, in ns.
#[derive(Clone, Copy, Debug, Default)]
pub struct DetectTimes {
    pub inference_ns: i64,
    pub decode_ns: i64,
}

pub trait Detector {
    fn name(&self) -> String;
    /// Run on the preprocessed NCHW `input`; write source-pixel detections.
    fn detect(
        &mut self,
        input: &[f32],
        frame: &Frame,
        lb: &Letterbox,
        dets: &mut Detections,
    ) -> Result<DetectTimes>;
}

/// Emits a person where the synthetic source put one, with pixel noise and an
/// optional busy-wait standing in for GPU time.
pub struct MockDetector {
    pub infer_ns: i64,
    pub noise_px: f32,
    rng: u64,
}

impl MockDetector {
    pub fn new(infer_ns: i64, noise_px: f32) -> Self {
        Self { infer_ns, noise_px, rng: 0x9E37_79B9_7F4A_7C15 }
    }

    fn noise(&mut self) -> f32 {
        // xorshift64*, uniform in [-1, 1)
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        let v = self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (v as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

impl Detector for MockDetector {
    fn name(&self) -> String {
        format!("mock ({:.1} ms simulated inference)", self.infer_ns as f64 / 1e6)
    }

    fn detect(
        &mut self,
        _input: &[f32],
        frame: &Frame,
        _lb: &Letterbox,
        dets: &mut Detections,
    ) -> Result<DetectTimes> {
        let t0 = crate::clock::now_ns();
        while crate::clock::now_ns() - t0 < self.infer_ns {
            std::hint::spin_loop();
        }
        let t1 = crate::clock::now_ns();
        dets.clear();
        if let Some((x, y)) = frame.truth {
            let mut d = taff_core::sim::person_at(x, y);
            for k in d.keypoints.iter_mut().take(d.num_keypoints) {
                k[0] += self.noise() * self.noise_px;
                k[1] += self.noise() * self.noise_px;
            }
            dets.push(d);
        }
        let t2 = crate::clock::now_ns();
        Ok(DetectTimes { inference_ns: t1 - t0, decode_ns: t2 - t1 })
    }
}

#[cfg(feature = "onnx")]
pub use onnx::OnnxDetector;

#[cfg(feature = "onnx")]
mod onnx {
    use super::*;
    use anyhow::{bail, Context};
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::Session;
    use ort::value::TensorRef;
    use taff_core::yolo::{Decoder, Layout};

    pub struct OnnxDetector {
        session: Session,
        input_name: String,
        size: usize,
        decoder: Decoder,
        provider: String,
    }

    impl OnnxDetector {
        /// `engine_dir` holds the TensorRT engine cache (first run builds it,
        /// which takes minutes; later runs load it in seconds).
        pub fn new(
            model: &std::path::Path,
            ort_dylib: Option<&std::path::Path>,
            size: u32,
            num_keypoints: usize,
            conf: f32,
            engine_dir: &str,
            provider: &str,
        ) -> Result<Self> {
            // ONNX Runtime is loaded at run time: --ort-dylib, else ORT_DYLIB_PATH,
            // else onnxruntime.dll next to the exe / on PATH.
            let builder = match ort_dylib {
                Some(p) => ort::init_from(p).map_err(|e| anyhow::anyhow!("loading {}: {e}", p.display()))?,
                None => ort::init(),
            };
            let env = builder.with_name("taff").build()?;
            if !matches!(provider, "auto" | "tensorrt" | "cuda" | "cpu") {
                bail!("unknown provider {provider:?}, expected auto, tensorrt, cuda or cpu");
            }
            let mut eps = Vec::new();
            if provider == "tensorrt" || provider == "auto" {
                std::fs::create_dir_all(engine_dir).context("creating TensorRT cache directory")?;
                let trt = ort::ep::TensorRT::default()
                    .with_fp16(true)
                    .with_engine_cache(true)
                    .with_engine_cache_path(engine_dir)
                    .with_timing_cache(true)
                    .with_timing_cache_path(engine_dir)
                    .build();
                eps.push(if provider == "tensorrt" { trt.error_on_failure() } else { trt });
            }
            if provider == "cuda" || provider == "tensorrt" || provider == "auto" {
                let cuda = ort::ep::CUDA::default().build();
                eps.push(if provider == "cuda" { cuda.error_on_failure() } else { cuda });
            }
            let e = |e: ort::Error<_>| anyhow::anyhow!("onnx runtime: {e}");
            let mut builder = Session::builder(&env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(e)?
                .with_intra_threads(1)
                .map_err(e)?
                .with_execution_providers(eps)
                .map_err(e)
                .with_context(|| {
                    format!("registering {provider} provider, check CUDA and ONNX Runtime DLLs")
                })?;
            if matches!(provider, "cuda" | "tensorrt") {
                builder = builder.with_disable_cpu_fallback().map_err(e)?;
            }
            let session =
                builder.commit_from_file(model).with_context(|| format!("loading {}", model.display()))?;
            let input = session.inputs().first().context("model has no input")?;
            let input_name = input.name().to_string();
            let dims = input.dtype().tensor_shape().context("model input is not a tensor")?;
            let expected = [1, 3, size as i64, size as i64];
            if dims.len() != 4 || dims.iter().zip(expected).any(|(&dim, want)| dim > 0 && dim != want) {
                bail!("model input {dims:?} does not match {expected:?}, check --imgsz or models.image_size");
            }
            // Work out the output layout from its shape.
            let shape: Vec<i64> = match session.outputs()[0].dtype().tensor_shape() {
                Some(s) => s.iter().copied().collect(),
                None => bail!("model output is not a tensor"),
            };
            let k3 = (num_keypoints * 3) as i64;
            let layout = match shape.as_slice() {
                [_, c, n] if *c == 5 + k3 && *n > 0 => Layout::Raw { anchors: *n as usize },
                [_, n, c] if *c == 6 + k3 && *n > 0 => Layout::EndToEnd { rows: *n as usize },
                _ => bail!("unexpected output shape {shape:?} for {num_keypoints} keypoints (export with a fixed imgsz)"),
            };
            Ok(Self {
                session,
                input_name,
                size: size as usize,
                decoder: Decoder::new(layout, num_keypoints, conf, 0.45),
                provider: provider.to_string(),
            })
        }
    }

    impl Detector for OnnxDetector {
        fn name(&self) -> String {
            format!("onnx (provider request {}, {:?})", self.provider, self.decoder.layout)
        }

        fn detect(
            &mut self,
            input: &[f32],
            _frame: &Frame,
            lb: &Letterbox,
            dets: &mut Detections,
        ) -> Result<DetectTimes> {
            let s = self.size;
            let t0 = crate::clock::now_ns();
            let tensor = TensorRef::from_array_view(([1usize, 3, s, s], input))?;
            let outputs = self.session.run(ort::inputs![self.input_name.as_str() => tensor])?;
            let (_, out) = outputs[0].try_extract_tensor::<f32>()?;
            let t1 = crate::clock::now_ns();
            self.decoder.decode(out, lb, dets);
            let t2 = crate::clock::now_ns();
            Ok(DetectTimes { inference_ns: t1 - t0, decode_ns: t2 - t1 })
        }
    }
}

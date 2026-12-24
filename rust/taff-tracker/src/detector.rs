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
    use std::ffi::c_void;

    use anyhow::{bail, ensure, Context};
    use libloading::Library;
    use ort::environment::Environment;
    use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::{IoBinding, Session};
    use ort::value::{Tensor, TensorRef};
    use taff_core::yolo::{Decoder, Layout};

    pub struct OnnxDetector {
        /// None: an ordinary call per frame. It stands before the session because its memory on the card must be
        /// released first; the other way round the program crashed at the end.
        graph: Option<CudaGraph>,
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
            if matches!(provider, "auto" | "tensorrt") {
                match Self::open(&env, model, size, num_keypoints, conf, engine_dir, provider, true) {
                    Ok(detector) => return Ok(detector),
                    Err(e) => eprintln!("detector: ordinary calls instead of a CUDA graph: {e:#}"),
                }
            }
            Self::open(&env, model, size, num_keypoints, conf, engine_dir, provider, false)
        }

        #[allow(clippy::too_many_arguments)]
        fn open(
            env: &Environment,
            model: &std::path::Path,
            size: u32,
            num_keypoints: usize,
            conf: f32,
            engine_dir: &str,
            provider: &str,
            graph: bool,
        ) -> Result<Self> {
            let mut eps = Vec::new();
            if provider == "tensorrt" || provider == "auto" {
                std::fs::create_dir_all(engine_dir).context("creating TensorRT cache directory")?;
                let trt = ort::ep::TensorRT::default()
                    .with_fp16(true)
                    .with_engine_cache(true)
                    .with_engine_cache_path(engine_dir)
                    .with_timing_cache(true)
                    .with_timing_cache_path(engine_dir)
                    .with_cuda_graph(graph)
                    .build();
                eps.push(if provider == "tensorrt" || graph { trt.error_on_failure() } else { trt });
            }
            if provider == "cuda" || provider == "tensorrt" || provider == "auto" {
                let cuda = ort::ep::CUDA::default().build();
                eps.push(if provider == "cuda" { cuda.error_on_failure() } else { cuda });
            }
            let e = |e: ort::Error<_>| anyhow::anyhow!("onnx runtime: {e}");
            let mut builder = Session::builder(env)?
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
            let mut session =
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
            let graph = match graph {
                true => Some(CudaGraph::new(&mut session, size as usize, [1, shape[1], shape[2]])?),
                false => None,
            };
            Ok(Self {
                graph,
                session,
                input_name,
                size: size as usize,
                decoder: Decoder::new(layout, num_keypoints, conf, 0.45),
                provider: provider.to_string(),
            })
        }
    }

    /// The whole network as one prepared step for the graphics card. Windows hands the many small steps of an
    /// ordinary call over one by one when the card was idle before, and the call then takes twice as long: at 60
    /// frames per second 13 ms (p95), with the graph 7 ms. A graph reads and writes fixed places on the card, so
    /// the input is copied there and the output back.
    struct CudaGraph {
        binding: IoBinding,
        input: Tensor<f32>,
        output: Tensor<f32>,
        host_output: Vec<f32>,
        cuda: Cuda,
    }

    impl CudaGraph {
        /// Fails unless the graph gives the results of ordinary calls.
        fn new(session: &mut Session, size: usize, output_shape: [i64; 3]) -> Result<Self> {
            let card =
                MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?;
            let card = Allocator::new(session, card)?;
            let input = Tensor::<f32>::new(&card, [1, 3, size, size])?;
            let mut output = Tensor::<f32>::new(&card, output_shape)?;
            let mut binding = session.create_binding()?;
            binding.bind_input(session.inputs()[0].name(), &input)?;
            binding.bind_output(session.outputs()[0].name(), &mut output)?;
            let host_output = vec![0.0; output_shape.iter().product::<i64>() as usize];
            let mut graph = Self { binding, input, output, host_output, cuda: Cuda::load()? };

            // The first call of a session is an ordinary one, the second records the graph, later ones replay it.
            let checkerboard = |square: usize| -> Vec<f32> {
                (0..3 * size * size).map(|i| ((i / size / square + i % size / square) % 2) as f32).collect()
            };
            let pictures = [checkerboard(16), checkerboard(50)];
            let expected =
                [graph.run(session, &pictures[0])?.to_vec(), graph.run(session, &pictures[1])?.to_vec()];
            ensure!(expected[0] != expected[1], "two test pictures give the same result");
            for _ in 0..3 {
                for (picture, expected) in pictures.iter().zip(&expected) {
                    ensure!(graph.run(session, picture)? == expected, "it does not repeat its first results");
                }
            }
            Ok(graph)
        }

        fn run(&mut self, session: &mut Session, input: &[f32]) -> Result<&[f32]> {
            let cuda = &self.cuda;
            ensure!(input.len() as i64 == self.input.shape().iter().product::<i64>(), "wrong input size");
            // SAFETY: the tensors on the card are as long as the slices. The first copy can return before the card has
            // the data, and the graph does not wait for it: without the wait some results mixed two pictures.
            unsafe {
                done((cuda.copy_in)(
                    self.input.data_ptr() as u64,
                    input.as_ptr().cast(),
                    size_of_val(input),
                ))?;
                done((cuda.wait)())?;
            }
            session.run_binding(&self.binding)?;
            let output = &mut self.host_output[..];
            unsafe {
                done((cuda.wait)())?;
                done((cuda.copy_out)(
                    output.as_mut_ptr().cast(),
                    self.output.data_ptr() as u64,
                    size_of_val(output),
                ))?;
            }
            Ok(output)
        }
    }

    /// Copies between the PC and the card, straight from the graphics driver: `ort` has no function for a tensor
    /// that already exists except `copy_into`, and that one never returned here.
    struct Cuda {
        copy_in: unsafe extern "system" fn(u64, *const c_void, usize) -> i32,
        copy_out: unsafe extern "system" fn(*mut c_void, u64, usize) -> i32,
        wait: unsafe extern "system" fn() -> i32,
        _driver: Library,
    }

    impl Cuda {
        fn load() -> Result<Self> {
            // SAFETY: the signatures are those of cuda.h. ONNX Runtime uses the primary context of the card, which
            // must be the current one of the thread that copies.
            unsafe {
                let driver = Library::new(if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" })?;
                let device_get: unsafe extern "system" fn(*mut i32, i32) -> i32 =
                    *driver.get(c"cuDeviceGet")?;
                let retain: unsafe extern "system" fn(*mut *mut c_void, i32) -> i32 =
                    *driver.get(c"cuDevicePrimaryCtxRetain")?;
                let set_current: unsafe extern "system" fn(*mut c_void) -> i32 =
                    *driver.get(c"cuCtxSetCurrent")?;
                let (mut device, mut context) = (0, std::ptr::null_mut());
                done(device_get(&mut device, 0))?;
                done(retain(&mut context, device))?;
                done(set_current(context))?;
                Ok(Self {
                    copy_in: *driver.get(c"cuMemcpyHtoD_v2")?,
                    copy_out: *driver.get(c"cuMemcpyDtoH_v2")?,
                    wait: *driver.get(c"cuCtxSynchronize")?,
                    _driver: driver,
                })
            }
        }
    }

    /// The result code of a function of the graphics driver.
    fn done(code: i32) -> Result<()> {
        ensure!(code == 0, "CUDA error {code}");
        Ok(())
    }

    impl Detector for OnnxDetector {
        fn name(&self) -> String {
            let graph = if self.graph.is_some() { "CUDA graph, " } else { "" };
            format!("onnx (provider request {}, {graph}{:?})", self.provider, self.decoder.layout)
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
            let outputs;
            let out = match &mut self.graph {
                Some(graph) => graph.run(&mut self.session, input)?,
                None => {
                    let tensor = TensorRef::from_array_view(([1usize, 3, s, s], input))?;
                    outputs = self.session.run(ort::inputs![self.input_name.as_str() => tensor])?;
                    outputs[0].try_extract_tensor::<f32>()?.1
                }
            };
            let t1 = crate::clock::now_ns();
            self.decoder.decode(out, lb, dets);
            let t2 = crate::clock::now_ns();
            Ok(DetectTimes { inference_ns: t1 - t0, decode_ns: t2 - t1 })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Run it from `rust/` with the DLL folders of `rust-test.bat` on PATH:
        /// `cargo test --release -p taff-tracker --features onnx -- --ignored cuda_graph`
        /// Only an optimised build is fast enough to show a missing wait after the copy to the card.
        #[test]
        #[ignore = "needs CUDA, the ONNX Runtime DLLs, the person model and its TensorRT engine"]
        fn the_cuda_graph_gives_the_results_of_ordinary_calls() -> Result<()> {
            const SIZE: usize = 640;
            let env = ort::init_from("../target/ort-cu13/onnxruntime.dll")?.build()?;
            let model = std::path::Path::new("../../models/yolo26n-person-17pose.onnx");
            // Every row counts as a detection.
            let open = |graph| {
                OnnxDetector::open(&env, model, SIZE as u32, 17, 0.0, "../engines", "tensorrt", graph)
            };
            let (mut ordinary, mut graph) = (open(false)?, open(true)?);
            assert!(!ordinary.name().contains("CUDA graph"), "{}", ordinary.name());
            assert!(graph.name().contains("CUDA graph"), "{}", graph.name());

            // A block that moves over a gradient: a mix of two pictures gives the results of neither.
            let pictures: Vec<Vec<f32>> = (0..8)
                .map(|k| {
                    let value = |i: usize| {
                        let (y, x) = (i / SIZE % SIZE, i % SIZE);
                        if x / 80 == k && y / 160 == k % 4 {
                            0.95
                        } else {
                            ((x + 2 * y + 37 * k) % 512) as f32 / 1024.0
                        }
                    };
                    (0..3 * SIZE * SIZE).map(value).collect()
                })
                .collect();
            let (frame, lb) = (Frame::empty(), Letterbox::fit(1280, 720, SIZE as u32));
            let run = |detector: &mut OnnxDetector, k: usize| -> Result<Detections> {
                let mut dets = Detections::default();
                detector.detect(&pictures[k], &frame, &lb, &mut dets)?;
                Ok(dets)
            };
            let expected: Vec<Detections> = (0..8).map(|k| run(&mut ordinary, k)).collect::<Result<_>>()?;
            // As in the program, the detector is the last to hold the environment: releasing it must not crash.
            drop((ordinary, env));
            assert_ne!(expected[0].as_slice(), expected[1].as_slice());
            assert!(!expected[0].as_slice().is_empty());
            for call in 0..5_000 {
                let k = (call * 5 + call / 8) % 8;
                assert_eq!(
                    run(&mut graph, k)?.as_slice(),
                    expected[k].as_slice(),
                    "call {call}, picture {k}"
                );
            }
            Ok(())
        }
    }
}

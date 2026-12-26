//! Pose detectors behind one trait: a mock for tests and latency runs without
//! a GPU, and ONNX Runtime (TensorRT EP first) behind the `onnx` feature.

use anyhow::Result;
use taff_core::types::Detections;
use taff_core::yolo::Letterbox;

use crate::capture::Frame;
use crate::preprocess::Preprocessor;

/// Time split of one detector call, in ns.
#[derive(Clone, Copy, Debug, Default)]
pub struct DetectTimes {
    pub inference_ns: i64,
    pub decode_ns: i64,
}

pub trait Detector {
    fn name(&self) -> String;
    /// Convert `frame` straight into the model's input on the card, after `pre.letterbox(frame)`.
    /// `false`: the CPU has to convert it (`pre.run`).
    fn convert(&mut self, _pre: &Preprocessor, _frame: &Frame) -> bool {
        false
    }
    /// Run on the preprocessed NCHW `input` (`None`: `convert` has put it on the card); write source-pixel
    /// detections.
    fn detect(
        &mut self,
        input: Option<&[f32]>,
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
        _input: Option<&[f32]>,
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
    use std::ffi::{c_char, c_void};

    use anyhow::{bail, ensure, Context};
    use libloading::Library;
    use ort::environment::Environment;
    use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
    use ort::session::builder::GraphOptimizationLevel;
    use ort::session::{IoBinding, Session};
    use ort::value::{Tensor, TensorRef};
    use taff_core::yolo::{Decoder, Layout};

    use crate::capture::{PixelFormat, YuvMatrix, YuvRange};
    use crate::preprocess::{Tap, YuvTable};

    pub struct OnnxDetector {
        /// None: an ordinary call per frame. It stands before the session because its memory on the card must be
        /// released first; the other way round the program crashed at the end.
        graph: Option<CudaGraph>,
        session: Session,
        input_name: String,
        size: usize,
        decoder: Decoder,
        provider: String,
        rfdetr_swapped: bool,
    }

    impl OnnxDetector {
        /// `engine_dir` holds the TensorRT engine cache (first run builds it,
        /// which takes minutes; later runs load it in seconds).
        #[allow(clippy::too_many_arguments)]
        pub fn new(
            model: &std::path::Path,
            ort_dylib: Option<&std::path::Path>,
            size: u32,
            num_keypoints: usize,
            conf: f32,
            class_filter: Option<u16>,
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
                match Self::open(
                    &env,
                    model,
                    size,
                    num_keypoints,
                    conf,
                    class_filter,
                    engine_dir,
                    provider,
                    true,
                ) {
                    Ok(detector) => return Ok(detector),
                    Err(e) => eprintln!("detector: ordinary calls instead of a CUDA graph: {e:#}"),
                }
            }
            Self::open(&env, model, size, num_keypoints, conf, class_filter, engine_dir, provider, false)
        }

        #[allow(clippy::too_many_arguments)]
        fn open(
            env: &Environment,
            model: &std::path::Path,
            size: u32,
            num_keypoints: usize,
            conf: f32,
            class_filter: Option<u16>,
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
            // Work out the output layout from model output shape(s):
            //   - 1 output `[1, 5+3K, N]`      -> Raw single-class pose
            //   - 1 output `[1, 4+C, N]` (K=0) -> RawMultiClass (YOLO26/YOLOE box detection)
            //   - 1 output `[1, N, 6+3K]`      -> EndToEnd NMS-free (YOLO26/YOLOE pose or box)
            //   - 2 outputs `[1, Q, 4]` + `[1, Q, C]` -> RfDetr (Apache-2.0 RF-DETR)
            let out_shapes: Vec<Vec<i64>> = session
                .outputs()
                .iter()
                .map(|o| {
                    o.dtype()
                        .tensor_shape()
                        .map(|s| s.iter().copied().collect())
                        .context("model output is not a tensor")
                })
                .collect::<Result<_>>()?;
            ensure!(!out_shapes.is_empty(), "model has no outputs");
            let k3 = (num_keypoints * 3) as i64;
            let (layout, out_shapes_bind): (Layout, Vec<[i64; 3]>) = if num_keypoints == 0
                && out_shapes.len() >= 2
                && out_shapes[0].len() == 3
                && out_shapes[1].len() == 3
                && out_shapes[0][1] == out_shapes[1][1]
                && out_shapes[0][1] > 0
                && ((out_shapes[0][2] == 4 && out_shapes[1][2] > 0)
                    || (out_shapes[1][2] == 4 && out_shapes[0][2] > 0))
            {
                let (b_idx, l_idx) = if out_shapes[0][2] == 4 { (0, 1) } else { (1, 0) };
                let q = out_shapes[b_idx][1] as usize;
                let c = out_shapes[l_idx][2] as usize;
                (
                    Layout::RfDetr { queries: q, classes: c },
                    vec![[1, out_shapes[0][1], out_shapes[0][2]], [1, out_shapes[1][1], out_shapes[1][2]]],
                )
            } else {
                let shape = &out_shapes[0];
                let layout = match shape.as_slice() {
                    [_, c, n] if *c == 5 + k3 && *n > 0 => Layout::Raw { anchors: *n as usize },
                    [_, n, c] if *c == 6 + k3 && *n > 0 => Layout::EndToEnd { rows: *n as usize },
                    [_, c, n] if num_keypoints == 0 && *c >= 5 && *n > 0 => {
                        Layout::RawMultiClass { classes: (*c - 4) as usize, anchors: *n as usize }
                    }
                    _ => bail!(
                        "unexpected output shape {shape:?} for {num_keypoints} keypoints (export with a fixed imgsz; use --target object for box-only YOLO/YOLOE/RF-DETR models)"
                    ),
                };
                (layout, vec![[1, shape[1], shape[2]]])
            };
            let rfdetr_swapped = matches!(layout, Layout::RfDetr { .. }) && out_shapes[0][2] != 4;
            let graph = match graph {
                true => Some(CudaGraph::new(&mut session, size as usize, &out_shapes_bind)?),
                false => None,
            };
            Ok(Self {
                graph,
                session,
                input_name,
                size: size as usize,
                decoder: Decoder::new(layout, num_keypoints, conf, 0.45).with_class_filter(class_filter),
                provider: provider.to_string(),
                rfdetr_swapped,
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
        outputs: Vec<Tensor<f32>>,
        host_outputs: Vec<Vec<f32>>,
        cuda: Cuda,
        /// Writes `input` from the raw frame. None: the CPU converts the frames.
        converter: Option<CardConverter>,
    }

    impl CudaGraph {
        /// Fails unless the graph gives the results of ordinary calls.
        fn new(session: &mut Session, size: usize, output_shapes: &[[i64; 3]]) -> Result<Self> {
            let card =
                MemoryInfo::new(AllocationDevice::CUDA, 0, AllocatorType::Device, MemoryType::Default)?;
            let card = Allocator::new(session, card)?;
            let input = Tensor::<f32>::new(&card, [1, 3, size, size])?;
            let mut outputs = Vec::with_capacity(output_shapes.len());
            let mut host_outputs = Vec::with_capacity(output_shapes.len());
            let mut binding = session.create_binding()?;
            binding.bind_input(session.inputs()[0].name(), &input)?;
            for (idx, &shape) in output_shapes.iter().enumerate() {
                let mut t = Tensor::<f32>::new(&card, shape)?;
                binding.bind_output(session.outputs()[idx].name(), &mut t)?;
                host_outputs.push(vec![0.0; shape.iter().product::<i64>() as usize]);
                outputs.push(t);
            }
            let mut graph =
                Self { binding, input, outputs, host_outputs, cuda: Cuda::load()?, converter: None };

            // The first call of a session is an ordinary one, the second records the graph, later ones replay it.
            let checkerboard = |square: usize| -> Vec<f32> {
                (0..3 * size * size).map(|i| ((i / size / square + i % size / square) % 2) as f32).collect()
            };
            let pictures = [checkerboard(16), checkerboard(50)];
            let expected = [
                graph.run(session, Some(&pictures[0]))?[0].clone(),
                graph.run(session, Some(&pictures[1]))?[0].clone(),
            ];
            ensure!(expected[0] != expected[1], "two test pictures give the same result");
            for _ in 0..3 {
                for (picture, expected) in pictures.iter().zip(&expected) {
                    ensure!(
                        graph.run(session, Some(picture))?[0] == *expected,
                        "it does not repeat its first results"
                    );
                }
            }
            // Last, as its own check writes the input tensor too.
            graph.converter = CardConverter::checked(size as u32, graph.input.data_ptr() as u64)
                .inspect_err(|e| eprintln!("detector: the CPU converts the frames: {e:#}"))
                .ok();
            Ok(graph)
        }

        /// `None`: the converter has written the input on the card and waited for it.
        fn run(&mut self, session: &mut Session, input: Option<&[f32]>) -> Result<&[Vec<f32>]> {
            let cuda = &self.cuda;
            if let Some(input) = input {
                ensure!(input.len() as i64 == self.input.shape().iter().product::<i64>(), "wrong input size");
                // SAFETY: the tensor on the card is as long as the slice. The copy can return before the card has
                // the data, and the graph does not wait for it: without the wait some results mixed two pictures.
                unsafe {
                    done((cuda.copy_in)(
                        self.input.data_ptr() as u64,
                        input.as_ptr().cast(),
                        size_of_val(input),
                    ))?;
                    done((cuda.wait)())?;
                }
            }
            session.run_binding(&self.binding)?;
            // SAFETY: each device tensor is as long as its host buffer.
            unsafe {
                done((cuda.wait)())?;
                for (host, dev) in self.host_outputs.iter_mut().zip(&self.outputs) {
                    done((cuda.copy_out)(
                        host.as_mut_ptr().cast(),
                        dev.data_ptr() as u64,
                        size_of_val(&host[..]),
                    ))?;
                }
            }
            Ok(&self.host_outputs)
        }
    }

    /// `letterbox.cu`, compiled. The driver loads it without the CUDA toolkit and wants a NUL at the end.
    const LETTERBOX_PTX: &str = concat!(include_str!("letterbox.ptx"), "\0");

    /// `Job` of `letterbox.cu`.
    #[repr(C)]
    struct Job {
        size: u32,
        x0: u32,
        y0: u32,
        nw: u32,
        nh: u32,
        w: u32,
        h: u32,
        format: u32,
    }

    /// `Preprocessor::run` on the card: the raw frame goes up and the kernel writes the model input there.
    struct CardConverter {
        cuda: Cuda,
        size: u32,
        /// The model input on the card, 3 x `size` x `size` f32. Not owned.
        input: u64,
        module: *mut c_void,
        kernel: *mut c_void,
        // Card memory of the converter, 0: none. The frame buffer grows with the frames.
        frame: u64,
        frame_len: usize,
        cols: u64,
        rows: u64,
        yuv: u64,
        /// The frame size and the colours of the tables on the card.
        taps_of: (u32, u32),
        yuv_of: Option<(YuvMatrix, YuvRange)>,
    }

    impl CardConverter {
        fn new(size: u32, input: u64) -> Result<Self> {
            let mut card = Self {
                cuda: Cuda::load()?,
                size,
                input,
                module: std::ptr::null_mut(),
                kernel: std::ptr::null_mut(),
                frame: 0,
                frame_len: 0,
                cols: 0,
                rows: 0,
                yuv: 0,
                taps_of: (0, 0),
                yuv_of: None,
            };
            // SAFETY: the image and the name end with a NUL.
            unsafe {
                done((card.cuda.load_module)(&mut card.module, LETTERBOX_PTX.as_ptr().cast()))?;
                done((card.cuda.get_function)(&mut card.kernel, card.module, c"letterbox".as_ptr()))?;
            }
            // A picture is at most `size` wide and high.
            let taps = size as usize * size_of::<Tap>();
            card.cols = card.cuda.alloc(taps)?;
            card.rows = card.cuda.alloc(taps)?;
            card.yuv = card.cuda.alloc(size_of::<YuvTable>())?;
            Ok(card)
        }

        /// Fails unless a frame comes out as `Preprocessor::run` makes it: a driver that compiles the kernel to
        /// something else must not be used.
        fn checked(size: u32, input: u64) -> Result<Self> {
            let mut card = Self::new(size, input)?;
            // Resampled with uneven weights, bytes of every kind.
            let mut frame = Frame::empty();
            (frame.width, frame.height, frame.format) = (854, 480, PixelFormat::I420);
            frame.data =
                (0..854 * 480 * 3 / 2).map(|i: u32| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
            let mut cpu = Preprocessor::new(size);
            cpu.run(&frame);
            ensure!(card.convert(&cpu, &frame)?, "the test frame was refused");
            let mut result = vec![0.0f32; cpu.input.len()];
            // SAFETY: the input on the card is as long as the CPU's.
            unsafe {
                done((card.cuda.copy_out)(result.as_mut_ptr().cast(), input, size_of_val(&result[..])))?;
            }
            ensure!(
                result.iter().zip(&cpu.input).all(|(a, b)| a.to_bits() == b.to_bits()),
                "the card's result differs from the CPU's"
            );
            Ok(card)
        }

        /// `false`, with nothing done: not a frame for the card, or not for this model size.
        fn convert(&mut self, pre: &Preprocessor, frame: &Frame) -> Result<bool> {
            let Some(job) = pre.card_job(frame).filter(|job| job.size == self.size) else {
                return Ok(false);
            };
            let len = frame.data.len();
            if len > self.frame_len {
                self.cuda.free(self.frame);
                (self.frame, self.frame_len) = (0, 0);
                self.frame = self.cuda.alloc(len)?;
                self.frame_len = len;
            }
            self.cuda.upload(self.frame, &frame.data)?;
            if self.taps_of != (frame.width, frame.height) {
                self.taps_of = (0, 0);
                self.cuda.upload(self.cols, job.cols)?;
                self.cuda.upload(self.rows, job.rows)?;
                self.taps_of = (frame.width, frame.height);
            }
            if self.yuv_of != Some((frame.matrix, frame.range)) {
                self.yuv_of = None;
                self.cuda.upload(self.yuv, std::slice::from_ref(job.yuv))?;
                self.yuv_of = Some((frame.matrix, frame.range));
            }

            let mut kernel_job = Job {
                size: self.size,
                x0: job.x0,
                y0: job.y0,
                nw: job.cols.len() as u32,
                nh: job.rows.len() as u32,
                w: frame.width,
                h: frame.height,
                format: match frame.format {
                    PixelFormat::Rgb8 => 0,
                    PixelFormat::I420 => 1,
                    PixelFormat::Nv12 => 2,
                    PixelFormat::Nv21 => 3,
                },
            };
            let mut memory = [self.frame, self.input, self.cols, self.rows, self.yuv];
            // The kernel's parameters, in its order: the address of each.
            let mut params = [std::ptr::from_mut(&mut kernel_job).cast::<c_void>(); 6];
            for (param, address) in params.iter_mut().zip(&mut memory) {
                *param = std::ptr::from_mut(address).cast();
            }
            // SAFETY: `params` are those of `letterbox`. It reads the frame only where the taps point, and `card_job`
            // vouches that the data is one whole frame of the size the taps were made for. It writes 3 x size x size
            // values, the length of the input.
            unsafe {
                done((self.cuda.launch)(
                    self.kernel,
                    self.size.div_ceil(32), // blocks of 32 x 8
                    self.size.div_ceil(8),
                    1,
                    32,
                    8,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ))?;
                done((self.cuda.wait)())?;
            }
            Ok(true)
        }
    }

    /// `false`: the CPU has to convert the frame. After an error it converts all later ones too: a card that is
    /// full must not end the tracking.
    fn convert_if_possible(converter: &mut Option<CardConverter>, pre: &Preprocessor, frame: &Frame) -> bool {
        let Some(card) = converter else { return false };
        card.convert(pre, frame).unwrap_or_else(|e| {
            eprintln!("detector: the CPU converts the frames from now on: {e:#}");
            *converter = None;
            false
        })
    }

    impl Drop for CardConverter {
        fn drop(&mut self) {
            for memory in [self.frame, self.cols, self.rows, self.yuv] {
                self.cuda.free(memory);
            }
            if !self.module.is_null() {
                // SAFETY: loaded by `new`, and no launch is left running.
                unsafe { (self.cuda.unload_module)(self.module) };
            }
        }
    }

    /// Copies between the PC and the card, straight from the graphics driver: `ort` has no function for a tensor
    /// that already exists except `copy_into`, and that one never returned here. The rest runs `letterbox.cu`.
    struct Cuda {
        copy_in: unsafe extern "system" fn(u64, *const c_void, usize) -> i32,
        copy_out: unsafe extern "system" fn(*mut c_void, u64, usize) -> i32,
        wait: unsafe extern "system" fn() -> i32,
        mem_alloc: unsafe extern "system" fn(*mut u64, usize) -> i32,
        mem_free: unsafe extern "system" fn(u64) -> i32,
        load_module: unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> i32,
        get_function: unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32,
        unload_module: unsafe extern "system" fn(*mut c_void) -> i32,
        #[allow(clippy::type_complexity)]
        launch: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> i32,
        _driver: Library,
    }

    impl Cuda {
        fn load() -> Result<Self> {
            // SAFETY: the signatures are those of cuda.h. ONNX Runtime uses the primary context of the card, which
            // must be the current one of the thread that copies.
            unsafe {
                let driver = Library::new(if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" })?;
                // ONNX Runtime has done it already, the card test has not.
                let init: unsafe extern "system" fn(u32) -> i32 = *driver.get(c"cuInit")?;
                done(init(0))?;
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
                    mem_alloc: *driver.get(c"cuMemAlloc_v2")?,
                    mem_free: *driver.get(c"cuMemFree_v2")?,
                    load_module: *driver.get(c"cuModuleLoadData")?,
                    get_function: *driver.get(c"cuModuleGetFunction")?,
                    unload_module: *driver.get(c"cuModuleUnload")?,
                    launch: *driver.get(c"cuLaunchKernel")?,
                    _driver: driver,
                })
            }
        }

        /// Into memory of `alloc` that has room for `from`.
        fn upload<T: Copy>(&self, to: u64, from: &[T]) -> Result<()> {
            // SAFETY: the driver reads the bytes of `from`; the callers size the memory for it.
            unsafe { done((self.copy_in)(to, from.as_ptr().cast(), size_of_val(from))) }
        }

        fn alloc(&self, bytes: usize) -> Result<u64> {
            let mut memory = 0;
            // SAFETY: the driver writes the address into `memory`.
            unsafe { done((self.mem_alloc)(&mut memory, bytes))? };
            Ok(memory)
        }

        /// Of `alloc`; 0 is nothing. A failure leaves nothing to do.
        fn free(&self, memory: u64) {
            if memory != 0 {
                // SAFETY: allocated by `alloc`, and no launch is left running.
                unsafe { (self.mem_free)(memory) };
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

        fn convert(&mut self, pre: &Preprocessor, frame: &Frame) -> bool {
            self.graph.as_mut().is_some_and(|graph| convert_if_possible(&mut graph.converter, pre, frame))
        }

        fn detect(
            &mut self,
            input: Option<&[f32]>,
            _frame: &Frame,
            lb: &Letterbox,
            dets: &mut Detections,
        ) -> Result<DetectTimes> {
            let s = self.size;
            let t0 = crate::clock::now_ns();
            let outputs;
            let (out0, out1): (&[f32], Option<&[f32]>) = match &mut self.graph {
                Some(graph) => {
                    let bufs = graph.run(&mut self.session, input)?;
                    (&bufs[0], bufs.get(1).map(|v| &v[..]))
                }
                None => {
                    let input = input.context("no input: without a graph the CPU converts every frame")?;
                    let tensor = TensorRef::from_array_view(([1usize, 3, s, s], input))?;
                    outputs = self.session.run(ort::inputs![self.input_name.as_str() => tensor])?;
                    let o0 = outputs[0].try_extract_tensor::<f32>()?.1;
                    let o1 = if matches!(self.decoder.layout, Layout::RfDetr { .. }) {
                        Some(outputs[1].try_extract_tensor::<f32>()?.1)
                    } else {
                        None
                    };
                    (o0, o1)
                }
            };
            let t1 = crate::clock::now_ns();
            if matches!(self.decoder.layout, Layout::RfDetr { .. }) {
                let o1 = out1.context("RF-DETR model requires two output tensors")?;
                let (boxes, logits) = if self.rfdetr_swapped { (o1, out0) } else { (out0, o1) };
                self.decoder.decode_rfdetr(boxes, logits, s as f32, lb, dets);
            } else {
                self.decoder.decode(out0, lb, dets);
            }
            let t2 = crate::clock::now_ns();
            Ok(DetectTimes { inference_ns: t1 - t0, decode_ns: t2 - t1 })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Run it from `rust/`: `cargo test --release -p taff-tracker --features onnx -- --ignored the_card_converts`
        #[test]
        #[ignore = "needs an NVIDIA card"]
        fn the_card_converts_frames_like_the_cpu() -> Result<()> {
            use {PixelFormat::*, YuvMatrix::*, YuvRange::*};
            const SIZE: usize = 640;
            const LEN: usize = 3 * SIZE * SIZE;
            let cuda = Cuda::load()?;
            let input = cuda.alloc(LEN * size_of::<f32>())?;
            let mut card = CardConverter::new(SIZE as u32, input)?;
            let mut cpu = Preprocessor::new(SIZE as u32);
            // Not a number: a value the kernel leaves out shows.
            let poison = vec![f32::NAN; LEN];
            let mut result = vec![0.0f32; LEN];
            let mut frame = Frame::empty();
            let mut seed = 0x9E37_79B9_u32;
            // From a small frame to a big one and back, then the other sizes: scales 1 and others, both paddings.
            let sizes =
                [(480, 360), (1920, 1080), (480, 360), (1280, 720), (640, 480), (720, 1280), (640, 640)];
            for (w, h) in sizes {
                for format in [Rgb8, I420, Nv12, Nv21] {
                    for (matrix, range) in [(Bt601, Limited), (Bt601, Full), (Bt709, Limited), (Bt709, Full)]
                    {
                        (frame.width, frame.height, frame.format) = (w, h, format);
                        (frame.matrix, frame.range) = (matrix, range);
                        let pixels = (w * h) as usize;
                        let bytes = if format == Rgb8 { pixels * 3 } else { pixels * 3 / 2 };
                        frame.data.resize(bytes, 0);
                        for byte in &mut frame.data {
                            seed ^= seed << 13;
                            seed ^= seed >> 17;
                            seed ^= seed << 5;
                            *byte = (seed >> 24) as u8;
                        }
                        let case = format!("{w}x{h} {format:?} {matrix:?} {range:?}");
                        // SAFETY: the memory on the card is as long as the slices.
                        unsafe {
                            done((cuda.copy_in)(input, poison.as_ptr().cast(), size_of_val(&poison[..])))?
                        };
                        cpu.letterbox(&frame);
                        assert!(card.convert(&cpu, &frame)?, "{case}: refused");
                        unsafe {
                            done((cuda.copy_out)(
                                result.as_mut_ptr().cast(),
                                input,
                                size_of_val(&result[..]),
                            ))?;
                        }
                        cpu.run(&frame);
                        let differ =
                            result.iter().zip(&cpu.input).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        assert_eq!(differ, 0, "{case}: values that differ from the CPU's");
                    }
                }
            }
            // A frame that is short is left to the CPU.
            let last = frame.data.pop().unwrap();
            assert!(!card.convert(&cpu, &frame)?);
            // So is every frame after an error, here a card without room for a bigger frame.
            unsafe extern "system" fn full(_: *mut u64, _: usize) -> i32 {
                2
            }
            frame.data.push(last);
            let mut failing = CardConverter::new(SIZE as u32, input)?;
            failing.cuda.mem_alloc = full;
            assert!(failing.convert(&cpu, &frame).is_err());
            let mut converter = Some(failing);
            assert!(!convert_if_possible(&mut converter, &cpu, &frame));
            assert!(converter.is_none());
            assert!(!convert_if_possible(&mut converter, &cpu, &frame));
            // The check the program makes when it starts.
            drop(CardConverter::checked(SIZE as u32, input)?);
            drop(card);
            cuda.free(input);
            Ok(())
        }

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
                OnnxDetector::open(&env, model, SIZE as u32, 17, 0.0, None, "../engines", "tensorrt", graph)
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
                detector.detect(Some(&pictures[k]), &frame, &lb, &mut dets)?;
                Ok(dets)
            };
            let expected: Vec<Detections> = (0..8).map(|k| run(&mut ordinary, k)).collect::<Result<_>>()?;

            // The same for frames: converted on the card, they give the results of the CPU's conversion.
            let mut pre = Preprocessor::new(SIZE as u32);
            let frames: Vec<Frame> = (0..8)
                .map(|k: usize| {
                    let mut frame = Frame::empty();
                    (frame.width, frame.height, frame.format) = (1280, 720, PixelFormat::I420);
                    let luma = |i: usize| {
                        let (y, x) = (i / 1280, i % 1280);
                        if x / 160 == k && y / 180 == k % 4 {
                            235
                        } else {
                            ((x + 2 * y + 37 * k) % 128) as u8 + 16
                        }
                    };
                    frame.data = (0..1280 * 720).map(luma).collect();
                    frame.data.extend((0..1280 * 720 / 2).map(|i| ((i / 640 + 29 * k) % 200) as u8 + 28));
                    frame
                })
                .collect();
            let mut expected_of_frames = Vec::new();
            for frame in &frames {
                let (lb, mut dets) = (pre.run(frame), Detections::default());
                ordinary.detect(Some(&pre.input), frame, &lb, &mut dets)?;
                expected_of_frames.push(dets);
            }
            assert_ne!(expected_of_frames[0].as_slice(), expected_of_frames[1].as_slice());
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
            for call in 0..2_000 {
                let k = (call * 5 + call / 8) % 8;
                let (lb, mut dets) = (pre.letterbox(&frames[k]), Detections::default());
                assert!(graph.convert(&pre, &frames[k]), "call {call}: not converted on the card");
                graph.detect(None, &frames[k], &lb, &mut dets)?;
                assert_eq!(dets.as_slice(), expected_of_frames[k].as_slice(), "call {call}, frame {k}");
            }
            Ok(())
        }
    }
}

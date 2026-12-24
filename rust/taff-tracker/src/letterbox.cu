// Letterbox + colour conversion of one frame into the model's planar f32 input, on the card.
// The integer steps are those of preprocess.rs, so the result is the same bit for bit.
/*
The driver loads letterbox.ptx, this file compiled, without the CUDA toolkit. After a change, regenerate it: run this in
src/ with NVRTC set to the full path of an nvrtc64_*.dll (PyTorch has one in torch/lib), using a 64-bit Python.

python - "$NVRTC" <<'EOF'
import ctypes as c, os, sys
os.environ["PATH"] = os.path.dirname(sys.argv[1]) + os.pathsep + os.environ["PATH"]  # for nvrtc-builtins
rtc, prog, n = c.CDLL(sys.argv[1]), c.c_void_p(), c.c_size_t()
def ok(code): assert code == 0, code
ok(rtc.nvrtcCreateProgram(c.byref(prog), open("letterbox.cu", "rb").read(), b"letterbox.cu", 0, None, None))
ok(rtc.nvrtcCompileProgram(prog, 1, (c.c_char_p * 1)(b"--gpu-architecture=compute_75")))
ok(rtc.nvrtcGetPTXSize(prog, c.byref(n)))
ptx = c.create_string_buffer(n.value)
ok(rtc.nvrtcGetPTX(prog, ptx))
open("letterbox.ptx", "wb").write(ptx.value)
EOF
*/
struct Tap { unsigned i0, i1, w1, chroma; };
struct Job {
    unsigned size, x0, y0, nw, nh, w, h, format; // format: 0 RGB8, 1 I420, 2 NV12, 3 NV21
};
static __forceinline__ __device__ float unit(int v) {
    v = (v + 512) >> 10;
    return (float)(v < 0 ? 0 : v > 255 ? 255 : v) / 255.0f;
}
extern "C" __global__ void letterbox(const unsigned char* __restrict__ src, float* __restrict__ dst,
        const Tap* __restrict__ cols, const Tap* __restrict__ rows, const int* __restrict__ yuv, Job j) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= j.size || y >= j.size) return;
    size_t plane = (size_t)j.size * j.size, at = (size_t)y * j.size + x;
    float r = 114.0f / 255.0f, g = r, b = r;
    unsigned cx = x - j.x0, cy = y - j.y0; // wraps to a huge number left of and above the picture
    if (cx < j.nw && cy < j.nh) {
        Tap c = cols[cx], t = rows[cy];
        unsigned wx1 = c.w1, wx0 = 256 - wx1, wy1 = t.w1, wy0 = 256 - wy1;
        size_t w = j.w, h = j.h;
        unsigned n = j.format == 0 ? 3 : 1;
        const unsigned char *r0 = src + t.i0 * w * n, *r1 = src + t.i1 * w * n;
        int px[3];
        for (unsigned k = 0; k < n; k++) {
            unsigned top = r0[c.i0 * n + k] * wx0 + r0[c.i1 * n + k] * wx1;
            unsigned bot = r1[c.i0 * n + k] * wx0 + r1[c.i1 * n + k] * wx1;
            px[k] = (top * wy0 + bot * wy1 + 32768) >> 16;
        }
        if (n == 3) {
            r = px[0] / 255.0f; g = px[1] / 255.0f; b = px[2] / 255.0f;
        } else {
            const unsigned char* chroma = src + w * h;
            size_t cw = w / 2; unsigned u, v;
            if (j.format == 1) {
                u = chroma[t.chroma * cw + c.chroma]; v = chroma[cw * (h / 2) + t.chroma * cw + c.chroma];
            } else {
                unsigned first = chroma[t.chroma * w + c.chroma * 2], second = chroma[t.chroma * w + c.chroma * 2 + 1];
                u = j.format == 2 ? first : second; v = j.format == 2 ? second : first;
            }
            int yl = yuv[px[0]]; // y, rv, gu, gv, bu: 256 values each
            r = unit(yl + yuv[256 + v]); g = unit(yl - yuv[512 + u] - yuv[768 + v]); b = unit(yl + yuv[1024 + u]);
        }
    }
    dst[at] = r; dst[plane + at] = g; dst[2 * plane + at] = b;
}

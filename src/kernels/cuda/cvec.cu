// src/kernels/cuda/cvec.cu - see include/basalt/kernels/cvec.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/cvec.hpp"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 20;   // n_embd up to 5120, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        basalt::core::device_copy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (t.dir != nullptr) cudaFree(t.dir);
        if (t.s != nullptr) cudaFree(t.s);
        if (t.on != nullptr) cudaFree(t.on);
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

// one block per (token, stream): the pending write, then h . v over the stream, then the update.  The tokens ride the
// grid's x, whose limit is 2^31 - 1: grid y stops at 65535, a prompt chunk of 65536 rows and more.
__global__ void cvec_kernel(float* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    float* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = r[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            r[d] = xv;
        }
    }
}

// One token per block. Both inner products read the original output before either update.
template<class T>
__global__ void writer_projection(T* output, const float* basis, const int* enabled, float strength, int width) {
    if (*enabled == 0) return;
    T* y = output + (size_t)blockIdx.x * width;
    float d0 = 0.0f, d1 = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        d0 = fmaf((float) y[i], basis[2*i], d0);
        d1 = fmaf((float) y[i], basis[2*i+1], d1);
    }
    __shared__ float sums[2][THREADS];
    sums[0][threadIdx.x] = d0; sums[1][threadIdx.x] = d1;
    __syncthreads();
    for (int n = THREADS / 2; n > 0; n /= 2) {
        if (threadIdx.x < n) {
            sums[0][threadIdx.x] += sums[0][threadIdx.x+n];
            sums[1][threadIdx.x] += sums[1][threadIdx.x+n];
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        y[i] = (T) ((float) y[i] - strength * (sums[0][0]*basis[2*i] + sums[1][0]*basis[2*i+1]));
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd * (mode == 2 ? 2 : 1)) { err = "control vector: bad table sizes"; return false; }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_cvec = Cvec{};
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = mode != 2;
    if (!upload_here(err)) {
        g_dir_host.clear();
        g_s_host.clear();
        g_on_host = false;
        return false;
    }
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    g_cvec.identity = cvec_identity(dir, s, mode, first, last, n_embd, hc);
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        basalt::core::device_copy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

template<class T>
static void project_writer(T* output, int64_t layer, int64_t tokens, void* stream) {
    if (g_cvec.mode != 2 || layer < g_cvec.first || layer > g_cvec.last || tokens <= 0) return;
    const DevTables& tab = g_dev[cur_device()];
    if (!tab.dir) throw std::runtime_error("Qwen4 writer basis is missing on this GPU");
    const int n = (int)g_cvec.n_embd;
    writer_projection<<<(unsigned)tokens, THREADS, 0, (cudaStream_t)stream>>>(output,
        tab.dir + 2*layer*n, tab.on, g_s_host[(size_t)layer], n);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("Qwen4 writer projection launch failed");
}

void cvec_project_writer(float* output, int64_t layer, int64_t tokens, void* stream) {
    project_writer(output, layer, tokens, stream);
}

void cvec_project_writer_bf16(uint16_t* output, int64_t layer, int64_t tokens, void* stream) {
    project_writer(reinterpret_cast<__nv_bfloat16*>(output), layer, tokens, stream);
}

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream, const int* on_override) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    const dim3 grid((unsigned) T, (unsigned) g_cvec.hc);
    const int* on = on_override != nullptr ? on_override : t.on;
    cvec_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, on, g_cvec.mode, layer,
                                                            (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                            inj, inj_ld, write ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}

}  // namespace basalt::kernels

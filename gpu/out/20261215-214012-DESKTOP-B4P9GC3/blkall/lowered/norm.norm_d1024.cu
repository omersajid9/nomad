// PKIR kernel `norm` lowered for sm86 by nomad.lowering.cuda.
// Standalone RMSNorm, two passes over the normalized axis. The row statistic is fp32, `eps` is
// inside the rsqrt, and the normalized activation is rounded to f16 exactly once, at the store.
// Do not edit: change the PKIR document and lower again.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstdint>

namespace {

constexpr int BM = 64, BK = 32;  // tile
constexpr int THREADS = 32;  // placement.workers warps
constexpr int STAGES = 2;
constexpr int LDX = 40;          // row stride of the staged tile, padding kept (spec §8)
constexpr int CHUNK = 8;      // halves per 16-byte copy chunk
constexpr int CHUNKS_PER_ROW = BK / CHUNK;
constexpr float RMS_EPS = 1e-06f;    // the `elementwise add` operand, inside the rsqrt

// Declared `scratch` and realized in registers (same worker produces and consumes them, so
// they are never read across workers): sqt, Xsq, rs, H, gt, st.

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool pred) {
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int src_bytes = pred ? 16 : 0;  // 0 bytes read => the 16-byte destination is zero-filled
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(dst), "l"(gmem), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// The activation tile of one K-tile into one stage. Both passes stage through this buffer.
__device__ __forceinline__ void load_x(half* Xs_st, const half* __restrict__ X, int M, int K,
                                       int m0, int k0, int tid) {
#pragma unroll
  for (int i = 0; i < (BM * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BM * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    const bool ok = m0 + r < M && k0 + col < K;  // pad: zero
    cp_async_16(Xs_st + r * LDX + col, ok ? X + static_cast<size_t>(m0 + r) * K + k0 + col : X, ok);
  }
}

__global__ void __launch_bounds__(THREADS)
rmsnorm_kernel(const half* __restrict__ X, const half* __restrict__ G, half* __restrict__ y,
               int M, int K) {
  __shared__ __align__(128) half Xs[STAGES][BM][LDX];
  __shared__ __align__(16) half Gs[BK];
  __shared__ __align__(16) float sq[BM];
  __shared__ __align__(16) float inv[BM];

  const int tid = threadIdx.x;
  const int m0 = blockIdx.y * BM;  // grid.bm on y; grid.bn is 1, so blockIdx.x is always 0
  const int k_tiles = (K + BK - 1) / BK;

  // ---- Pass 1: the row statistic over this block's whole K extent, accumulated in fp32.
  for (int r = tid; r < BM; r += THREADS) sq[r] = 0.0f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_x(&Xs[s][0][0], X, M, K, m0, s * BK, tid);
    cp_async_commit();
  }
  for (int ks = 0; ks < k_tiles; ++ks) {
    const int s = ks % STAGES;
    const int kn = ks + STAGES - 1;
    if (kn < k_tiles) load_x(&Xs[kn % STAGES][0][0], X, M, K, m0, kn * BK, tid);
    cp_async_commit();
    cp_async_wait<STAGES - 1>();  // this thread's stage-s copies landed
    __syncthreads();  // stage s is visible to every worker
    for (int r = tid; r < BM; r += THREADS) {
      float rowsum = 0.0f;  // `reduce.init`, carried in the declared row tile
#pragma unroll
      for (int c = 0; c < BK; ++c) {
        const float v = __half2float(Xs[s][r][c]);  // the squares and their sum are fp32
        rowsum += v * v;
      }
      sq[r] = rowsum + sq[r];  // elementwise `add`: carry the row statistic across K-tiles
    }
    __syncthreads();  // activation `free`: the next prefetch may overwrite s
  }
  cp_async_wait<0>();  // drain pass 1 before pass 2 reuses a stage

  // ---- The row scale: rsqrt(mean(x^2) + eps), fp32, eps inside the rsqrt.
  for (int r = tid; r < BM; r += THREADS) {
    float ms = sq[r] / 1024.0f;
    ms = ms + RMS_EPS;
    inv[r] = rsqrtf(ms);
  }
  __syncthreads();  // row scale `full`, and the stage pass two reuses

  // ---- Pass 2: re-stage the activation and the gain, broadcast both, normalize and store.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_x(&Xs[s][0][0], X, M, K, m0, s * BK, tid);
    cp_async_commit();
  }
  for (int kt = 0; kt < k_tiles; ++kt) {
    const int s = kt % STAGES;
    const int k0 = kt * BK;
    const int kn = kt + STAGES - 1;
    if (kn < k_tiles) load_x(&Xs[kn % STAGES][0][0], X, M, K, m0, kn * BK, tid);
    cp_async_commit();
    for (int c = tid; c < BK; c += THREADS) {
      const bool ok = k0 + c < K;  // pad: zero
      Gs[c] = ok ? G[k0 + c] : __float2half(0.0f);
    }
    cp_async_wait<STAGES - 1>();  // this thread's stage-s copies landed
    __syncthreads();  // stage s is visible to every worker

    for (int i = tid; i < BM * BK; i += THREADS) {
      const int r = i / BK, c = i % BK;
      // The broadcast scale applied to the staged activation: one fp32 product, rounded to f16
      // exactly once by the store's `cast: f16`.
      const float scale = __half2float(Gs[c]) * inv[r];  // broadcast col x broadcast row
      const float h = __half2float(Xs[s][r][c]) * scale;
      if (m0 + r < M && k0 + c < K) y[static_cast<size_t>(m0 + r) * K + k0 + c] = __float2half(h);
    }
    __syncthreads();  // activation `free`: the next trip may overwrite the stage
  }
}

}  // namespace

torch::Tensor norm(torch::Tensor x, torch::Tensor g) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf, "x must be a float16 CUDA tensor");
  TORCH_CHECK(x.dim() == 2, "expected x[M, K]");
  x = x.contiguous();
  TORCH_CHECK(g.is_cuda() && g.scalar_type() == torch::kHalf,
              "g must be a float16 CUDA tensor");
  TORCH_CHECK(g.dim() == 1 && g.size(0) == x.size(1), "expected the RMSNorm gain g[K]");
  g = g.contiguous();
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 1024, "assume violated: D == 1024");
  // assume `D % H == 0`: not checkable from this entry, whose only extents are M and K
  TORCH_CHECK(M <= INT_MAX && K <= INT_MAX, "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
  auto y = torch::empty({M, K}, x.options());
  if (M == 0 || K == 0) return y;
  const dim3 grid(1u, static_cast<unsigned>((M + BM - 1) / BM));
  rmsnorm_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(g.data_ptr<at::Half>()),
      reinterpret_cast<half*>(y.data_ptr<at::Half>()), static_cast<int>(M), static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

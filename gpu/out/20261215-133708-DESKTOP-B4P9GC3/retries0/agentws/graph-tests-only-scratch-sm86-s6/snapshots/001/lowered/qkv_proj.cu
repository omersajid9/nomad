// PKIR kernel `qkv_proj` lowered for sm86 by nomad.lowering.cuda.
// Do not edit: change the PKIR document and lower again.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <climits>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int BM = 128, BN = 256, BK = 32;                  // tile
constexpr int MMA_M = 16, MMA_N = 16, MMA_K = 16;  // capabilities.tensor_core_mma
constexpr int WARPS_M = 4, WARPS_N = 8;          // placement.sm86.warp_tile
constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
constexpr int FM = WM / MMA_M, FN = WN / MMA_N;
constexpr int THREADS = WARPS_M * WARPS_N * 32;
constexpr int STAGES = 2;
constexpr int LDA = 32, LDB = 32, LDC = 16;  // buffer row strides, padding kept (spec §8)
constexpr int CHUNK = 8;                      // halves per 16-byte copy chunk
constexpr int CHUNKS_PER_ROW = BK / CHUNK;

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

// The two operand copies of one K-tile into one stage.
__device__ __forceinline__ void load_stage(half* As_st, half* Bs_st, const half* __restrict__ X,
                                           const half* __restrict__ W, int M, int N, int K,
                                           int m0, int n0, int k0, int tid) {
#pragma unroll
  for (int i = 0; i < (BM * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BM * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    const bool ok = m0 + r < M && k0 + col < K;  // pad: zero
    cp_async_16(As_st + r * LDA + col, ok ? X + static_cast<size_t>(m0 + r) * K + k0 + col : X, ok);
  }
#pragma unroll
  for (int i = 0; i < (BN * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BN * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    const bool ok = n0 + r < N && k0 + col < K;  // pad: zero
    cp_async_16(Bs_st + r * LDB + col, ok ? W + static_cast<size_t>(n0 + r) * K + k0 + col : W, ok);
  }
}

__global__ void __launch_bounds__(THREADS)
gemm_kernel(const half* __restrict__ X, const half* __restrict__ W, half* __restrict__ y,
            int M, int N, int K) {
  // The declared footprint is over the 48 KiB static limit, so shared memory is taken
  // dynamically; the host raises cudaFuncAttributeMaxDynamicSharedMemorySize to match.
  extern __shared__ __align__(16) char nomad_smem[];
  half (*As)[BM][LDA] = reinterpret_cast<half (*)[BM][LDA]>(nomad_smem);
  half (*Bs)[BN][LDB] = reinterpret_cast<half (*)[BN][LDB]>(nomad_smem + 16384);
  float (*Fs)[MMA_M][LDC] = reinterpret_cast<float (*)[MMA_M][LDC]>(nomad_smem + 49152);

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;  // grid.bm on y, grid.bn on x
  const int k_tiles = ((K + BK - 1) / BK);

  wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  // Software pipeline (spec §8): K-tiles 0 .. STAGES-2 are issued before the loop, and iteration
  // kt issues K-tile kt + STAGES - 1 into the stage that iteration kt - 1 freed.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_stage(&As[s][0][0], &Bs[s][0][0], X, W, M, N, K, m0, n0, s * BK, tid);
    cp_async_commit();
  }

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int s = kt % STAGES;
    const int kn = kt + STAGES - 1;
    if (kn < k_tiles) {
      load_stage(&As[kn % STAGES][0][0], &Bs[kn % STAGES][0][0], X, W, M, N, K, m0, n0, kn * BK,
                 tid);
    }
    cp_async_commit();
    // the matmul declares no `full` wait: none emitted

#pragma unroll
    for (int kk = 0; kk < BK; kk += MMA_K) {
      wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major> a[FM];
      wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::col_major> b[FN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(a[i], &As[s][warp_m * WM + i * MMA_M][kk], LDA);
#pragma unroll
      for (int j = 0; j < FN; ++j)
        wmma::load_matrix_sync(b[j], &Bs[s][warp_n * WN + j * MMA_N][kk], LDB);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
    // the operand copies declare no `free` wait: none emitted
  }

  // Merged epilogue (`copy {src: acc, dst: <tensor>}`): no scratch tile is
  // declared, so each warp stages one MMA fragment at a time -- the sm86 realization of a
  // register -> memory accumulator move (pkir-spec §4) -- and writes it out converted and masked.
  const int lane = tid % 32;
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      wmma::store_matrix_sync(&Fs[warp][0][0], acc[i][j], LDC, wmma::mem_row_major);
      __syncwarp();  // the fragment is in this warp's staging tile
      for (int idx = lane; idx < MMA_M * MMA_N; idx += 32) {
        const int r = warp_m * WM + i * MMA_M + idx / MMA_N;
        const int c = warp_n * WN + j * MMA_N + idx % MMA_N;
        if (m0 + r < M && n0 + c < N) y[static_cast<size_t>(m0 + r) * N + n0 + c] = __float2half(Fs[warp][idx / MMA_N][idx % MMA_N]);
      }
      __syncwarp();  // the staging tile is free for the next fragment
    }
}

}  // namespace

torch::Tensor qkv_proj(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "x and w must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && w.scalar_type() == torch::kHalf,
              "x and w must be float16");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "expected x[M,K], w[N,K]");
  x = x.contiguous();
  w = w.contiguous();
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK((K % 8) == 0, "assume violated: K % 8 == 0");
  TORCH_CHECK(M <= INT_MAX && N <= INT_MAX && K <= INT_MAX, "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "x and w must be 16-byte aligned");
  auto y = torch::empty({M, N}, x.options());
  if (M == 0 || N == 0) return y;
  C10_CUDA_CHECK(cudaFuncSetAttribute(gemm_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 81920));
  const dim3 grid(static_cast<unsigned>(((N + BN - 1) / BN)), static_cast<unsigned>(((M + BM - 1) / BM)));
  gemm_kernel<<<grid, THREADS, 81920, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(w.data_ptr<at::Half>()),
      reinterpret_cast<half*>(y.data_ptr<at::Half>()), static_cast<int>(M), static_cast<int>(N),
      static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

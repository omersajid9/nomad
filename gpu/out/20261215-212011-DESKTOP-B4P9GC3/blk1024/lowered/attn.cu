// PKIR kernel `attn` lowered for sm86 by nomad.lowering.cuda.
// Fused scaled-dot-product attention, online (streaming) softmax: the running row max, row sum and
// output are carried across the key loop and rescaled per trip.
// Do not edit: change the PKIR document and lower again.
//
// Two facts about this region that are the DOCUMENT's and that this kernel realizes faithfully:
//
//  1. `pad: zero` on the KEY axis. A staged key tile past the sequence length reads as zero, so a
//     padded key scores 0 and contributes exp(0 - m) to the softmax denominator of EVERY query
//     row. The store's `mask: true` only drops padded query ROWS, so it does not undo that. A
//     non-causal region whose tile.n does not divide the sequence length therefore needs one more
//     predicate on the score tile -- `mask: {where: "kt*tile.n + k_idx < S", value: -.inf}` -- and
//     a causal region does not, because `q_idx >= k_idx` already excludes every such key.
//  2. The attention scale. The region scores Q.K^T with whatever scale the document declares as an
//     `elementwise` step on the score tile, and with none when it declares none. The reference
//     scales by 1/sqrt(head_dim) BEFORE the softmax; the other sound spelling is the catalog's
//     `fold_attn_scale` rewrite, which scales the q rows of w_qkv upstream instead. Folding it
//     into the exponent would not be sound: softmax is invariant under a row offset, not a scale.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <climits>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int BM = 64, BN = 32, BK = 64;                    // tile: queries, keys, head dim
constexpr int MMA_M = 16, MMA_N = 16, MMA_K = 16;  // capabilities.tensor_core_mma
constexpr int WARPS_M = 2, WARPS_N = 2;          // placement.sm86.worker_tile
constexpr int WM = BM / WARPS_M;   // worker_tile.unit[0]: query rows per worker
constexpr int WK = BK / WARPS_N;   // worker_tile.unit[1]: output columns per worker
constexpr int WN = BN / WARPS_N;   // the score tile's N extent per worker, derived from the same
                                   // worker grid (PKIR declares one unit; the region has two
                                   // matmuls, and the unit tiles the carried accumulator)
constexpr int FM = WM / MMA_M, FSN = WN / MMA_N, FON = WK / MMA_N;
constexpr int THREADS = WARPS_M * WARPS_N * 32;
constexpr int STAGES = 2;
constexpr int LDQ = 72, LDK = 72, LDV = 72, LDVT = 40;  // row strides, padding kept (§8)
constexpr int LDPF = 36, LDPH = 40, LDC = 68;
constexpr int CHUNK = 8;                      // halves per 16-byte copy chunk
constexpr int CHUNKS_PER_ROW = BK / CHUNK;
constexpr float SCORE_SCALE = 0.125f;  // the declared `elementwise` score scale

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

__device__ __forceinline__ void load_q(half* dst, const half* __restrict__ src,
                                           int pitch, int row0, int S, int tid) {
#pragma unroll
  for (int i = 0; i < (BM * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BM * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    const bool ok = row0 + r < S;  // pad: zero
    cp_async_16(dst + r * LDQ + col, ok ? src + static_cast<long long>(row0 + r) * pitch + col : src, ok);
  }
}

__device__ __forceinline__ void load_k(half* dst, const half* __restrict__ src,
                                           int pitch, int row0, int S, int tid) {
#pragma unroll
  for (int i = 0; i < (BN * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BN * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    const bool ok = row0 + r < S;  // pad: zero
    cp_async_16(dst + r * LDK + col, ok ? src + static_cast<long long>(row0 + r) * pitch + col : src, ok);
  }
}

__device__ __forceinline__ void load_v(half* dst, const half* __restrict__ src,
                                           int pitch, int row0, int S, int tid) {
#pragma unroll
  for (int i = 0; i < (BN * CHUNKS_PER_ROW + THREADS - 1) / THREADS; ++i) {
    const int c = tid + i * THREADS;
    if (c >= BN * CHUNKS_PER_ROW) break;
    const int r = c / CHUNKS_PER_ROW, col = (c % CHUNKS_PER_ROW) * CHUNK;
    const bool ok = row0 + r < S;  // pad: zero
    cp_async_16(dst + r * LDV + col, ok ? src + static_cast<long long>(row0 + r) * pitch + col : src, ok);
  }
}

__global__ void __launch_bounds__(THREADS)
sdpa_kernel(const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
            half* __restrict__ O, int S, int H, int B, long long qbatch, long long qplane,
            int qpitch, long long kbatch, long long kplane, int kpitch, long long vbatch,
            long long vplane, int vpitch, long long obatch, long long oplane, int opitch) {
  // The declared footprint is over the 48 KiB static limit, so shared memory is taken
  // dynamically; the host raises cudaFuncAttributeMaxDynamicSharedMemorySize to match.
  extern __shared__ __align__(16) char nomad_smem[];
  half (*Qs)[LDQ] = reinterpret_cast<half (*)[LDQ]>(nomad_smem);
  half (*Ks)[BN][LDK] = reinterpret_cast<half (*)[BN][LDK]>(nomad_smem + 9216);
  half (*Vs)[BN][LDV] = reinterpret_cast<half (*)[BN][LDV]>(nomad_smem + 18432);
  half (*Vt)[LDVT] = reinterpret_cast<half (*)[LDVT]>(nomad_smem + 27648);
  float (*Pf)[LDPF] = reinterpret_cast<float (*)[LDPF]>(nomad_smem + 32768);
  half (*Ph)[LDPH] = reinterpret_cast<half (*)[LDPH]>(nomad_smem + 41984);
  float* rmax = reinterpret_cast<float*>(nomad_smem + 47104);
  float* mnew = reinterpret_cast<float*>(nomad_smem + 47360);
  float* dmax = reinterpret_cast<float*>(nomad_smem + 47616);
  float* alpha = reinterpret_cast<float*>(nomad_smem + 47872);
  float* rsum = reinterpret_cast<float*>(nomad_smem + 48128);
  float* mrun = reinterpret_cast<float*>(nomad_smem + 48384);
  float* lrun = reinterpret_cast<float*>(nomad_smem + 48640);
  float (*Cs)[LDC] = reinterpret_cast<float (*)[LDC]>(nomad_smem + 48896);

  const int tid = threadIdx.x;
  const int warp = tid / 32, lane = tid % 32;
  const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
  const int bm = static_cast<int>(blockIdx.y), bn = static_cast<int>(blockIdx.x);
  const int b = bn / H, h = bn % H;          // grid.bn indexes (batch, head) jointly
  const int m0 = bm * BM;                    // this block's first query row
  const int D = H * BK;                      // the model dimension, for `assume`/`where` names
  (void)B; (void)D;                          // referenced only by a predicate the document may omit
  const half* Qg = Q + b * qbatch + h * qplane;
  const half* Kg = K + b * kbatch + h * kplane;
  const half* Vg = V + b * vbatch + h * vplane;
  half* Og = O + b * obatch + h * oplane;
  const int k_tiles = ((S + BN - 1) / BN);

  // ---- body/0: the query tile, copied once -- it is loop-invariant.
  load_q(&Qs[0][0], Qg, qpitch, m0, S, tid);
  cp_async_commit();

  // ---- body/1-2: the carried row statistics (contract §10.1: the tier is the document's).
  for (int r = tid; r < BM; r += THREADS) {
    mrun[r] = -INFINITY;
    lrun[r] = 0.0f;
  }

  // ---- body/3: the carried output accumulator, fp32, one fragment array per worker.
  wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> acc[FM][FON];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FON; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  __syncthreads();  // realization fence: the carried statistics are read across worker rows

  // Software pipeline (spec §8): trips 0 .. STAGES-2 are staged before the loop, and trip kt
  // stages trip kt + STAGES - 1 into the slot that trip kt - 1 freed.
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) {
      load_k(&Ks[s][0][0], Kg, kpitch, s * BN, S, tid);
      load_v(&Vs[s][0][0], Vg, vpitch, s * BN, S, tid);
    }
    cp_async_commit();
  }

  for (int kt = 0; kt < k_tiles; ++kt) {
    const int s = kt % STAGES;
    const int kn = kt + STAGES - 1;
    if (kn < k_tiles) {
      load_k(&Ks[kn % STAGES][0][0], Kg, kpitch, kn * BN, S, tid);
      load_v(&Vs[kn % STAGES][0][0], Vg, vpitch, kn * BN, S, tid);
    }
    cp_async_commit();
    cp_async_wait<STAGES - 1>();  // this trip's staged copies landed
    __syncthreads();  // operand `full`: the query and key tiles are visible to every worker

    // ---- loop/2-3: S = Q . K^T, accumulated in fp32. Q and K are consumed as f16 straight from
    // shared memory, so neither operand is converted by this kernel at all.
    wmma::fragment<wmma::accumulator, MMA_M, MMA_N, MMA_K, float> sc[FM][FSN];
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FSN; ++j) wmma::fill_fragment(sc[i][j], 0.0f);

#pragma unroll
    for (int kk = 0; kk < BK; kk += MMA_K) {
      wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major> qa[FM];
      wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::col_major> kb[FSN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(qa[i], &Qs[warp_m * WM + i * MMA_M][kk], LDQ);
#pragma unroll
      for (int j = 0; j < FSN; ++j)
        wmma::load_matrix_sync(kb[j], &Ks[s][warp_n * WN + j * MMA_N][kk], LDK);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FSN; ++j) wmma::mma_sync(sc[i][j], qa[i], kb[j], sc[i][j]);
    }

    // The row reduction below needs the score tile row-addressable, and a WMMA accumulator
    // fragment has no public element -> (row, column) mapping, so each worker stages its own
    // fragments into the declared f32 score tile -- which the softmax steps overwrite in place.
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FSN; ++j)
        wmma::store_matrix_sync(&Pf[warp_m * WM + i * MMA_M][warp_n * WN + j * MMA_N], sc[i][j],
                                LDPF, wmma::mem_row_major);
    __syncthreads();  // realization fence: register-tier scores -> the scratch-tier score tile

    // ---- the score modifiers and loop/4-7, in one row-private pass: the thread that owns row r
    // in each of these steps is the same, so none of them needs a barrier.
    for (int r = tid; r < BM; r += THREADS) {
      float mx = -INFINITY;
      for (int c = 0; c < BN; ++c) {
        float s_ = Pf[r][c];
        s_ = s_ * SCORE_SCALE;  // elementwise: the attention scale, in fp32
        if (!(((kt * BN) + c) < S)) s_ = -INFINITY;  // mask: `value` where FALSE
        Pf[r][c] = s_;
        mx = fmaxf(mx, s_);
      }
      rmax[r] = mx;                              // reduce: rowmax(S), fp32
      mnew[r] = fmaxf(rmax[r], mrun[r]);         // elementwise max against the carried row max
      dmax[r] = mrun[r] - mnew[r];               // elementwise sub
      alpha[r] = __expf(dmax[r]);                // elementwise exp (transcendental.max_rel_error)
    }
    __syncthreads();  // realization fence: m_new and alpha are read by every worker

    // ---- loop/8-10: P = exp(S - m_new), fp32 throughout. The declared broadcast of m_new over
    // the tile is applied at the point of use, so no tile-shaped copy of the row vector is made.
    for (int i = tid; i < BM * BN; i += THREADS) {
      const int r = i / BN, c = i % BN;
      Pf[r][c] = __expf(Pf[r][c] - mnew[r]);
    }
    __syncthreads();  // realization fence: the row sum below reads a whole row

    // ---- loop/11-13: l = l * alpha + rowsum(P). The rescale of the carried row sum is a direct
    // read-modify-write by the per-row factor, never a broadcast into a tile.
    for (int r = tid; r < BM; r += THREADS) {
      float sum = 0.0f;
      for (int c = 0; c < BN; ++c) sum += Pf[r][c];
      rsum[r] = sum;                             // reduce: rowsum(P), fp32
      lrun[r] = lrun[r] * alpha[r];              // rescale: the carried row sum
      lrun[r] = rsum[r] + lrun[r];               // elementwise add
    }

    // ---- loop/14: rescale the carried OUTPUT by the same per-row factor. Its tier is the
    // accumulator role, i.e. WMMA fragments, whose element -> row mapping is not public API, so
    // each worker stages the rows it owns through the declared epilogue tile and scales them
    // there. No tile-shaped factor is materialized, and the regions are per-worker disjoint, so
    // this needs a warp fence rather than a block barrier.
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FON; ++j)
        wmma::store_matrix_sync(&Cs[warp_m * WM + i * MMA_M][warp_n * WK + j * MMA_N], acc[i][j],
                                LDC, wmma::mem_row_major);
    __syncwarp();
    for (int idx = lane; idx < WM * WK; idx += 32) {
      const int r = warp_m * WM + idx / WK, c = warp_n * WK + idx % WK;
      Cs[r][c] = Cs[r][c] * alpha[r];
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int j = 0; j < FON; ++j)
        wmma::load_matrix_sync(acc[i][j], &Cs[warp_m * WM + i * MMA_M][warp_n * WK + j * MMA_N],
                               LDC, wmma::mem_row_major);
    __syncwarp();  // the staging rows are free again

    // ---- loop/15: P rounded to f16 EXACTLY ONCE, on its way into the mma operand tile.
    __syncthreads();  // operand `free`: the previous trip's matmul is done reading Ph
    for (int i = tid; i < BM * BN; i += THREADS) {
      const int r = i / BN, c = i % BN;
      Ph[r][c] = __float2half(Pf[r][c]);
    }

    // ---- loop/16: the declared `layout transpose` of the staged value tile: Vt[d][j] = V[j][d],
    // which is what makes `acc += P . V` a `transpose_b` matmul over the key axis.
    cp_async_wait<STAGES - 1>();  // this trip's staged copies landed
    __syncthreads();  // the staged value tile is visible, and Vt is free to overwrite
    for (int i = tid; i < BN * BK; i += THREADS) {
      const int j = i / BK, d = i % BK;
      Vt[d][j] = Vs[s][j][d];
    }
    __syncthreads();  // operand `full`: Ph and Vt are published to every worker

    // ---- loop/17: acc += P . V, accumulated in fp32 into the carried accumulator.
#pragma unroll
    for (int kk = 0; kk < BN; kk += MMA_K) {
      wmma::fragment<wmma::matrix_a, MMA_M, MMA_N, MMA_K, half, wmma::row_major> pa[FM];
      wmma::fragment<wmma::matrix_b, MMA_M, MMA_N, MMA_K, half, wmma::col_major> vb[FON];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(pa[i], &Ph[warp_m * WM + i * MMA_M][kk], LDPH);
#pragma unroll
      for (int j = 0; j < FON; ++j)
        wmma::load_matrix_sync(vb[j], &Vt[warp_n * WK + j * MMA_N][kk], LDVT);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FON; ++j) wmma::mma_sync(acc[i][j], pa[i], vb[j], acc[i][j]);
    }
    __syncthreads();  // operand `free`: the next prefetch may overwrite stage s

    // ---- loop/18: the carry of the running max.
    for (int r = tid; r < BM; r += THREADS) mrun[r] = mnew[r];
  }
  __syncthreads();  // realization fence: the carried row sum is read across worker rows

  // ---- body/5-6: normalize by the carried row sum, then move the accumulator to the epilogue
  // tile. The `copy acc -> C` is the identity on values, so the division is applied to the staged
  // tile; it is an fp32 divide by the carried denominator, not a reciprocal multiply.
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FON; ++j)
      wmma::store_matrix_sync(&Cs[warp_m * WM + i * MMA_M][warp_n * WK + j * MMA_N], acc[i][j],
                              LDC, wmma::mem_row_major);
  __syncwarp();
  for (int idx = lane; idx < WM * WK; idx += 32) {
    const int r = warp_m * WM + idx / WK, c = warp_n * WK + idx % WK;
    Cs[r][c] = Cs[r][c] / lrun[r];
  }
  __syncthreads();  // epilogue `full`: every worker's fragments are in Cs

  // ---- body/7: the store, rounded to f16 exactly once.
  for (int idx = tid; idx < BM * BK; idx += THREADS) {
    const int r = idx / BK, c = idx % BK;
    if (m0 + r < S) Og[static_cast<long long>(m0 + r) * opitch + c] = __float2half(Cs[r][c]);
  }
}

}  // namespace

torch::Tensor attn(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k and v must be CUDA tensors");
  TORCH_CHECK(q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf &&
                  v.scalar_type() == torch::kHalf,
              "q, k and v must be float16");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
              "expected q, k, v as [batch, heads, seq, head_dim]");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "q, k and v must agree in shape");
  q = q.contiguous();
  k = k.contiguous();
  v = v.contiguous();
  const int64_t B = q.size(0), H = q.size(1), S = q.size(2), HD = q.size(3);
  // The region's tiles are tile.k wide along the head dimension and its slices read `0 : tile.k`,
  // so a head dimension that is not exactly BK would be silently truncated. Fail instead.
  TORCH_CHECK(HD == BK, "this kernel was lowered for head_dim == ", BK, ", got ", HD);
  const int64_t D = H * HD;
  TORCH_CHECK(D == 1024, "assume violated: D == 1024");
  TORCH_CHECK(H == 16, "assume violated: H == 16");
  TORCH_CHECK((D % H) == 0, "assume violated: D % H == 0");
  TORCH_CHECK(B <= INT_MAX && S <= INT_MAX && H <= INT_MAX, "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0,
              "q, k and v must be 16-byte aligned");
  auto o = torch::empty_like(q);
  if (B == 0 || S == 0 || H == 0) return o;
  // addr(b, h, row, col) = b * (H * S * HD) + h * (S * HD) + row * HD + col
  const int64_t plane = S * HD;
  const int64_t batch_stride = H * plane;
  const int pitch = static_cast<int>(HD);
  C10_CUDA_CHECK(cudaFuncSetAttribute(sdpa_kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize, 66304));
  const dim3 grid(static_cast<unsigned>((B * H)), static_cast<unsigned>(((S + BM - 1) / BM)));
  sdpa_kernel<<<grid, THREADS, 66304, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(k.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(v.data_ptr<at::Half>()),
      reinterpret_cast<half*>(o.data_ptr<at::Half>()), static_cast<int>(S),
      static_cast<int>(H), static_cast<int>(B), batch_stride, plane, pitch, batch_stride, plane,
      pitch, batch_stride, plane, pitch, batch_stride, plane, pitch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return o;
}

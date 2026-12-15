// PKIR kernel `split` lowered for sm86 by nomad.lowering.cuda.
// Boundary layout region, split (flattened -> b h s d).
// The re-indexing is entirely in the two slices of each `copy` pair; no element is converted or
// combined, so this region's differential tolerance is exactly zero.
// Do not edit: change the PKIR document and lower again.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include <climits>
#include <cstdint>
#include <vector>

namespace {

constexpr int BM = 64, BK = 64;  // tile.m rows of the sequence, tile.k = the head dimension
constexpr int THREADS = 32;  // placement.workers warps
constexpr int PARTS = 3;      // head tensors this region moves
constexpr int LDT = 72;          // the staged tile's row stride, padding kept (spec §8)
constexpr int CHUNK = 8;      // halves per 16-byte copy chunk (copy_engines.chunk_bytes)
constexpr int CHUNKS_PER_ROW = BK / CHUNK;

__global__ void __launch_bounds__(THREADS)
layout_kernel(const half* __restrict__ flat, half* __restrict__ t0,
              half* __restrict__ t1,
              half* __restrict__ t2,
              int B, int H, int S, int FCOLS) {
  __shared__ __align__(128) half Ts[BM][LDT];

  const int tid = threadIdx.x;
  const int bn = blockIdx.x, bm = blockIdx.y;  // grid.bn on x, grid.bm on y
  const int b = bn / H, h = bn % H;            // the (batch, head) plane the slices decode
  const int s0 = bm * BM;

  // ---- qkv part 0 -> q: `copy` /body/0 then /body/1.
  __syncthreads();  // the staged tile is `free`: the previous pair has drained it
  for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    const half* gsrc = flat + (static_cast<size_t>(b) * S + s0 + row) * FCOLS
                   + static_cast<size_t>(h) * BK + col;
    const bool ok = s0 + row < S;  // pad: zero
    *reinterpret_cast<uint4*>(&Ts[row][col]) =
        ok ? *reinterpret_cast<const uint4*>(gsrc) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();  // the staged tile is `full`: every worker's chunks have landed
  for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    half* gdst = t0 + ((static_cast<size_t>(b) * H + h) * S + s0 + row) * BK + col;
    if (s0 + row < S)  // mask: true
      *reinterpret_cast<uint4*>(gdst) = *reinterpret_cast<const uint4*>(&Ts[row][col]);
  }
  // ---- qkv part 1 -> k: `copy` /body/2 then /body/3.
  __syncthreads();  // the staged tile is `free`: the previous pair has drained it
  for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    const half* gsrc = flat + (static_cast<size_t>(b) * S + s0 + row) * FCOLS
                   + static_cast<size_t>(h + 1 * H) * BK + col;
    const bool ok = s0 + row < S;  // pad: zero
    *reinterpret_cast<uint4*>(&Ts[row][col]) =
        ok ? *reinterpret_cast<const uint4*>(gsrc) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();  // the staged tile is `full`: every worker's chunks have landed
  for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    half* gdst = t1 + ((static_cast<size_t>(b) * H + h) * S + s0 + row) * BK + col;
    if (s0 + row < S)  // mask: true
      *reinterpret_cast<uint4*>(gdst) = *reinterpret_cast<const uint4*>(&Ts[row][col]);
  }
  // ---- qkv part 2 -> v: `copy` /body/4 then /body/5.
  __syncthreads();  // the staged tile is `free`: the previous pair has drained it
  for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    const half* gsrc = flat + (static_cast<size_t>(b) * S + s0 + row) * FCOLS
                   + static_cast<size_t>(h + 2 * H) * BK + col;
    const bool ok = s0 + row < S;  // pad: zero
    *reinterpret_cast<uint4*>(&Ts[row][col]) =
        ok ? *reinterpret_cast<const uint4*>(gsrc) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();  // the staged tile is `full`: every worker's chunks have landed
  for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    half* gdst = t2 + ((static_cast<size_t>(b) * H + h) * S + s0 + row) * BK + col;
    if (s0 + row < S)  // mask: true
      *reinterpret_cast<uint4*>(gdst) = *reinterpret_cast<const uint4*>(&Ts[row][col]);
  }
}

}  // namespace

std::vector<torch::Tensor> split(torch::Tensor qkv, int64_t batch,
                                     int64_t heads) {
  TORCH_CHECK(qkv.is_cuda(), "qkv must be a CUDA tensor");
  TORCH_CHECK(qkv.scalar_type() == torch::kHalf, "qkv must be float16");
  TORCH_CHECK(qkv.dim() == 2, "expected the flattened qkv[B*S, 3*D]");
  TORCH_CHECK(batch > 0 && heads > 0, "batch and heads must be positive");
  qkv = qkv.contiguous();
  const int64_t B = batch, H = heads;
  TORCH_CHECK(qkv.size(0) % B == 0, "qkv.size(0) must be B * S");
  TORCH_CHECK(qkv.size(1) % (PARTS * H) == 0, "qkv.size(1) must be 3 * H * Dh");
  const int64_t S = qkv.size(0) / B, DH = qkv.size(1) / (PARTS * H);
  const int64_t DMODEL = qkv.size(1) / PARTS;  // the graph's D, for the assume checks
  TORCH_CHECK(DMODEL == 1024, "assume violated: D == 1024");
  TORCH_CHECK(H == 16, "assume violated: H == 16");
  TORCH_CHECK((DMODEL % H) == 0, "assume violated: D % H == 0");
  TORCH_CHECK(DH == BK,
              "this region declares the head dimension as one unlooped tile of tile.k and steps "
              "whole heads by tile.k, so it is only correct at Dh == tile.k; see "
              "nomad.lowering.cuda.split_merge");
  TORCH_CHECK(
      B <= INT_MAX && H <= INT_MAX && S <= INT_MAX && qkv.size(1) <= INT_MAX,
      "sizes exceed int32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0,
              "qkv must be 16-byte aligned");
  std::vector<torch::Tensor> out;
  out.reserve(PARTS);
  for (int p = 0; p < PARTS; ++p) out.push_back(torch::empty({B, H, S, DH}, qkv.options()));
  if (B == 0 || S == 0 || H == 0) return out;
  const dim3 grid(static_cast<unsigned>(B * H), static_cast<unsigned>((S + BM - 1) / BM));
  layout_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(qkv.data_ptr<at::Half>()),
      reinterpret_cast<half*>(out[0].data_ptr<at::Half>()),
      reinterpret_cast<half*>(out[1].data_ptr<at::Half>()),
      reinterpret_cast<half*>(out[2].data_ptr<at::Half>()),
      static_cast<int>(B), static_cast<int>(H), static_cast<int>(S),
      static_cast<int>(qkv.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

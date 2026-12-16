// PKIR kernel `merge` lowered for sm86 by nomad.lowering.cuda.
// Boundary layout region, merge (b h s d -> flattened).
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
constexpr int PARTS = 1;      // head tensors this region moves
constexpr int LDT = 72;          // the staged tile's row stride, padding kept (spec §8)
constexpr int CHUNK = 8;      // halves per 16-byte copy chunk (copy_engines.chunk_bytes)
constexpr int CHUNKS_PER_ROW = BK / CHUNK;

__global__ void __launch_bounds__(THREADS)
layout_kernel(half* __restrict__ flat, const half* __restrict__ t0,
              int B, int H, int S, int FCOLS) {
  __shared__ __align__(128) half Ts[BM][LDT];

  const int tid = threadIdx.x;
  const int bn = blockIdx.x, bm = blockIdx.y;  // grid.bn on x, grid.bm on y
  const int b = bn / H, h = bn % H;            // the (batch, head) plane the slices decode
  const int s0 = bm * BM;

  // ---- o -> o2 part 0: `copy` /body/0 then /body/1.
  __syncthreads();  // the staged tile is `free`: the previous pair has drained it
  for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    const half* gsrc = t0 + ((static_cast<size_t>(b) * H + h) * S + s0 + row) * BK + col;
    const bool ok = s0 + row < S;  // pad: zero
    *reinterpret_cast<uint4*>(&Ts[row][col]) =
        ok ? *reinterpret_cast<const uint4*>(gsrc) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();  // the staged tile is `full`: every worker's chunks have landed
  for (int i = tid; i < BM * CHUNKS_PER_ROW; i += THREADS) {
    const int row = i / CHUNKS_PER_ROW, col = (i % CHUNKS_PER_ROW) * CHUNK;
    half* gdst = flat + (static_cast<size_t>(b) * S + s0 + row) * FCOLS
                   + static_cast<size_t>(h) * BK + col;
    if (s0 + row < S)  // mask: true
      *reinterpret_cast<uint4*>(gdst) = *reinterpret_cast<const uint4*>(&Ts[row][col]);
  }
}

}  // namespace

torch::Tensor merge(torch::Tensor o) {
  TORCH_CHECK(o.is_cuda() && o.scalar_type() == torch::kHalf,
              "o must be a float16 CUDA tensor");
  TORCH_CHECK(o.dim() == 4,
              "every head tensor shares one [B, H, S, Dh] geometry");
  o = o.contiguous();
  TORCH_CHECK(reinterpret_cast<uintptr_t>(o.data_ptr()) % 16 == 0,
              "o must be 16-byte aligned");
  const int64_t B = o.size(0), H = o.size(1), S = o.size(2),
                DH = o.size(3);
  const int64_t DMODEL = H * DH;  // the graph's D, for the assume checks
  TORCH_CHECK(DMODEL == 1024, "assume violated: D == 1024");
  TORCH_CHECK(H == 16, "assume violated: H == 16");
  TORCH_CHECK((DMODEL % H) == 0, "assume violated: D % H == 0");
  TORCH_CHECK(DH == BK,
              "this region declares the head dimension as one unlooped tile of tile.k and steps "
              "whole heads by tile.k, so it is only correct at Dh == tile.k; see "
              "nomad.lowering.cuda.split_merge");
  TORCH_CHECK(
      B <= INT_MAX && H <= INT_MAX && S <= INT_MAX && PARTS * H * DH <= INT_MAX,
      "sizes exceed int32");
  auto out = torch::empty({B * S, PARTS * H * DH}, o.options());
  if (B == 0 || S == 0 || H == 0) return out;
  const dim3 grid(static_cast<unsigned>(B * H), static_cast<unsigned>((S + BM - 1) / BM));
  layout_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(o.data_ptr<at::Half>()),
      static_cast<int>(B), static_cast<int>(H), static_cast<int>(S),
      static_cast<int>(PARTS * H * DH));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

namespace {

constexpr int BM = 64, BK = 32;  // tile.m rows of the sequence, tile.k = the head dimension
constexpr int THREADS = 32;  // placement.workers warps
constexpr int PARTS = 1;      // head tensors this region moves
constexpr int LDT = 40;          // the staged tile's row stride, padding kept (spec §8)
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

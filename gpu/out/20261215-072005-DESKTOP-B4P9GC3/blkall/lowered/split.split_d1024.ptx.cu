#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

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

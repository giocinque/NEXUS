// Pattern: neighbour exchange. BUG (uninitialized read): the neighbour index
// does not wrap, so the last warp reads a shared-memory slot nobody wrote.
#include "nexus_kernel.h"
__global__ kernel(unsigned *out) {
  unsigned *s = nx_shared(unsigned);
  unsigned warp = warpIdx, lanes = nx_lanes, lane = laneIdx;
  for (volatile unsigned spin = warp * 20; spin; spin = spin - 1) { }
  unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
  s[warp * lanes + lane] = gid + 1000;
  __syncthreads();
  unsigned nw = warp + 1;                             // should be (warp + 1) % warps
  out[gid] = s[nw * lanes + lane];
}

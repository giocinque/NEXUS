// Pattern: neighbour exchange through shared memory. Warps arrive at very
// different times (warp w spins w * 20 iterations), write their slot, meet at
// the barrier, then read the same lane of the next warp. Correct.
#include "nexus_kernel.h"
__global__ kernel(unsigned *out) {
  unsigned *s = nx_shared(unsigned);
  unsigned warp = warpIdx, lanes = nx_lanes, lane = laneIdx, warps = nx_warps;
  for (volatile unsigned spin = warp * 20; spin; spin = spin - 1) { }
  unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
  s[warp * lanes + lane] = gid + 1000;
  __syncthreads();
  unsigned nw = (warp + 1) % warps;
  out[gid] = s[nw * lanes + lane];
}

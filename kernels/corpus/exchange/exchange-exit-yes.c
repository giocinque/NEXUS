// Pattern: neighbour exchange. BUG (barrier deadlock): warp 0 returns early, so
// the other warps wait at the barrier for a warp that will never arrive.
#include "nexus_kernel.h"
__global__ kernel(unsigned *out) {
  unsigned *s = nx_shared(unsigned);
  unsigned warp = warpIdx, lanes = nx_lanes, lane = laneIdx, warps = nx_warps;
  unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (warp == 0) return;                              // early exit
  s[warp * lanes + lane] = gid + 1000;
  __syncthreads();
  unsigned nw = (warp + 1) % warps;
  out[gid] = s[nw * lanes + lane];
}

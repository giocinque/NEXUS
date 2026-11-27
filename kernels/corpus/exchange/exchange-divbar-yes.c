// Pattern: neighbour exchange. BUG (barrier divergence): odd and even warps
// call __syncthreads() from different places, so they wait at different
// barriers. On hardware this hangs or misbehaves. Expected: D25 error.
#include "nexus_kernel.h"
__global__ kernel(unsigned *out) {
  unsigned *s = nx_shared(unsigned);
  unsigned warp = warpIdx, lanes = nx_lanes, lane = laneIdx, warps = nx_warps;
  unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned nw = (warp + 1) % warps;
  if (warp & 1) {
    s[warp * lanes + lane] = gid + 1000;
    __syncthreads();
    out[gid] = s[nw * lanes + lane];
  } else {
    __syncthreads();
    s[warp * lanes + lane] = gid + 2000;
    out[gid] = s[nw * lanes + lane] + 1;
  }
}

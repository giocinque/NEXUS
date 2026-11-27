// Pattern: SIMT limit. BUG (divergence): the loop runs laneIdx times, so lanes
// of one warp want different paths. NEXUS reports it (D9) instead of guessing.
#include "nexus_kernel.h"
__global__ kernel(volatile unsigned *out) {
  unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
  for (unsigned i = 0; i < laneIdx; ++i) out[gid] += 1;
}

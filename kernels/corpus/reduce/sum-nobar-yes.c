// Pattern: block reduction. BUG (race): the barrier inside the tree loop is
// missing, so a warp can read its partner's partial before it is written.
#include "nexus_kernel.h"
__global__ kernel(const unsigned *in, unsigned *out, unsigned n) {
  unsigned *s = nx_shared(unsigned);
  unsigned tid = threadIdx.x, lanes = nx_lanes, warp = warpIdx, warps = nx_warps;
  unsigned stride = blockDim.x * gridDim.x, acc = 0;
  for (unsigned i = blockIdx.x * blockDim.x + tid; i < n; i += stride) acc += in[i];
  s[tid] = acc;
  for (unsigned step = 1; step < warps; step *= 2) {
    /* __syncthreads() missing */
    if (warp % (2 * step) == 0) s[tid] += s[tid + step * lanes];
  }
  if (warp == 0) atomicAdd(out, s[tid]);
}

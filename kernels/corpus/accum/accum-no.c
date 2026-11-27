// Pattern: per-warp accumulator. Every lane adds its element into its warp's
// slot of a global array, with atomicAdd: the lanes' adds are applied one at a
// time in lane order (D23), so no add is lost. Correct.
#include "nexus_kernel.h"
__global__ kernel(const unsigned *in, unsigned *acc) {
  unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned slot = blockIdx.x * nx_warps + warpIdx;
  atomicAdd(&acc[slot], in[gid]);
}

// Pattern: per-warp accumulator, written as a plain `+=`.
// BUG: all 32 lanes of a warp execute `acc[slot] += x` in the same instruction.
// Each lane loads the same old value, adds its own x and stores the result back
// to the same word, so only one lane's add survives (highest lane wins, D10).
// Wrong under every schedule, even with a single warp: the bug comes from
// lockstep execution, not from scheduling. Detected as an intra-warp write
// conflict (D26).
#include "nexus_kernel.h"
__global__ kernel(const unsigned *in, unsigned *acc) {
  unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned slot = blockIdx.x * nx_warps + warpIdx;
  acc[slot] += in[gid];
}

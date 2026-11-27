// Pattern: 1-D stencil. BUG (race): the barrier after the write is missing, so
// the next round can read a neighbour that is still being overwritten.
#include "nexus_kernel.h"
__global__ kernel(const unsigned *in, unsigned *out, unsigned rounds) {
  unsigned *s = nx_shared(unsigned);
  unsigned tid = threadIdx.x, B = blockDim.x;
  unsigned gid = blockIdx.x * B + tid;
  s[tid] = in[gid];
  __syncthreads();
  for (unsigned r = 0; r < rounds; ++r) {
    unsigned v = s[(tid + B - 1) % B] + s[tid] + s[(tid + 1) % B];
    __syncthreads();
    s[tid] = v;
    /* __syncthreads() missing */
  }
  out[gid] = s[tid];
}

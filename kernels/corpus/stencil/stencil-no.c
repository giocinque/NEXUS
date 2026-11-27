// Pattern: 1-D 3-point stencil in shared memory, `rounds` iterations, cells of
// a block wrap around. Two barriers per round: after reading neighbours, and
// after writing. Correct.
#include "nexus_kernel.h"
__global__ kernel(const unsigned *in, unsigned *out, unsigned rounds) {
  unsigned *s = nx_shared(unsigned);
  unsigned tid = threadIdx.x, B = blockDim.x;
  unsigned gid = blockIdx.x * B + tid;
  s[tid] = in[gid];
  __syncthreads();
  for (unsigned r = 0; r < rounds; ++r) {
    unsigned v = s[(tid + B - 1) % B] + s[tid] + s[(tid + 1) % B];
    __syncthreads();                                  // everyone has read
    s[tid] = v;
    __syncthreads();                                  // everyone has written
  }
  out[gid] = s[tid];
}

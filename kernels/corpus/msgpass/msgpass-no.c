// Pattern: message passing between SMs. Block 0 writes data, synchronizes its
// warps, then sets a flag with an atomic. Block 1 spins on the flag with an
// atomic read, then reads the data. The atomic flag orders the data (D23, D26).
// Correct.
#include "nexus_kernel.h"
__global__ kernel(unsigned *data, unsigned *flag, unsigned *out) {
  unsigned tid = threadIdx.x;
  if (blockIdx.x == 0) {
    data[tid] = tid * 3 + 1;
    __syncthreads();                                  // all producer warps wrote
    atomicExch(flag, 1u);                             // publish
  } else {
    while (atomicLoad(flag) == 0) { }                 // every lane reads the same flag
    out[tid] = data[tid];
  }
}

// Pattern: histogram, 16 bins, atomic increments. Correct.
#include "nexus_kernel.h"
__global__ kernel(const unsigned *data, unsigned *hist, unsigned n) {
  unsigned stride = blockDim.x * gridDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    atomicAdd(&hist[data[i] & 15], 1u);
}

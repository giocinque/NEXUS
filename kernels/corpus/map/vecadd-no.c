// Pattern: map. C[i] = A[i] + B[i], grid-stride loop. Correct.
#include "nexus_kernel.h"
__global__ kernel(const unsigned *A, const unsigned *B, unsigned *C, unsigned n) {
  unsigned stride = blockDim.x * gridDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    C[i] = A[i] + B[i];
}

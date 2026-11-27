// Pattern: map. BUG (out of bounds): writes C[i + 1], so the last thread
// stores one element past the end of C. Expected: memory fault (D29).
#include "nexus_kernel.h"
__global__ kernel(const unsigned *A, const unsigned *B, unsigned *C, unsigned n) {
  unsigned stride = blockDim.x * gridDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    C[i + 1] = A[i] + B[i];
}

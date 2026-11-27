// Pattern: histogram. BUG (race): plain read-modify-write instead of an atomic.
// Lanes and warps (and SMs) that hit the same bin lose updates.
#include "nexus_kernel.h"
__global__ kernel(const unsigned *data, unsigned *hist, unsigned n) {
  unsigned stride = blockDim.x * gridDim.x;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    unsigned b = data[i] & 15;
    hist[b] = hist[b] + 1;
  }
}

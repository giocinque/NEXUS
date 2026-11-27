// Pattern: message passing between SMs. BUG (race): the producer sets the flag
// before writing the data, so the consumer may read stale data. Whether the
// output is wrong depends on the schedule.
#include "nexus_kernel.h"
__global__ kernel(unsigned *data, unsigned *flag, unsigned *out) {
  unsigned tid = threadIdx.x;
  if (blockIdx.x == 0) {
    atomicExch(flag, 1u);                             // published too early
    data[tid] = tid * 3 + 1;
  } else {
    while (atomicLoad(flag) == 0) { }
    out[tid] = data[tid];
  }
}

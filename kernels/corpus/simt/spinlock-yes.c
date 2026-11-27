// Pattern: SIMT limit. BUG (divergence): per-thread spinlock; lane 0 wins, 1-31
// keep spinning, so the warp diverges at the retry branch. On GPUs without
// independent thread scheduling this classic pattern hangs; NEXUS reports it
// as control divergence (D9).
#include "nexus_kernel.h"
__global__ kernel(unsigned *lock, volatile unsigned *counter) {
  while (atomicExch(lock, 1u) != 0) { }
  *counter = *counter + 1;
  atomicExch(lock, 0u);
}

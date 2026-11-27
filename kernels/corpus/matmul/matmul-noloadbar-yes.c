// Pattern: tiled matrix multiply, C = A x B (N x N), tiles of TK = 8 along k
// staged in shared memory. BUG (race): the barrier after loading the tile is
// missing, so warps can compute with tile entries other warps have not
// written yet. (Compare matmul-no.c.)
#include "nexus_kernel.h"
#define TK 8u
__global__ kernel(const unsigned *A, const unsigned *Bm, unsigned *C, unsigned N) {
  unsigned *As = nx_shared(unsigned);
  unsigned T = blockDim.x, tid = threadIdx.x;
  unsigned rows = N / gridDim.x, row0 = blockIdx.x * rows;
  unsigned *Bs = As + rows * TK;
  unsigned per = rows * N / T;                        // outputs per thread (<= 4)
  unsigned acc[4];
  for (unsigned j = 0; j < 4; ++j) acc[j] = 0;
  for (unsigned kt = 0; kt < N; kt += TK) {
    for (unsigned e = tid; e < rows * TK; e += T) As[e] = A[(row0 + e / TK) * N + kt + e % TK];
    for (unsigned e = tid; e < TK * N; e += T)    Bs[e] = Bm[(kt + e / N) * N + e % N];
    /* __syncthreads() missing: compute may read a tile before it is loaded */
    for (unsigned j = 0; j < per; ++j) {
      unsigned o = tid + j * T, r = o / N, c = o % N, sum = 0;
      for (unsigned k = 0; k < TK; ++k) sum += As[r * TK + k] * Bs[k * N + c];
      acc[j] += sum;
    }
    __syncthreads();                                  // tile consumed
  }
  for (unsigned j = 0; j < per; ++j) {
    unsigned o = tid + j * T;
    C[(row0 + o / N) * N + o % N] = acc[j];
  }
}

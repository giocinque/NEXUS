// nexus_kernel.h - the programming interface for NEXUS kernels (D30).
//
// Kernels are plain C compiled by stock clang to RV32IMA plus nx.bar. There
// is no runtime behind this header and nothing from CUDA: every name below is
// a macro that expands to one NEXUS mechanism. The identifiers are borrowed
// from the usual GPU vocabulary only so kernels read familiarly.
//
//   name                NEXUS mechanism                         decision
//   threadIdx.x         warp * lanes + lane, from ID CSRs       D7
//   blockIdx.x          SM ID (one block per SM)                D19
//   blockDim.x          warps per SM * lanes                    D7
//   gridDim.x           number of SMs                           D19
//   __syncthreads()     nx.bar, the checked barrier             D25
//   atomicAdd/Exch/...  RISC-V A extension (amoadd.w, ...)      D23
//   atomicLoad          amoor.w with 0: an atomic read          D23
//   shared memory       nx_shared(T): per-SM window 0x2000_0000 D20
#ifndef NEXUS_KERNEL_H
#define NEXUS_KERNEL_H

#define NX_CSR(n) ({ unsigned nx_v_; __asm__("csrr %0, " #n : "=r"(nx_v_)); nx_v_; })

#define laneIdx   NX_CSR(0xCC0)     /* lane within the warp            */
#define warpIdx   NX_CSR(0xCC1)     /* warp within the SM (block)      */
#define nx_lanes  NX_CSR(0xFC0)
#define nx_warps  NX_CSR(0xFC1)

typedef struct { unsigned x, y, z; } nx_dim3;
#define threadIdx ((nx_dim3){ warpIdx * nx_lanes + laneIdx, 0, 0 })
#define blockIdx  ((nx_dim3){ NX_CSR(0xCC2), 0, 0 })
#define blockDim  ((nx_dim3){ nx_warps * nx_lanes, 1, 1 })
#define gridDim   ((nx_dim3){ NX_CSR(0xFC2), 1, 1 })

/* Kernel entry: placed first in .text so it sits at 0x8000_0000 (D8). */
#define __global__ __attribute__((section(".text.entry"))) void
#define __device__ static inline

/* Per-SM shared memory window (D20). */
#define nx_shared(type) ((type *)0x20000000u)

/* The checked barrier (D22, D25). The memory clobber keeps the compiler from
   moving loads and stores across it. */
#define __syncthreads() __asm__ volatile(".insn r 0x7B, 0, 0, x0, x0, x0" ::: "memory")

/* Atomics: standard RISC-V A instructions (D23). */
#define atomicAdd(p, v)  __atomic_fetch_add((p), (v), __ATOMIC_RELAXED)
#define atomicExch(p, v) __atomic_exchange_n((p), (v), __ATOMIC_RELAXED)
#define atomicMax(p, v)  __atomic_fetch_max((p), (v), __ATOMIC_RELAXED)
#define atomicOr(p, v)   __atomic_fetch_or((p), (v), __ATOMIC_RELAXED)
#define atomicLoad(p)    __atomic_fetch_or((p), 0u, __ATOMIC_RELAXED)

#endif

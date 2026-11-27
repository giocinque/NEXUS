# NEXUS

A functional simulator of a small RISC-V GPU for finding bugs in GPU kernels
that a normal test run can pass: a race that corrupts the result only under
some warp orderings, an out-of-bounds write that hardware silently allows, a
read of memory nothing has written. You write the kernel in CUDA-style C;
NEXUS runs it under many warp schedules, checks every memory access, compares
the result with a CPU reference, and points at the line of C that went wrong.

| Bug class | Caught |
|---|---|
| Synchronization | data races between warps or SMs, barrier divergence and deadlock, redundant barriers |
| Lockstep (SIMD) | lanes of one instruction writing the same word, lane-dependent branches |
| Memory safety | out-of-bounds accesses, reads of memory nothing wrote |
| Correctness | output that differs from the CPU reference under any schedule |

## How it works

```
kernel.c ─ clang/LLVM (RV32IMA) ─► machine code + line table
                                          │
                     NEXUS: scheduler picks a warp ─► decode once ─► run on 32 lanes
                                          │                              │
                                          └──── checker ◄── every access ┘
                                          ▼
                     report with C lines · output vs CPU · viewer.html
```

Kernels are compiled by the stock LLVM toolchain
(`clang --target=riscv32 -march=rv32ima`, then `ld.lld`). GPU-specific operations (thread IDs,
`__syncthreads()`, atomics) are macros that expand to standard RISC-V
instructions, plus one custom instruction for the barrier.

The simulated GPU has up to two streaming multiprocessors (SMs), each running
warps of 32 lanes in lockstep: an instruction is fetched and decoded once per
warp and executed on all 32 lanes. A scheduler issues one warp instruction per
step, using one of four policies:

- **round-robin**: warps take turns
- **random**: a seeded random choice, so the run can be repeated
- **delay**: one warp is held back for a number of steps
- **replay**: re-issues a recorded schedule

The schedule of every run is recorded, so any failure can be reproduced exactly.

Every memory access is passed to a checker that tracks which accesses are
ordered by barriers and atomics (a happens-before relation, computed with
vector clocks). A race is reported when two accesses to the same word, at
least one of them a write, are not ordered.

## Quick start

Needs a C++17 compiler and bash (on Windows: Git Bash, MSYS2 or WSL).

```sh
./nexus                    # list the example kernels
./nexus sum-nobar-yes      # check one (or a folder: ./nexus matmul)
./nexus all                # all 21 examples
./nexus test               # the simulator's self-tests
```

```
  sum-nobar-yes            1x4   race caught in 25/25 runs, wrong output in 9/25
  sum-nobar-yes            2x2   race caught in 25/25 runs, wrong output in 8/25
      race (write-read) on shared(sm 0) 0x20000080, not ordered by a barrier or an atomic:
            first: sm 0 warp 1 lane 0 pc 0x80000078 (step 261)   sum-nobar-yes.c:9  s[tid] = acc;
            then:  sm 0 warp 0 lane 0 pc 0x800000ac (step 304)   sum-nobar-yes.c:12  if (warp % (2 * step) == 0) s[tid] += s[tid + step * lanes];
```

Each shape (`1x4` = 1 SM × 4 warps) runs about 25 schedules: the race is
reported in all of them, though the output is wrong in only about a third.
`./nexus` then opens `results/<name>/viewer.html` to replay the run step by step.

## Writing a kernel

```c
#include "nexus_kernel.h"

__global__ kernel(const unsigned *in, unsigned *out, unsigned n) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = 2 * in[i];
}
```

Kernels are plain C with CUDA's vocabulary; no CUDA toolkit is involved.
`nexus_kernel.h` provides `threadIdx`, `blockIdx`, `blockDim`, `gridDim`,
`warpIdx`, `laneIdx`, shared memory (`nx_shared(T)`), `__syncthreads()` and
`atomicAdd`/`Exch`/`Max`/`Or`. The machine is integer-only, loads code but no
static data (pass everything as arguments), and requires the lanes of a warp to
take the same branches.

To add a kernel, save it as `kernels/corpus/<folder>/<name>.c` (`-no` for
correct, `-yes` for a planted bug), then add a setup function to
`src/corpus.cpp` that creates its inputs and computes the right answer on the
CPU; `setup_vecadd` there is the simplest example. Compiling kernels needs
clang and the LLVM tools; the examples come precompiled in `kernels/build/`.

## Layout

```
nexus        the command          kernels/corpus/   example kernels
src/         simulator (C++17)    kernels/build/    compiled kernels
viewer/      result viewer        results/          output of ./nexus
docs/nexus_design_decisions.md    every design decision and why
```


## Limitations

- Functional, not cycle-accurate: no timing model (cycles, caches, pipelines).
- No lane divergence (no split/join): the lanes of a warp must branch together.
- One block per SM; integer arithmetic only.
- Schedules are sampled (round-robin, random, delay), not enumerated
  exhaustively, so a race must occur in some run to be reported.

## Acknowledgements

Stock LLVM compiles the kernels; the start address, stack layout and thread-ID
CSR numbers match [Vortex](https://github.com/vortexgpgpu/vortex), which this
repository started from, so its toolchain's output runs unchanged. Scheduling
is inspired by CHESS (Musuvathi et al., OSDI 2008) and the checker's bug
classes by Simulee (Wu et al., ICSE 2020).

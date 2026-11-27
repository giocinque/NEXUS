# NEXUS kernel corpus results

Each kernel runs on every configuration under round-robin, 20 seeded random schedules, and one delay schedule per warp (that warp held back for the first 300 steps). **Detected** = runs in which a NEXUS detector reported the kernel's labelled bug. **Wrong output** = runs that finished but disagreed with the CPU golden reference. **Replay** = the first detecting (or wrong-output) run, replayed from its recorded schedule, gives the same verdicts.

| Kernel | Label | Config | Runs | Detected | Wrong output | Other categories | Replay |
|---|---|---|---|---|---|---|---|
| `map/vecadd-no` | none | 1x4 | 25 | - | 0/25 | - | - |
| `map/vecadd-no` | none | 2x2 | 25 | - | 0/25 | - | - |
| `map/vecadd-oob-yes` | oob | 1x4 | 25 | 25/25 | - | - | yes |
| `map/vecadd-oob-yes` | oob | 2x2 | 25 | 25/25 | - | - | yes |
| `reduce/sum-no` | none | 1x4 | 25 | - | 0/25 | - | - |
| `reduce/sum-no` | none | 2x2 | 25 | - | 0/25 | - | - |
| `reduce/sum-nobar-yes` | race | 1x4 | 25 | 25/25 | 9/25 | uninit_read | yes |
| `reduce/sum-nobar-yes` | race | 2x2 | 25 | 25/25 | 8/25 | uninit_read | yes |
| `reduce/sum-extrabar-yes` | redundant_barrier | 1x4 | 25 | 25/25 | 0/25 | - | yes |
| `reduce/sum-extrabar-yes` | redundant_barrier | 2x2 | 25 | 25/25 | 0/25 | - | yes |
| `hist/hist-atomic-no` | none | 1x4 | 25 | - | 0/25 | - | - |
| `hist/hist-atomic-no` | none | 2x2 | 25 | - | 0/25 | - | - |
| `hist/hist-rmw-yes` | race | 1x4 | 25 | 25/25 | 25/25 | intra_warp_write | yes |
| `hist/hist-rmw-yes` | race | 2x2 | 25 | 25/25 | 25/25 | intra_warp_write | yes |
| `accum/accum-no` | none | 1x1 | 22 | - | 0/22 | - | - |
| `accum/accum-no` | none | 1x4 | 25 | - | 0/25 | - | - |
| `accum/accum-no` | none | 2x2 | 25 | - | 0/25 | - | - |
| `accum/accum-yes` | intra_warp_write | 1x1 | 22 | 22/22 | 22/22 | - | yes |
| `accum/accum-yes` | intra_warp_write | 1x4 | 25 | 25/25 | 25/25 | - | yes |
| `accum/accum-yes` | intra_warp_write | 2x2 | 25 | 25/25 | 25/25 | - | yes |
| `stencil/stencil-no` | none | 1x4 | 25 | - | 0/25 | - | - |
| `stencil/stencil-no` | none | 2x2 | 25 | - | 0/25 | - | - |
| `stencil/stencil-nobar2-yes` | race | 1x4 | 25 | 25/25 | 24/25 | - | yes |
| `stencil/stencil-nobar2-yes` | race | 2x2 | 25 | 25/25 | 24/25 | - | yes |
| `matmul/matmul-no` | none | 1x4 | 25 | - | 0/25 | - | - |
| `matmul/matmul-no` | none | 2x2 | 25 | - | 0/25 | - | - |
| `matmul/matmul-noloadbar-yes` | race | 1x4 | 25 | 25/25 | 8/25 | uninit_read | yes |
| `matmul/matmul-noloadbar-yes` | race | 2x2 | 25 | 25/25 | 7/25 | uninit_read | yes |
| `exchange/exchange-no` | none | 1x4 | 25 | - | 0/25 | - | - |
| `exchange/exchange-no` | none | 2x2 | 25 | - | 0/25 | - | - |
| `exchange/exchange-divbar-yes` | barrier_divergence | 1x4 | 25 | 25/25 | - | - | yes |
| `exchange/exchange-divbar-yes` | barrier_divergence | 2x2 | 25 | 25/25 | - | - | yes |
| `exchange/exchange-exit-yes` | barrier_deadlock | 1x4 | 25 | 25/25 | - | - | yes |
| `exchange/exchange-exit-yes` | barrier_deadlock | 2x2 | 25 | 25/25 | - | - | yes |
| `exchange/exchange-uninit-yes` | uninit_read | 1x4 | 25 | 25/25 | 25/25 | - | yes |
| `exchange/exchange-uninit-yes` | uninit_read | 2x2 | 25 | 25/25 | 25/25 | - | yes |
| `msgpass/msgpass-no` | none | 2x2 | 25 | - | 0/25 | - | - |
| `msgpass/msgpass-no` | none | 2x4 | 29 | - | 0/29 | - | - |
| `msgpass/msgpass-flagfirst-yes` | race | 2x2 | 25 | 25/25 | 22/25 | uninit_read | yes |
| `msgpass/msgpass-flagfirst-yes` | race | 2x4 | 29 | 29/29 | 29/29 | uninit_read | yes |
| `simt/lanebranch-yes` | divergence | 1x1 | 22 | 22/22 | - | - | yes |
| `simt/lanebranch-yes` | divergence | 1x4 | 25 | 25/25 | - | - | yes |
| `simt/spinlock-yes` | divergence | 1x1 | 22 | 22/22 | - | - | yes |
| `simt/spinlock-yes` | divergence | 1x4 | 25 | 25/25 | - | - | yes |

**Summary.** Buggy kernels detected: 13/13. Clean kernels with any false alarm: 0/8.

## First detection per kernel

### vecadd-oob-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/map_vecadd-oob-yes_1x4.txt`):

    sm 0 warp 3 pc 0x80000068 (vecadd-oob-yes.c:7: C[i + 1] = A[i] + B[i];): lane 31: access to unmapped data address 0x30004800

### vecadd-oob-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/map_vecadd-oob-yes_2x2.txt`):

    sm 1 warp 1 pc 0x80000068 (vecadd-oob-yes.c:7: C[i + 1] = A[i] + B[i];): lane 31: access to unmapped data address 0x30004800

### sum-nobar-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/reduce_sum-nobar-yes_1x4.txt`):

    race (write-read) on shared(sm 0) 0x20000080, not ordered by a barrier or an atomic:
        first: sm 0 warp 1 lane 0 pc 0x80000078 (step 261)   sum-nobar-yes.c:9  s[tid] = acc;
        then:  sm 0 warp 0 lane 0 pc 0x800000ac (step 304)   sum-nobar-yes.c:12  if (warp % (2 * step) == 0) s[tid] += s[tid + step * lanes];

### sum-nobar-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/reduce_sum-nobar-yes_2x2.txt`):

    race (write-read) on shared(sm 0) 0x20000080, not ordered by a barrier or an atomic:
        first: sm 0 warp 1 lane 0 pc 0x80000078 (step 262)   sum-nobar-yes.c:9  s[tid] = acc;
        then:  sm 0 warp 0 lane 0 pc 0x800000ac (step 304)   sum-nobar-yes.c:12  if (warp % (2 * step) == 0) s[tid] += s[tid + step * lanes];

### sum-extrabar-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/reduce_sum-extrabar-yes_1x4.txt`):

    redundant barrier: nx.bar at 0x80000090 can be removed without creating a race in any of the 25 runs (sum-extrabar-yes.c:12: __syncthreads();)

### sum-extrabar-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/reduce_sum-extrabar-yes_2x2.txt`):

    redundant barrier: nx.bar at 0x80000090 can be removed without creating a race in any of the 25 runs (sum-extrabar-yes.c:12: __syncthreads();)

### hist-rmw-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/hist_hist-rmw-yes_1x4.txt`):

    intra-warp write conflict at 0x30002000: lanes 7, 11, 16 store to the same word in one instruction (same value):
        sm 0 warp 0 lane 7 pc 0x80000068 (step 104)   hist-rmw-yes.c:8  hist[b] = hist[b] + 1;

### hist-rmw-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/hist_hist-rmw-yes_2x2.txt`):

    intra-warp write conflict at 0x30002000: lanes 7, 11, 16 store to the same word in one instruction (same value):
        sm 0 warp 0 lane 7 pc 0x80000068 (step 104)   hist-rmw-yes.c:8  hist[b] = hist[b] + 1;

### accum-yes (1x1)

First found by `round-robin` (schedule saved as `schedules/accum_accum-yes_1x1.txt`):

    intra-warp write conflict at 0x30002000: lanes 0, 1, 2, 3, ... (32 lanes) store to the same word in one instruction (different values; highest lane wins, D10):
        sm 0 warp 0 lane 0 pc 0x80000054 (step 21)   accum-yes.c:12  acc[slot] += in[gid];

### accum-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/accum_accum-yes_1x4.txt`):

    intra-warp write conflict at 0x30002000: lanes 0, 1, 2, 3, ... (32 lanes) store to the same word in one instruction (different values; highest lane wins, D10):
        sm 0 warp 0 lane 0 pc 0x80000054 (step 84)   accum-yes.c:12  acc[slot] += in[gid];

### accum-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/accum_accum-yes_2x2.txt`):

    intra-warp write conflict at 0x30002000: lanes 0, 1, 2, 3, ... (32 lanes) store to the same word in one instruction (different values; highest lane wins, D10):
        sm 0 warp 0 lane 0 pc 0x80000054 (step 84)   accum-yes.c:12  acc[slot] += in[gid];

### stencil-nobar2-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/stencil_stencil-nobar2-yes_1x4.txt`):

    race (write-read) on shared(sm 0) 0x200001fc, not ordered by a barrier or an atomic:
        first: sm 0 warp 3 lane 31 pc 0x8000008c (step 143)   stencil-nobar2-yes.c:13  s[tid] = v;
        then:  sm 0 warp 0 lane 0 pc 0x80000074 (step 148)   stencil-nobar2-yes.c:11  unsigned v = s[(tid + B - 1) % B] + s[tid] + s[(tid + 1) % B];

### stencil-nobar2-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/stencil_stencil-nobar2-yes_2x2.txt`):

    race (write-read) on shared(sm 0) 0x200000fc, not ordered by a barrier or an atomic:
        first: sm 0 warp 1 lane 31 pc 0x8000008c (step 142)   stencil-nobar2-yes.c:13  s[tid] = v;
        then:  sm 0 warp 0 lane 0 pc 0x80000074 (step 148)   stencil-nobar2-yes.c:11  unsigned v = s[(tid + B - 1) % B] + s[tid] + s[(tid + 1) % B];

### matmul-noloadbar-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/matmul_matmul-noloadbar-yes_1x4.txt`):

    race (write-read) on shared(sm 0) 0x20000040, not ordered by a barrier or an atomic:
        first: sm 0 warp 0 lane 16 pc 0x8000014c (step 304)   matmul-noloadbar-yes.c:16  for (unsigned e = tid; e < rows * TK; e += T) As[e] = A[(row0 + e / TK) * N + kt + e % TK];
        then:  sm 0 warp 1 lane 0 pc 0x800001bc (step 417)   matmul-noloadbar-yes.c:21  for (unsigned k = 0; k < TK; ++k) sum += As[r * TK + k] * Bs[k * N + c];

### matmul-noloadbar-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/matmul_matmul-noloadbar-yes_2x2.txt`):

    race (write-read) on shared(sm 0) 0x20000040, not ordered by a barrier or an atomic:
        first: sm 0 warp 0 lane 16 pc 0x8000014c (step 304)   matmul-noloadbar-yes.c:16  for (unsigned e = tid; e < rows * TK; e += T) As[e] = A[(row0 + e / TK) * N + kt + e % TK];
        then:  sm 0 warp 1 lane 0 pc 0x800001bc (step 446)   matmul-noloadbar-yes.c:21  for (unsigned k = 0; k < TK; ++k) sum += As[r * TK + k] * Bs[k * N + c];

### exchange-divbar-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/exchange_exchange-divbar-yes_1x4.txt`):

    sm 0 warp 1 pc 0x80000080 (exchange-divbar-yes.c:12: __syncthreads();): barrier divergence: arrived at nx.bar 0x80000080 while warp 0 waits at nx.bar 0x80000050 (exchange-divbar-yes.c:15: __syncthreads();)

### exchange-divbar-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/exchange_exchange-divbar-yes_2x2.txt`):

    sm 0 warp 1 pc 0x80000080 (exchange-divbar-yes.c:12: __syncthreads();): barrier divergence: arrived at nx.bar 0x80000080 while warp 0 waits at nx.bar 0x80000050 (exchange-divbar-yes.c:15: __syncthreads();)

### exchange-exit-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/exchange_exchange-exit-yes_1x4.txt`):

    sm 0 warp 1 pc 0x80000040 (exchange-exit-yes.c:10: __syncthreads();): barrier deadlock: warp 0 has already exited and can never reach this nx.bar

### exchange-exit-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/exchange_exchange-exit-yes_2x2.txt`):

    sm 0 warp 1 pc 0x80000040 (exchange-exit-yes.c:10: __syncthreads();): barrier deadlock: warp 0 has already exited and can never reach this nx.bar

### exchange-uninit-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/exchange_exchange-uninit-yes_1x4.txt`):

    uninitialized read of shared(sm 0) 0x20000200 (nothing has written it):
        sm 0 warp 3 lane 0 pc 0x80000084 (step 715)   exchange-uninit-yes.c:12  out[gid] = s[nw * lanes + lane];

### exchange-uninit-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/exchange_exchange-uninit-yes_2x2.txt`):

    uninitialized read of shared(sm 0) 0x20000100 (nothing has written it):
        sm 0 warp 1 lane 0 pc 0x80000084 (step 314)   exchange-uninit-yes.c:12  out[gid] = s[nw * lanes + lane];

### msgpass-flagfirst-yes (2x2)

First found by `round-robin` (schedule saved as `schedules/msgpass_msgpass-flagfirst-yes_2x2.txt`):

    uninitialized read of global 0x30000000 (nothing has written it):
        sm 1 warp 0 lane 0 pc 0x8000002c (step 53)   msgpass-flagfirst-yes.c:12  out[tid] = data[tid];

### msgpass-flagfirst-yes (2x4)

First found by `round-robin` (schedule saved as `schedules/msgpass_msgpass-flagfirst-yes_2x4.txt`):

    uninitialized read of global 0x30000000 (nothing has written it):
        sm 1 warp 0 lane 0 pc 0x8000002c (step 105)   msgpass-flagfirst-yes.c:12  out[tid] = data[tid];

### lanebranch-yes (1x1)

First found by `round-robin` (schedule saved as `schedules/simt_lanebranch-yes_1x1.txt`):

    sm 0 warp 0 pc 0x80000004 (lanebranch-yes.c:6: for (unsigned i = 0; i < laneIdx; ++i) out[gid] += 1;): divergent branch 'beq x11, x0, 76' (taken mask 0x00000001, active mask 0xffffffff)

### lanebranch-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/simt_lanebranch-yes_1x4.txt`):

    sm 0 warp 0 pc 0x80000004 (lanebranch-yes.c:6: for (unsigned i = 0; i < laneIdx; ++i) out[gid] += 1;): divergent branch 'beq x11, x0, 76' (taken mask 0x00000001, active mask 0xffffffff)

### spinlock-yes (1x1)

First found by `round-robin` (schedule saved as `schedules/simt_spinlock-yes_1x1.txt`):

    sm 0 warp 0 pc 0x80000008 (spinlock-yes.c:7: while (atomicExch(lock, 1u) != 0) { }): divergent branch 'bne x13, x0, -4' (taken mask 0xfffffffe, active mask 0xffffffff)

### spinlock-yes (1x4)

First found by `round-robin` (schedule saved as `schedules/simt_spinlock-yes_1x4.txt`):

    sm 0 warp 0 pc 0x80000008 (spinlock-yes.c:7: while (atomicExch(lock, 1u) != 0) { }): divergent branch 'bne x13, x0, -4' (taken mask 0xfffffffe, active mask 0xffffffff)


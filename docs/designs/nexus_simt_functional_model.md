# NEXUS SIMT Functional Model — Design Decisions

NEXUS project — Diya Shetty & John Cinque

This document records *what* the NEXUS SIMT functional model does at this
milestone and, for every non-obvious choice, *why* it was designed that way and
which alternatives were rejected. Code lives in [`sim/NEXUS/`](../../sim/NEXUS/).

---

## 1. Milestone scope

> Run **one warp of 32 threads in lockstep** on a SIMD-style machine: one
> instruction is fetched and decoded per step, and every active thread executes
> it on its own registers and data.

Delivered:

| Component | File | Status |
|---|---|---|
| Register file (32 regs × 32-bit, per warp, per thread) | `reg_file.{h,cpp}` | from previous milestone (reused unchanged) |
| Instruction memory | `memory.{h,cpp}` — `InstrMemory` | new |
| Data memory | `memory.{h,cpp}` — `DataMemory` | new |
| RV32IM + Zicsr decoder / disassembler | `decode.{h,cpp}` | new |
| SIMT core (warp, PC, thread mask, execute) | `simt_core.{h,cpp}` | new |
| Mini RISC-V assembler for test kernels | `rv_asm.h` | new |
| Test kernels + driver | `nexus.cpp` | rewritten (old regfile demo moved to `regfile_demo.cpp`) |

## 2. Architecture overview

```
                 +---------------------------------------------+
                 |                 SimtCore                    |
                 |                                             |
  InstrMemory -->|  Warp { pc, tmask, active }   (1 PC / warp) |
  0x8000_0000    |        |                                    |
                 |        v                                    |
                 |   fetch(pc) -> decode() -----> Instr        |  decoded ONCE
                 |                                 |           |
                 |        +------------+-----------+---- ...   |
                 |        v            v                       |
                 |     lane 0       lane 1   ...   lane 31     |  executed by
                 |     ALU/LSU      ALU/LSU        ALU/LSU     |  every active lane
                 |        |            |               |       |
                 |   RegFile[warp][lane][x0..x31]  (read_warp / write_warp)
                 +--------|------------|---------------|-------+
                          v            v               v
                 DataMemory  regions: "global" 0x1000_0000 (1 MB)
                                      "stack"  below 0xFFFF_0000 (8 KB / thread)
```

One `step()` = one warp instruction:

1. **Fetch** the 32-bit word at the warp's PC from instruction memory.
2. **Decode** it once into an `Instr` (opcode, rd, rs1, rs2, immediate).
3. **Read operands warp-wide**: `read_warp(rs1)`, `read_warp(rs2)`. Each returns
   a 32-entry vector, one value per lane.
4. **Execute per lane** for every lane whose bit is set in the thread mask.
5. **Write back warp-wide**: `write_warp(rd, results, tmask)`.
6. **Pick the next PC**, which must be the same for every active lane (see D9).

---

## 3. Design decisions

### D1. Functional model, not cycle-accurate
**Decision.** NEXUS models *what* each instruction does, not *how many cycles* it
takes. The core uses the register file's untimed `read_warp`/`write_warp`
interface and bypasses its read/write port model.

**Why.** The proposal's goal is functional correctness and concurrency testing
(CHESS-style schedule exploration, Simulee-style race detection). Neither needs
timing, and leaving it out keeps the core small enough to reason about and
extend with custom instructions. The port model is still in `RegFile`, so a
timing layer can be added later without changing the register file.

**Rejected.** Building on Vortex SimX, which is cycle-level. It is far larger
(SimObjects, channels, caches, pipelines), and adding a custom instruction there
means touching many modules.

### D2. Warp = 32 threads, one PC per warp, plus a thread mask
**Decision.** A warp has one program counter and a 32-bit active-thread mask
(`tmask`). Every thread in the warp runs the same instruction in the same step
(lockstep). The register file is set up as `num_warps × 32 threads`.

**Why.**
- **32** is the CUDA warp size (`warpSize`). CUDA kernels and the reductions we
  plan to test assume it.
- **One PC per warp** is what makes this SIMT rather than 32 independent CPUs:
  fetch/decode is shared, as in a GPU's SIMD front end.
- **The thread mask** is the hook for divergence (D9), partial warps and future
  warp-control instructions. A 32-bit mask fits exactly in one `uint32_t`,
  which is also why `RegFile` already limits threads to 32.

### D3. Decode once per warp, execute per lane
**Decision.** `decode()` runs once per warp instruction. The resulting `Instr`
is shared by all lanes, and only operand values differ per lane.

**Why.** It mirrors the hardware (one decoder feeding a SIMD datapath), and the
simulator does 1 decode instead of 32. It also makes the SIMD property explicit
in the code: there is no way for two lanes to execute different instructions in
the same step.

### D4. Separate instruction and data memories (Harvard)
**Decision.** `InstrMemory` (word-addressed, read-only while a kernel runs) and
`DataMemory` (byte-addressed, little-endian) are separate objects with separate
address ranges.

**Why.**
- GPUs fetch kernels through a dedicated instruction path (I-cache), separate
  from per-thread data accesses.
- Kernels cannot accidentally overwrite their own code. A wild store faults
  instead of corrupting instructions, which would be hard to debug.
- Data-memory statistics count only real data traffic, not instruction fetches.
  This matters later for memory-access tracking (Simulee).

**Rejected.** One unified memory (von Neumann). It is simpler to load an ELF
into, but these advantages outweigh that. Loading code and data from one
ELF can still be done by the host loader writing each section to the right memory.

### D5. Data memory is a set of named regions; anything else faults
**Decision.** `DataMemory::map(name, base, size)` creates regions (`global`,
`stack`). Any access outside all regions, or a misaligned access, throws
`MemFault`, which the core reports with warp, PC and lane.

**Why.**
- The 32-bit address space is sparse (data at `0x1000_0000`, stacks near
  `0xFFFF_0000`). A flat 4 GB array is impossible, and a single small array
  could not hold both.
- **Faulting instead of returning garbage** turns out-of-bounds bugs into an
  immediate, precise error. This supports the project's bug-finding goals.
- **Misaligned accesses fault.** The RISC-V spec allows this, and it matches
  GPU memory systems, which require natural alignment.

**Rejected.** A sparse page table that allocates on demand. It is more
flexible, but silently accepts wild pointers.

### D6. Address map and constants match the Vortex toolchain
**Decision.**

| Item | Value | Source |
|---|---|---|
| Code start (entry PC) | `0x8000_0000` | Vortex RV32 startup address |
| Stack top | `0xFFFF_0000` | `VX_MEM_STACK_BASE_ADDR` (`VX_types.toml`) |
| Stack per thread | 8 KB | `VX_MEM_STACK_LOG2_SIZE = 13` |
| Thread-ID CSRs | `0xCC0` thread, `0xCC1` warp, `0xCC2` core, `0xFC0`–`0xFC2` counts | `VX_CSR_*` (`VX_types.toml`) |
| Global data | `0x1000_0000`, 1 MB | NEXUS choice (host buffers) |

**Why.** The plan is to compile CUDA through the Vortex/LLVM toolchain. Using
the same addresses and CSR numbers means kernels built against Vortex headers
read their thread ID and find their stack the same way on NEXUS, with no
relinking or source changes.

### D7. Thread identity comes from standard CSR reads, not a custom instruction
**Decision.** A thread learns its lane ID with `csrr rd, 0xCC0` (a standard
Zicsr instruction), and similarly for warp ID and counts. All supported CSRs are
read-only. Writes to them are reported as errors.

**Why.**
- LLVM already emits `csrr`, so thread ID works today with an unmodified
  compiler. We verified this with a clang-compiled kernel (§4).
- It is what Vortex does, keeping us compatible with its runtime headers.
- Custom-instruction encoding space (weeks 5–6) is kept for operations that
  genuinely need new semantics: warp synchronization, split/join, atomics.

### D8. Kernel launch ABI
**Decision.** At `launch(entry, args)`, every lane of every warp gets:
- `pc = entry`, `tmask = all ones`
- `a0..a7 = args` (same in every lane, like CUDA kernel parameters)
- `sp = stack_top − global_thread_id × 8 KB` (a **private stack per thread**)
- `ra = EXIT_PC (0)`

A warp finishes when it executes `ecall`, **or** when it jumps to `EXIT_PC`,
which happens when the kernel function `ret`s.

**Why.**
- **Per-thread stacks** are required for compiled code. Every lane spills and
  restores registers at the same `sp` offset, so a shared stack would make the
  lanes overwrite each other. Test 3 checks exactly this.
- **`ra = EXIT_PC`** lets a plain C function `void kernel(...)` be the entry
  point with no startup code (crt0). Returning from it ends the warp. Address 0
  can never be valid code, since instruction memory starts at `0x8000_0000`.
- **Arguments in registers** follow the RISC-V calling convention, so a compiled
  `kernel(int* a, int* b, int* c)` receives its pointers with no extra glue.

### D9. Control divergence is *detected and reported*, not yet executed
**Decision.** For a branch or `jalr`, NEXUS computes the outcome for every
active lane. If all agree, the warp follows that path. If they disagree, it
throws `DivergenceError` with the mask of lanes that took the branch.

**Why.**
- With one PC per warp (D2), running both paths of a divergent branch needs a
  **reconvergence mechanism**: an IPDOM stack, or Vortex-style `split`/`join`
  instructions that save and restore the thread mask. We plan to add this as a
  custom ISA extension in weeks 5–6.
- Until then, silently following one path would give **wrong results with no
  warning**, the worst outcome for a validation tool. A loud, precise error
  (PC, taken mask, active mask) is safer and shows exactly where reconvergence
  support is needed.
- The thread mask is already applied everywhere (register writes, loads,
  stores). Adding split/join therefore only means changing `tmask` and keeping
  a stack, with no changes to the execute logic.

**Consequence.** Kernels at this milestone must use warp-uniform control flow,
for example a loop bound that is a multiple of 32. The test kernels are written
that way.

### D10. Intra-warp store conflicts: lanes commit in ascending order
**Decision.** For a store, lanes write memory in order 0 → 31. If several lanes
write the same address in one instruction, the **highest lane's value remains**.

**Why.** CUDA leaves this case undefined (one of the writes wins). NEXUS picks
one fixed rule so runs are **deterministic and reproducible**, which matters for
the CHESS-style experiments: any difference between two runs must come from the
schedule we change, not from hidden simulator nondeterminism. This loop is also
where Simulee-style conflict recording will be added.

### D11. Memory ordering: `fence` is a no-op
**Decision.** `fence` is accepted and does nothing.

**Why.** There is one functional memory, and each instruction finishes before
the next starts, so the model is already sequentially consistent. When we add
delayed or reordered memory operations for concurrency testing, `fence` becomes
the point where pending operations must drain.

### D12. Errors are exceptions with full context, plus an instruction budget
**Decision.** Illegal instructions, unsupported CSRs, memory faults, divergence
and `ebreak` all throw `SimtError` (or a subclass) with the warp ID and PC, and
the lane for memory faults. `run(max_instrs)` aborts kernels that never finish.

**Why.** A functional model is a debugging tool. It should fail at the first
wrong instruction with enough context to find the bug, rather than continue in
a corrupted state. The instruction budget stops an infinite loop, which is a
common symptom of a broken kernel, from hanging the test suite.

### D13. ISA subset: RV32I + M + read-only Zicsr
**Decision.** All RV32I integer instructions, the M extension (multiply/divide),
and read-only CSR access. No floating point (F) or atomics (A) yet.

**Why.**
- **32-bit (RV32)** matches the team's Vortex configuration (`--xlen=32`):
  faster to build and simulate, and enough for our workloads.
- **M is included** because LLVM emits `mul` for array indexing and for
  arithmetic in our target kernels (element-wise ops, reductions). Without it,
  ordinary compiled code would not run.
- **Divide edge cases follow the RISC-V spec** (divide by zero gives −1 or the
  dividend, `INT_MIN / −1` gives `INT_MIN`; no traps), so results match real
  RISC-V hardware.
- **Atomics** are deferred to the custom-ISA phase, where the proposal lists
  them as candidate extensions.

### D14. Multi-warp structure in place, round-robin scheduling
**Decision.** `CoreConfig::num_warps` is configurable and `run()` steps active
warps round-robin, one instruction each per turn. This milestone tests
`num_warps = 1`.

**Why.** Supporting N warps costs almost nothing now: the register file already
has a warp dimension, and warps are a vector. Round-robin is the simplest
deterministic policy. In weeks 7–8 the CHESS-style experiments will *replace
the scheduling policy* (random, adversarial, delayed warps) without touching
instruction execution, because scheduling is kept separate in `run()`.

### D15. Test kernels are written with an in-C++ assembler
**Decision.** `rv_asm.h` provides `Asm`, which emits RV32IM machine code from
calls like `s.lw(t2, 0, t1)` and resolves labels (`s.bne(t0, t1, "loop")`). A
`-b file.bin` option also runs raw binaries produced by a real toolchain.

**Why.**
- Tests build anywhere a C++17 compiler exists. No RISC-V cross-compiler is
  needed for development on Windows.
- Labels remove the most common hand-assembly error (wrong branch offsets).
- Encodings were **cross-checked against LLVM**: 22 instructions covering every
  format (R/I/S/B/U/J, negative offsets, CSR) produced bit-identical machine
  code from `Asm` and from `clang --target=riscv32 -march=rv32im`.
- `-b` keeps the real compilation flow from the proposal
  (CUDA/C → LLVM → RISC-V → NEXUS) available alongside the hand-written tests.

### D16. Written from scratch, standalone
**Decision.** NEXUS uses only the C++ standard library. It does not link SimX
or Vortex runtime code. (`sim/NEXUS/processor.*` and `main.cpp` are SimX
reference copies and are **not** part of the NEXUS build.)

**Why.** The project is to *design* a SIMT functional model, so the core logic
has to be our own. Being standalone also keeps build time to seconds and makes
the code small enough to explain fully in the report. Vortex is used only for
the toolchain and shared constants (D6, D7).

---

## 4. Verification

Run with `nexus` (no arguments). All 5 test groups pass:

| Test | What it proves |
|---|---|
| **vecadd** | 32 lanes run one instruction stream on different data. Thread-ID CSR, per-lane loads/stores, 100% lane utilization. |
| **saxpy grid-stride loop** (N = 128) | Uniform backward branches, `mul`, signed arithmetic, each lane handling 4 elements. |
| **call + per-thread stack** | `jal`/`jalr` calls and returns, private stacks (D8). Kernel ends by `ret` to `EXIT_PC`. |
| **ISA corner cases** | `lb`/`lbu`/`lh`/`lhu` sign/zero extension, `sb`/`sh`, writes to `x0` ignored, divide-by-zero and overflow rules, `srai`. |
| **error detection** | Divergent branch reported with taken mask `0x0000ffff`. Unmapped store reported with lane and address. Infinite loop stopped by the instruction budget. |

Further checks:
- **Encoding cross-check vs. LLVM**: bit-identical output for all formats (D15).
- **Real compiler output**: a C kernel compiled with
  `clang --target=riscv32 -march=rv32im -O1` and linked at `0x8000_0000` ran via
  `nexus -b`. All 32 lanes produced the expected values and the kernel
  ended by returning to `EXIT_PC`.

## 5. Known limitations and next steps

| Limitation | Planned resolution |
|---|---|
| Divergent branches abort (D9) | Custom `split`/`join` (or IPDOM stack) using the thread mask — weeks 5–6 |
| No warp barrier / synchronization | Custom barrier instruction — weeks 5–6 |
| No atomics | Custom or A-extension atomics — weeks 5–6 |
| No shared (per-SM) memory region | Add a `shared` region in `DataMemory`; per-block allocation |
| Only raw binaries load (`-b`), no ELF loader | Load `.text` into `InstrMemory` and `.data` into `DataMemory` |
| Fixed round-robin scheduler | Pluggable schedules and delays for CHESS-style testing — weeks 7–8 |
| No memory-access log | Record (warp, lane, pc, addr, R/W) in the load/store loops for Simulee-style analysis — weeks 7–8 |

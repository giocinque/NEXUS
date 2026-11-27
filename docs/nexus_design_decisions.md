# NEXUS — Design and Design Decisions

NEXUS project — Diya Shetty & John Cinque

NEXUS is a functional simulator, written in C++, for a GPU-like SIMT machine
that runs RISC-V code. This document explains how the machine works and why
every non-obvious part of it was designed the way it was, including the
alternatives we rejected. Code lives in [`src/`](../src/).

**How to read this document.** It is arranged from the bottom up, in the order
the machine was built: a single-thread RISC-V machine first (Part 2), then the
SIMT core that runs 32 threads in lockstep (Part 3), then many warps and two
SMs (Part 4), then the ISA extensions (Part 5), and finally the bug-finding
machinery and the kernel corpus that evaluates it (Part 6). Each part explains how the
component works, followed by the design decisions behind it.

**About the decision numbers.** Each decision has a stable ID (D1, D2, …) in
the order it was made. The IDs are used in code comments and slides, so they
never change; this document arranges them by topic, which is why they do not
appear in numerical order. The index at the end lists them all.

---

## Contents

- Part 0 — Big picture: what NEXUS is, glossary, milestones
- Part 1 — Ground rules (D1, D16, D15)
- Part 2 — The single-thread machine: decoder, memories, register file (D13, D4, D5, D6)
- Part 3 — The SIMT core: one warp of 32 lanes (D2, D3, D7, D8, D9, D10, D11, D12)
- Part 4 — Scaling out: many warps, two SMs, scheduling (D14, D17–D21)
- Part 5 — ISA extensions: atomics and the checked barrier (D22–D25)
- Part 6 — Finding bugs: detectors, schedules and the kernel corpus (D26–D31); showing them: source lines, traces and the viewer (D32–D34)
- Part 7 — Verification and corpus results
- Part 8 — Limitations, next steps and stretch goals
- Part 9 — Questions to expect, with short answers
- Index of decisions

---

## Part 0 — Big picture

### What NEXUS is

A **functional model** of a small GPU. It executes real RISC-V machine code and
produces the same results the GPU would, but it does not model time (cycles,
pipelines, caches). That makes it a tool for three things:

1. Developing and checking GPU programs before (or without) hardware.
2. Designing and testing new instructions (our ISA extensions).
3. Finding bugs that tests miss: running the same parallel program under
   different interleavings and catching races, barrier misuse and deadlocks
   (synchronization); conflicts between the lanes of one instruction (SIMD);
   out-of-bounds and uninitialized accesses (memory safety); and wrong results,
   checked against an answer computed on the CPU.

The machine as of milestone 4:

```
 +-----------------------------------------------------------------------------+
 |                                   Gpu                                       |
 |                                                                             |
 |  Scheduler --picks one (SM, warp) per issued instruction--> recorded        |
 |  (round-robin | random | delay | replay)                      schedule       |
 |       |                                                                     |
 |       v                                                                     |
 |  +---------------------------+            +---------------------------+     |
 |  | SM 0  (SimtCore)          |            | SM 1  (SimtCore)          |     |
 |  |  warps 0..W-1             |            |  warps 0..W-1             |     |
 |  |   each: PC, 32-bit mask   |            |   each: PC, 32-bit mask   |     |
 |  |  RegFile[warp][lane][x]   |            |  RegFile[warp][lane][x]   |     |
 |  |  shared mem 0x2000_0000   |            |  shared mem 0x2000_0000   |     |
 |  |  (16 KB, private to SM)   |            |  (16 KB, private to SM)   |     |
 |  |  nx.bar: checked barrier  |            |  nx.bar: checked barrier  |     |
 |  +-------------+-------------+            +-------------+-------------+     |
 |                |  fetch                         fetch   |                   |
 |                +--------> InstrMemory 0x8000_0000 <-----+                   |
 |                |  load / store / atomic                 |                   |
 |                +--------> global DataMemory <-----------+                   |
 |                           "global" 0x1000_0000 (1 MB)                       |
 |                           "stack"  below 0xFFFF_0000 (8 KB per thread)      |
 |                           LR/SC reservation set (all threads)               |
 |                           Checker: races, uninit reads, barriers (D26-27)   |
 +-----------------------------------------------------------------------------+
```

The ISA: RV32I (base integer), M (multiply/divide), A (atomics), read-only CSR
access (Zicsr), and one NEXUS instruction, `nx.bar`, in RISC-V's custom-3
opcode space.

### Glossary

| Term | Meaning in NEXUS |
|---|---|
| **Thread** | One logical program instance with its own registers and stack. 128 threads on 2 SMs × 2 warps × 32 lanes. |
| **Lane** | A thread's position inside its warp, 0–31. |
| **Warp** | 32 threads that share one PC and execute in lockstep. |
| **SIMT** | Single Instruction, Multiple Threads: the *programming model*. Each thread looks like an ordinary scalar program. |
| **SIMD** | Single Instruction, Multiple Data: the *machine*. One fetch and decode drive 32 lanes. NEXUS presents SIMT on top of a SIMD datapath. |
| **Thread mask** (`tmask`) | 32 bits per warp; bit *t* set means lane *t* executes the current instruction. |
| **SM** | Streaming multiprocessor: a core that holds several warps, their registers and a shared memory. Class `SimtCore`. |
| **Block** | A group of warps that can share memory and synchronize. In NEXUS one block runs per SM (D19). |
| **Global / shared memory** | Global: visible to every thread. Shared: visible only to the warps of one SM. |
| **Warp step** | One warp executing one instruction. The unit of scheduling. |
| **Schedule** | The exact sequence of warp steps in a run, e.g. `s0w0 s1w0 s0w1`. |
| **Functional vs cycle-accurate** | Functional models *what* happens; cycle-accurate also models *when*. Cycle-level simulators are also software; the choice is about scope, not RTL (D1). |
| **Data race** | Two accesses to the same word from different warps, at least one a plain write, with nothing (barrier or atomic) ordering them. |
| **Happens-before** | "A is guaranteed to come before B" through program order, a barrier, or an atomic hand-off. Unordered conflicting accesses are races. |
| **Finding vs error** | An *error* (SimtError) stops the kernel: fault, divergence, barrier misuse. A *finding* (checker) is reported while the kernel keeps running: race, uninitialized read, redundant barrier. |
| **Golden reference** | The correct output, computed by a plain sequential C++ version of each kernel on the CPU. |

### Milestones

| Milestone | Scope | Decisions |
|---|---|---|
| 1 | One warp of 32 threads in lockstep: decoder, memories, register file, SIMT core | D1–D16 |
| 2 | Several warps on each of two SMs; shared memory; swappable scheduler; recorded schedules | D17–D21 (D14 superseded) |
| 3 | ISA extensions: RISC-V atomics with SIMT semantics, and the custom checked barrier `nx.bar` | D22–D25 |
| 4 | Bug finding: race / uninitialized-read / redundant-barrier detection, random and delay schedules, per-buffer bounds, kernel corpus with CPU golden references | D26–D31 |
| 5 | Showing bugs: every report names a line of C; every run can be exported as a trace; a web viewer shows the schedule, memory and findings, and compares a passing and a failing schedule side by side | D32–D34 |

### Source files

| File | What it holds |
|---|---|
| `reg_file.{h,cpp}` | Register file: [warp][lane][x0–x31], warp-wide masked access, optional port model |
| `memory.{h,cpp}` | `InstrMemory` and `DataMemory` (named regions, faulting) |
| `decode.{h,cpp}` | Decoder and disassembler: RV32IMA, Zicsr, NEXUS extension |
| `simt_core.{h,cpp}` | One SM: warps, execute, shared memory, atomics, checked barrier |
| `gpu.{h,cpp}` | The GPU: SMs, shared memories, stacks, per-buffer allocations, schedulers (round-robin, random, delay, replay), schedule record/replay |
| `checker.{h,cpp}` | Race detection (happens-before), uninitialized reads, intra-warp write conflicts, redundant barriers |
| `source_map.{h,cpp}` | `pc → file:line + source text` table loaded from `<kernel>.lines` (D32) |
| `trace.{h,cpp}` | Execution trace: records a run and writes it as JSON for the viewer (D33) |
| `viewer/nexus_viewer.html` | Trace viewer: one offline page, no libraries (D34) |
| `README.md` (top folder) | For anyone new to the project: what NEXUS does, how it works, how to run it and write a kernel |
| `nexus` (script, top folder) | The one command: `./nexus <kernel or folder>` checks it and opens the viewer; `./nexus all`, `./nexus test` |
| `corpus.cpp` | Kernel corpus runner: inputs, CPU golden references, schedule matrix, results tables |
| `rv_asm.h` | Small assembler used to write test kernels in C++ |
| `nexus.cpp` | Test suite and command-line driver |
| `regfile_demo.cpp` | Demo of the register file's port model |
| `../kernels/atomic_barrier.c` | First C kernel compiled by stock clang, using atomics and `nx.bar` |
| `../kernels/include/nexus_kernel.h` | Kernel programming interface: familiar names mapped to NEXUS mechanisms (D30) |
| `../kernels/corpus/<pattern>/*.c` | 21 corpus kernels: clean (`-no`) and buggy twins (`-yes`) |
| `../kernels/build_corpus.sh`, `kernel.ld` | Builds the corpus with stock clang; `build/` holds the binaries and listings |
| `../results/` | Corpus results (`corpus_results.md/.csv`), CPU golden outputs, saved failing schedules |

---

## Part 1 — Ground rules

These three decisions shape everything else.

### D1. Functional model, not cycle-accurate
**Decision.** NEXUS models *what* each instruction does, not *how many cycles* it
takes. The core uses the register file's untimed `read_warp`/`write_warp`
interface and bypasses its read/write port model.

**Why.** The project's goal is functional correctness and concurrency testing
(CHESS-style schedule control, Simulee-style memory-access analysis). Neither
needs timing, and leaving it out keeps the core small enough to reason about
and to extend with custom instructions. The port model is still in `RegFile`
(Part 2), so a timing layer can be added later without changing the register
file.

**Rejected.** Building on Vortex's SimX simulator, which is cycle-level. It is
far larger (about 15,000 lines at its top level alone, against about 3,800 for
NEXUS) and adding one custom instruction there touches many modules.

### D16. Written from scratch, standalone
**Decision.** NEXUS uses only the C++17 standard library. It does not include,
link or copy any SimX or Vortex runtime code. All NEXUS sources live in `src/`
and build on their own.

**Why.** The project is to *design* a SIMT functional model, so the core logic
has to be ours. Being standalone keeps build time to seconds and makes the code
small enough to explain completely. From Vortex we use only the compiler
toolchain and a few constants that make its output run unchanged (D6, D7);
see "Relationship to Vortex" below.

### D15. Test kernels are written with an in-C++ assembler
**Decision.** `rv_asm.h` provides `Asm`, which emits machine code from calls like
`s.lw(t2, 0, t1)` and resolves labels (`s.bne(t0, t1, "loop")`). The `-b
file.bin` option also runs raw binaries produced by a real toolchain.

**Why.**
- Tests build anywhere a C++17 compiler exists; no RISC-V cross-compiler is
  needed for day-to-day development on Windows.
- Labels remove the most common hand-assembly error (wrong branch offsets).
- Encodings are **cross-checked against LLVM**: 34 instructions covering every
  base format (R/I/S/B/U/J, negative offsets, CSR), all eleven RV32A
  instructions and `nx.bar` produce bit-identical machine code from `Asm` and
  from LLVM's assembler.
- `-b` keeps the real compilation flow (C/CUDA → LLVM → RISC-V → NEXUS)
  available alongside the hand-written tests.

### Relationship to Vortex (for the record)

| What | Used? | How |
|---|---|---|
| Compiler toolchain (Clang/LLVM for RISC-V) | Yes | Builds our kernels |
| Start address, stack layout, ID CSR numbers | Yes, matched on purpose | So compiled code runs unchanged (D6, D7) |
| SimX simulator source | No | The repository started as a Vortex checkout; the Vortex files were removed once NEXUS stood on its own (they remain in the git history) |
| Vortex's custom instructions and encodings | No | Vortex uses custom-0, -1 and -2; NEXUS uses custom-3 (D22), with its own semantics |

---

## Part 2 — The single-thread machine

Before any parallelism, NEXUS is an ordinary RISC-V interpreter, built the way
one builds a single-cycle CPU: state (registers, memory), then fetch, decode,
execute, write-back.

### 2.1 Instruction decoder (`decode.{h,cpp}`)

**How it works.** `decode(raw)` turns one 32-bit instruction word into an
`Instr` record: the operation (`Op` enum), register numbers `rd`, `rs1`, `rs2`,
a sign-extended immediate, and the CSR number for CSR instructions.

- The low 7 bits are the **major opcode**; it selects the instruction format.
- `funct3` (bits 14–12) and `funct7` (bits 31–25) select the operation within a
  format, e.g. `add` vs `sub` vs `mul`.
- Immediates are rebuilt per format. RISC-V scatters immediate bits so that the
  sign bit is always bit 31; each `imm_*` helper reassembles them and
  sign-extends:

| Format | Used by | Immediate |
|---|---|---|
| R | register–register ALU, M extension, atomics, `nx.bar` | none |
| I | `addi`, loads, `jalr`, CSR | 12 bits, `raw[31:20]` |
| S | stores | 12 bits, split `raw[31:25]` + `raw[11:7]` |
| B | branches | 13 bits (always even), scattered |
| U | `lui`, `auipc` | upper 20 bits |
| J | `jal` | 21 bits (always even), scattered |

- Any encoding the decoder does not recognize becomes `Op::ILLEGAL`, and the
  core stops with "illegal instruction" and the PC. Nothing is guessed.
- `disasm()` prints any decoded instruction in assembler syntax, used by the
  trace mode (`-t`) and in error messages.

### D13. ISA subset: RV32I + M + A + read-only Zicsr (+ NEXUS extension)
**Decision.** All RV32I integer instructions, the M extension (multiply/divide),
the A extension (word atomics, added in milestone 3, D23), read-only CSR
access, and the NEXUS extension (D22). No floating point (F) yet.

**Why.**
- **32-bit (RV32)**: faster to build and simulate, and enough for our workloads.
  The toolchain is configured for RV32 as well.
- **M is included** because compilers emit `mul` for array indexing and for the
  arithmetic in our target kernels. Without it, ordinary compiled code would
  not run.
- **Divide edge cases follow the RISC-V spec** (divide by zero gives −1 or the
  dividend; `INT_MIN / −1` gives `INT_MIN`; no traps), so results match real
  RISC-V hardware.
- **A is included** because atomics are the standard way GPU threads safely
  update shared data (Part 5).

### 2.2 Instruction and data memory (`memory.{h,cpp}`)

**How it works.**
- `InstrMemory` is a word array starting at a base address. `fetch(pc)` returns
  the word at `pc`; a misaligned PC or a PC outside the program faults.
  Programs are loaded from a word list (tests) or a raw binary file (`-b`).
- `DataMemory` is a list of **named regions**, each with a base address and a
  byte array. Every access is 1, 2 or 4 bytes, little-endian, and must be
  naturally aligned. `load` returns the raw bytes zero-extended; sign
  extension (for `lb`, `lh`) is the core's job.
- Host-side `write_words` / `read_words` set up kernel inputs and read results;
  they are not counted in the statistics.

### D4. Separate instruction and data memories (Harvard)
**Decision.** `InstrMemory` (word-addressed, read-only while a kernel runs) and
`DataMemory` (byte-addressed, little-endian like RISC-V) are separate objects
with separate address ranges.

**Why.**
- GPUs fetch kernel code through a dedicated instruction path (the instruction
  cache), separate from per-thread data accesses.
- Kernels cannot overwrite their own code: a wild store faults instead of
  corrupting instructions, which would be very hard to debug.
- Data-memory statistics count only real data traffic, not instruction fetches.
  This mattered later: the race checker (D26) sees exactly the kernel's data
  accesses and nothing else.

**Rejected.** One unified memory (von Neumann). It is simpler to load a program
into, but the advantages above outweigh that; a loader can still place each
section of a binary in the right memory.

### D5. Data memory is a set of named regions; anything else faults
**Decision.** `DataMemory::map(name, base, size)` creates regions (`global`,
`stack`, and per SM `shared`). Any access outside all regions, or a misaligned
access, throws `MemFault`, which the core reports with SM, warp, PC and lane.

**Why.**
- The 32-bit address space is sparse (data at `0x1000_0000`, stacks just below
  `0xFFFF_0000`). A flat 4 GB array is impossible, and a single small array
  could not hold both.
- **Faulting instead of returning garbage** turns out-of-bounds bugs into an
  immediate, precise error, which serves the project's bug-finding goal.
- **Misaligned accesses fault.** RISC-V allows this choice, and it matches GPU
  memory systems, which require natural alignment.
- Regions may not overlap; `map` checks this.
- Milestone 4 refines this to one region **per buffer**, with an unmapped guard
  gap after each, so even a one-element overrun faults (D29).

**Rejected.** A sparse page table that allocates memory on first touch. More
flexible, but it silently accepts wild pointers.

### D6. Address map and constants match the toolchain
**Decision.**

| Item | Value | Why this value |
|---|---|---|
| Code start (entry PC) | `0x8000_0000` | The toolchain's RV32 link address |
| Global data | `0x1000_0000`, 1 MB | NEXUS choice: host buffers |
| Shared memory window | `0x2000_0000`, 16 KB per SM | NEXUS choice (D20) |
| Stack top | `0xFFFF_0000` | The toolchain runtime's stack base |
| Stack per thread | 8 KB | The toolchain runtime's stack size |
| Exit address | `0x0000_0000` | NEXUS choice (D8) |

**Why.** Kernels are compiled with the Vortex/LLVM toolchain. Using the same code
and stack addresses means compiled kernels find their code and stacks where
they expect, with no relinking or source changes.

### 2.3 Register file (`reg_file.{h,cpp}`)

**How it works.** One flat array indexed `[warp][thread][register]`, 32
registers of 32 bits per thread.

- `read`/`write` access one thread's register; `read_warp`/`write_warp` access
  the same register for every thread of a warp at once. `write_warp` takes a
  thread mask and updates only the lanes whose bit is set. This warp-wide,
  masked interface is what the SIMT core uses.
- `x0` always reads 0 and ignores writes, as RISC-V requires.
- All indices are bounds-checked; the thread count is limited to 32 so a lane
  mask fits in one 32-bit word.
- **Port model** (optional, for a future timing layer): `port_read` and
  `port_write` allow at most 2 warp-wide reads and 1 warp-wide write per cycle
  (configurable). When the ports are used up they return false and count a
  stall; `tick()` starts a new cycle. Statistics: cycles, reads, writes, read
  stalls, write stalls. `./nexus --regfile` demonstrates it. The functional core
  does not use the ports (D1).

---

## Part 3 — The SIMT core: one warp of 32 lanes

This is the step from a CPU to a GPU: one instruction stream, 32 threads.

### How one warp instruction executes (`SimtCore::step`)

1. **Fetch** the 32-bit word at the warp's PC from instruction memory.
2. **Decode** it once into an `Instr`.
3. **Read operands warp-wide**: `read_warp(rs1)` and `read_warp(rs2)` each return
   32 values, one per lane.
4. **Execute per lane**, for every lane whose bit is set in the thread mask.
5. **Write back warp-wide**: `write_warp(rd, results, tmask)`.
6. **Pick the next PC**, which must be the same for every active lane (D9).

### Worked example

`csrr t0, 0xCC0` (read the thread-ID CSR) is fetched and decoded **once**. In step 4
each lane computes its own result, so after write-back `t0` holds 0 in lane 0,
1 in lane 1, … 31 in lane 31. A following `slli t0, t0, 2` / `add t1, a0, t0`
/ `lw t2, 0(t1)` then makes each lane load a different array element: one
instruction stream, 32 data streams. That is SIMT on a SIMD datapath.

### D2. Warp = 32 threads, one PC per warp, plus a thread mask
**Decision.** A warp has one program counter and a 32-bit active-thread mask.
Every thread in the warp runs the same instruction in the same step (lockstep).
The register file is laid out as warps × 32 threads × 32 registers.

**Why.**
- **32** is the CUDA warp size; CUDA kernels and the reductions we test assume it.
- **One PC per warp** is what makes this SIMT rather than 32 independent CPUs:
  fetch and decode are shared, as in a GPU's SIMD front end.
- **The thread mask** is the hook for divergence (D9), partial warps and warp
  control. A 32-bit mask fits exactly in one `uint32_t`, which is also why
  `RegFile` limits a warp to 32 threads.

### D3. Decode once per warp, execute per lane
**Decision.** `decode()` runs once per warp instruction. The resulting `Instr` is
shared by all lanes; only operand values differ per lane.

**Why.** It mirrors the hardware (one decoder feeding a SIMD datapath) and does
1 decode instead of 32. It also makes the SIMD property explicit in the code:
two lanes cannot execute different instructions in the same step.

### D7. Thread identity comes from standard CSR reads, not a custom instruction
**Decision.** A thread learns who it is with `csrr rd, <csr>`, a standard Zicsr
instruction. All of these CSRs are read-only; writing one is an error.

| CSR | Returns |
|---|---|
| `0xCC0` | lane (thread index within the warp) |
| `0xCC1` | warp index within the SM |
| `0xCC2` | SM index (= block index, D19) |
| `0xFC0` / `0xFC1` / `0xFC2` | lanes per warp / warps per SM / number of SMs |
| `0xF14` (`mhartid`) | global thread ID (D18) |

**Why.**
- Compilers already emit `csrr`, so thread IDs work with an unmodified compiler.
  We verified this with clang-compiled kernels (Part 7).
- The numbers match the toolchain's runtime headers, so compiled kernels read
  their IDs the same way.
- Our custom encoding space (Part 5) is kept for operations that genuinely need
  new semantics. Rejected: a custom `GET_TID` instruction, which would spend
  encoding space on something a standard instruction already does.

### D8. Kernel launch ABI
**Decision.** At launch, every lane of every warp gets:
- `pc = entry`, thread mask = all ones
- `a0..a7 = kernel arguments` (the same in every lane, like CUDA kernel parameters)
- `sp = stack_top − global_thread_id × 8 KB` (a **private stack per thread**)
- `ra = EXIT_PC (0)`

A warp finishes when it executes `ecall`, **or** when it jumps to `EXIT_PC`,
which happens when the kernel function returns.

**Why.**
- **Private stacks** are required for compiled code: every lane saves and
  restores registers at the same `sp` offset, so a shared stack would make the
  lanes overwrite each other. A test checks exactly this.
- **`ra = EXIT_PC`** lets a plain C function `void kernel(...)` be the entry
  point with no startup code; returning from it ends the warp. Address 0 can
  never be valid code, since instruction memory starts at `0x8000_0000`.
- **Arguments in registers** follow the RISC-V calling convention, so a compiled
  `kernel(int* a, int* b, int* c)` receives its pointers with no extra glue.

### D9. Control divergence is detected and reported, not yet executed
**Decision.** For a branch or `jalr`, NEXUS computes the outcome for every active
lane. If all agree, the warp follows that path. If they disagree, it raises
`DivergenceError` with the mask of lanes that took the branch.

**Why.**
- With one PC per warp (D2), running both sides of a divergent branch needs a
  **reconvergence mechanism** (a reconvergence stack, or split/join
  instructions that save and restore the thread mask). That is a stretch goal.
- Until then, silently following one side would give **wrong results with no
  warning**, the worst outcome for a validation tool. A loud, precise error
  (PC, taken mask, active mask) is safer and shows exactly where reconvergence
  would be needed.
- The thread mask is already applied everywhere (register writes, loads,
  stores, atomics), so adding reconvergence later only changes the mask and
  adds a stack; the execute logic stays as it is.

**Consequence.** Kernels must use warp-uniform control flow, for example a loop
bound that is a multiple of 32, or a branch on the warp or SM ID. All test
kernels are written that way.

### D10. Within one store, lanes commit in ascending order
**Decision.** For a store, lanes write memory in order 0 → 31. If several lanes
write the same address in one instruction, the **highest lane's value remains**.
Each lane's store also breaks any LR/SC reservation on that word (D24).

**Why.** CUDA leaves this case undefined (one of the writes wins). NEXUS picks one
fixed rule so runs are **deterministic and reproducible**: any difference
between two runs must come from the schedule we change, never from hidden
simulator nondeterminism. Atomics (D23) follow the same lane order.

### D11. Memory ordering: sequentially consistent; `fence` is a no-op
**Decision.** `fence` is accepted and does nothing. The `aq`/`rl` ordering bits
of atomic instructions are accepted and ignored.

**Why.** There is one functional memory, and each warp instruction finishes
before the next one is scheduled, so the model is already sequentially
consistent across lanes, warps and SMs. If we add a weaker memory model later
(for example a non-coherent per-SM cache, Part 8), `fence` becomes the point
where pending writes must become visible.

### D12. Errors are exceptions with full context, plus an instruction budget
**Decision.** Illegal instructions, unsupported or written CSRs, memory faults,
divergence, barrier misuse and `ebreak` all throw `SimtError` (or a subclass)
carrying the **SM ID, warp ID and PC**, and the lane for memory faults.
`run(max_instrs)` aborts kernels that never finish, and says if other warps
were waiting at a barrier at the time.

**Why.** A functional model is a debugging tool. It should stop at the first
wrong instruction with enough context to find the bug, rather than continue in
a corrupted state. The SM ID was added in milestone 2: with two SMs running the
same code, "warp 0 pc 0x8000000c" alone no longer identifies the warp. The
instruction budget stops an infinite loop, a common symptom of a broken kernel,
from hanging the test suite.

Milestone 4 adds a second channel: checker *findings* (D26, D27) are reported
without stopping the kernel, because a race does not make the next instruction
meaningless, and one run can then expose several bugs and still be compared
with the golden output.

---

## Part 4 — Scaling out: many warps and two SMs

### How a run works (`Gpu::run`)

1. `launch(entry, args)` starts every warp of every SM at `entry` (D8, D19).
2. Each step, the GPU lists the **runnable** warps: not exited, and not waiting
   at a barrier.
3. The **scheduler** picks one (SM, warp); the GPU records the pick.
4. That warp executes **one** instruction (`SimtCore::step`).
5. Repeat until every warp has exited.

### D14. Multi-warp structure, round-robin scheduling *(milestone 1; superseded by D21)*
**Decision (milestone 1).** The number of warps was configurable and `run()`
stepped active warps round-robin, one instruction each per turn. Only one warp
was tested.

**Why it was replaced.** Scheduling lived inside the core's loop, so the
interleaving could not be changed or recorded. D21 moves it into a separate,
swappable scheduler.

### D17. GPU = a set of SMs; each SM owns its warps, registers and shared memory
**Decision.** `SimtCore` models one SM. The `Gpu` class owns `num_sms` SMs plus
everything they share: instruction memory, global memory, the stack region, the
LR/SC reservations and the scheduler. Per SM: its warps (PC, thread mask,
barrier state), its register file and its shared memory.

**Why.**
- The split follows the line between *private* and *shared* state in a real
  GPU: what one SM may touch alone lives in `SimtCore`; what every SM can reach
  lives in `Gpu`. That makes the question "which data races are even
  possible, and where" visible in the class structure itself.
- `SimtCore` needed only small changes (an SM ID, a shared-memory window, and a
  `step(warp)` the GPU calls), so all milestone-1 behaviour and results carry over.

**Rejected.** One big core with `num_warps = SMs × warps`. Less code, but it has no
notion of which warps belong together, so there is nowhere to put per-SM shared
memory or a barrier scoped to one SM.

### D18. One global thread ID across the GPU; it selects the private stack
**Decision.** Every thread has a global ID
`gtid = (sm × warps_per_sm + warp) × lanes + lane`. At launch its stack pointer is
`stack_top − gtid × 8 KB`. The GPU maps one `stack` region covering every thread
of every SM. `mhartid` returns `gtid`; kernels can also compute it from the ID
CSRs (the tests and the compiled kernel do).

**Why.**
- Private stacks (D8) must stay private across SMs too: lane 0 of SM 0 and lane
  0 of SM 1 save registers at the same `sp` offset. Folding the SM into the ID
  gives every thread a distinct stack with no per-SM special case. A test
  checks all 128 threads on 2 SMs × 2 warps.
- One region keeps D5's fault checking exact: a stack overflow lands in a
  neighbour's stack or below the region, never in global data.

**Rejected.** A separate stack region per SM: each SM would need its own stack
top, which leaks the SM count into the kernel's calling convention.

### D19. Grid = one thread block per SM; the block ID is the SM ID
**Decision.** A launch starts the same kernel on every SM. Each SM runs one
thread block made of all its warps, so the block ID equals the SM ID (CSR
`0xCC2`) and the grid size equals the SM count (`0xFC2`).

**Why.**
- It is the smallest mapping that still has real **inter-SM** concurrency, the
  new kind of race milestone 2 exists for: two blocks on different SMs sharing
  global memory, which no barrier can order (only atomics can).
- Kernels index with the global thread ID and grid-stride loops, so the same
  kernel runs unchanged on 1×1, 1×4 and 2×2 configurations; the tests do this.

**Rejected (for now).** A block dispatcher with more blocks than SMs. It needs a
work queue and a block-ID register separate from the SM ID, and adds nothing to
the concurrency questions we test. Listed in Part 7.

### D20. Shared memory: a per-SM window at one fixed address
**Decision.** Addresses `0x2000_0000`–`0x2000_3FFF` (16 KB) are the shared-memory
window. A load, store or atomic in that range goes to the issuing SM's own
shared memory; every other address goes to global memory. Each SM's shared
memory is a separate `DataMemory` with the same faulting rules (D5).

**Why.**
- It gives CUDA's `__shared__` semantics: visible to every warp of one block,
  invisible to other blocks. A kernel uses one pointer and it works on every SM.
- The routing is one address-range check in the load/store path, so no new
  instruction is needed: compiled code reaches shared memory with ordinary
  `lw`/`sw`, as the clang-compiled kernel does.
- Isolation is tested, not assumed: both SMs write a different tag to the same
  shared address and the schedule interleaves them between the write and the
  read-back; each SM still reads its own tag.

**Rejected.**
- *A different shared address per SM:* every kernel would need an SM-dependent
  pointer, and a buggy kernel could silently read another block's data.
- *Separate load/store instructions for shared memory:* spends custom encoding
  space on something an address check already does, and compilers would not
  emit them without changes.

### D21. Scheduling is a swappable policy, and the schedule itself is data
**Decision.** Which warp issues next is decided by a `Scheduler` object outside
the SMs. Each step the GPU offers the runnable (SM, warp) slots, the scheduler
picks one, and that warp executes **exactly one instruction**. The GPU records
every pick. A recorded schedule has a compact text form (`s0w0 s1w0 s0w1x3`,
where `x3` means three times in a row) and can be fed back through
`ReplayScheduler`, which re-issues it step for step and raises `ScheduleError`
if a step cannot be followed. Policies so far: round-robin (default) and
replay. Command line: `--record <file>`, `--replay <file>`.

**Why.**
- **Reproducing a concurrency bug matters as much as finding it.** Once a
  buggy kernel fails under some interleaving, the recorded schedule turns that
  one-off failure into a test that fails the same way every time and can be
  traced instruction by instruction. This is the CHESS idea of controlling the
  schedule, applied at the level of SIMT warps.
- **One warp instruction is the right unit.** By D3, all lanes of a warp execute
  an instruction together, so a warp step is the smallest point at which two
  threads' memory operations can interleave. A coarser unit would hide races;
  a finer one does not exist in this machine.
- **Replay refuses to guess.** If the program or its input changed, the recorded
  schedule names a warp that cannot run; we stop with an error instead of
  quietly continuing on a different interleaving, for the same reason as D9.
- **Default order is SM-interleaved** (`s0w0, s1w0, s0w1, s1w1, …`), so under
  round-robin both SMs advance evenly, as if they ran side by side.

**Rejected.**
- *Each SM running its own warp loop:* cross-SM interleaving would be fixed by
  the loop structure, so it could not be varied or recorded.
- *Random scheduling without recording:* finds bugs but cannot reproduce them.
- *Recording only a random seed:* reproduces a run only with an identical
  scheduler implementation; an explicit schedule stays valid across scheduler
  changes and can be edited by hand to build a specific interleaving.

---

## Part 5 — ISA extensions

The principle: **use standard RISC-V wherever it already does the job, and add a
custom instruction only where RISC-V has no concept for what a GPU needs.**
RISC-V already has atomics (the A extension), so NEXUS uses them and defines
what they mean when 32 lanes issue one together. RISC-V has no notion of warps
or thread blocks, so it has no way to say "wait until every warp of this SM
gets here"; that needs a new instruction, the checked barrier.

### D22. NEXUS instructions live in RISC-V's custom-3 opcode space
**Decision.** RISC-V reserves four major opcodes for non-standard extensions
(custom-0 `0x0B`, custom-1 `0x2B`, custom-2 `0x5B`, custom-3 `0x7B`). All NEXUS
instructions use **custom-3 (`0x7B`)**, R-type layout, with `funct3` selecting
the operation. Fields an operation does not use must be zero; anything else in
the space is an illegal instruction.

| `funct3` | Instruction | Status |
|---|---|---|
| 0 | `nx.bar` — checked barrier (D25) | implemented |
| 1–7 | free (e.g. split/join reconvergence) | reserved, illegal for now |

Kernels emit it with the standard assembler, no compiler or assembler changes:
`asm volatile(".insn r 0x7B, 0, 0, x0, x0, x0" ::: "memory");`

**Why.**
- **Guaranteed free:** RISC-V promises never to assign these opcodes to standard
  instructions, so NEXUS code stays valid RISC-V for every standard extension.
- **No overlap with Vortex:** we checked the toolchain's headers; Vortex's
  extensions occupy custom-0 (thread masks, warp spawn, split/join, its
  barriers, vote/shuffle), custom-1 and custom-2. custom-3 is unused, so NEXUS
  shares no encodings with it. (RISC-V notes custom-2/3 are reserved for a
  future 128-bit base; on RV32 they are free for custom use.)
- **Unused fields must be zero** so they stay available for later versions, and
  a mistyped `.insn` fails loudly instead of being read as something else. A
  test checks three such encodings are rejected.
- The `"memory"` clobber in the `.insn` line stops the compiler from moving
  loads and stores across the barrier.

### D23. Atomics: the standard RISC-V A extension, with lane-ordered semantics
**Decision.** NEXUS implements all eleven RV32A word instructions: `lr.w`,
`sc.w`, and the AMOs `amoswap/amoadd/amoxor/amoand/amoor/amomin/amomax/
amominu/amomaxu.w`. RISC-V defines an atomic for one hart; NEXUS defines what
happens when a warp issues one:
- **Each lane's operation is indivisible** (read old value, compute, write new).
- **Lanes perform theirs one after another in ascending lane order**, so 32 lanes
  hitting one address behave exactly like 32 threads served in lane order. Each
  lane gets back the old value it saw.
- **No other warp or SM can run in between**, because a warp instruction
  completes before the next is scheduled (D21). Interleaving with other warps
  happens between warp instructions, under scheduler control.
- Atomics work on global and shared memory, must be word-aligned (else a
  fault), and `aq`/`rl` bits need no action (D11).

**Why.**
- Standard instructions mean no custom encoding, and compilers already emit them
  (`-march=rv32ima`); `__atomic_fetch_add` in C, and CUDA's `atomicAdd`, lower to
  `amoadd.w`. The clang-compiled test kernel does exactly this.
- **Lane order makes runs deterministic** and consistent with D10, so a test can
  state the exact result: all 32 lanes `amoadd` 1 to one counter, and lane *t*
  gets back *t*. Tests check this for every AMO.
- Defining per-lane indivisibility (rather than "one atomic per warp") is what
  makes a GPU-wide counter correct: 128 threads on 2 SMs each add 1 and the
  counter ends at exactly 128, with 128 distinct old values.

**Rejected.** A custom "warp-aggregated" atomic (one memory update per warp). It
could be faster on hardware, but it is a timing optimization that changes no
result, and it would spend custom encoding space.

### D24. LR/SC: one reservation per thread, shared across the whole GPU
**Decision.** `lr.w` loads a word and gives the thread a **reservation** on it;
`sc.w` stores only if the thread still holds that reservation, and writes 0 to
`rd` on success, 1 on failure. Reservations live in a `ReservationSet` owned by
the GPU and shared by all SMs. A reservation is broken by **any** write to that
word (store, AMO or successful SC) from any lane, warp or SM. Each thread holds
at most one reservation, and `sc.w` clears it whether or not it succeeds.

**Why.**
- Sharing the set across SMs makes LR/SC correct GPU-wide: a store on SM 1
  between SM 0's `lr.w` and `sc.w` must make the `sc.w` fail. A test schedules
  exactly that interleaving and checks the failure.
- Reservations are tracked per memory space, so the same address in two SMs'
  shared memories never interferes.
- **A consequence worth knowing:** when all 32 lanes of a warp `lr.w`/`sc.w` the
  same word, lane 0's `sc.w` succeeds and breaks everyone else's reservation, so
  lanes 1–31 fail. A typical retry loop (`bnez rc, retry`) would then branch
  differently per lane, which is divergence (D9). That is why the AMOs, not
  LR/SC loops, are the right primitive for SIMT code on NEXUS, and why
  reconvergence is the natural next extension. LR/SC works as expected when
  lanes use different words.

**Rejected.** A per-SM reservation set: simpler, but a store from another SM
would not break the reservation, so `sc.w` could succeed on stale data.

### D25. `nx.bar`: a checked barrier whose identity is its PC
**Decision.** `nx.bar` (custom-3, `funct3 = 0`, no operands) synchronizes all
warps of one SM, i.e. one thread block (D19).
- A warp that executes `nx.bar` stops and waits **at that PC**; it is no longer
  offered to the scheduler.
- When every warp of the SM is waiting, all are released together and continue
  after the `nx.bar`.
- It is **checked**. NEXUS raises `BarrierError`, naming the warps and PCs, when:
  - **Barrier divergence:** a warp arrives at an `nx.bar` while another warp of
    the same SM waits at a *different* `nx.bar` (different PC).
  - **Deadlock:** a warp arrives while another warp of the SM has already
    exited, or a warp exits while others wait. Either way the waiting warps
    could never be released.
  - **Partial warp:** `nx.bar` executed with some lanes inactive. Today this
    cannot happen: a lane-dependent branch already stops the kernel (D9) before
    any warp could reach a barrier with only some lanes active. The check is a
    safeguard for when divergence support (split/join, Part 8) is added, so it
    has no test kernel; every other rule does.
- Errors are reported the moment they become certain, not after a timeout.
- Memory: everything written before the barrier is visible after it (the model
  is sequentially consistent, D11).

**Why.**
- **RISC-V has no barrier for thread groups.** `fence` only orders one hart's
  memory operations; nothing in the standard ISA makes warps wait for each
  other. This is the one place a custom instruction is genuinely needed.
- **The PC as identity removes operands.** Barriers in other designs take a
  barrier ID and a participant count; a wrong ID or count is itself a bug
  source. In NEXUS the participants are always the warps of the block and the
  barrier is the instruction itself, so there is nothing to get wrong, and any
  mismatch between warps is detectable.
- **The barrier is also a bug detector.** Barrier divergence and barrier
  deadlocks are classic GPU bugs (GPUVerify proves their absence statically).
  On real hardware they hang or misbehave silently; on NEXUS they are reported
  with the warps and PCs involved. This fits the project's purpose: finding
  concurrency bugs, not just running code.
- Tests show the barrier does real work: in the exchange kernel, warps arrive
  at very different times; with `nx.bar` every thread reads its neighbour's
  value correctly, and with `nx.bar` replaced by a `nop` the result is wrong.

**Rejected.**
- *Barrier ID + warp count operands:* more flexible (sub-block barriers), but it
  moves correctness onto the programmer and adds no capability our workloads
  need.
- *Detecting deadlock by timeout:* a hang that ends in "limit exceeded" says
  nothing about the cause; checking at arrival and exit names the warps.
- *Counting exited warps as arrived* (some hardware does this): convenient, but
  it hides early-exit bugs, which is the opposite of what a validation tool
  should do.

---

## Part 6 — Finding bugs: detectors, schedules and the kernel corpus

This part is where the two papers of the literature survey become machinery.
**Simulee** (Wu et al., ICSE 2020) models every thread's memory accesses and
derives three classes of CUDA synchronization bug from that model: data races,
barrier divergence, and redundant barriers. **CHESS** (Musuvathi et al., OSDI
2008) controls the thread schedule so bugs that hide in rare interleavings can
be exposed and reproduced. NEXUS implements both ideas *inside the machine*, on
the real compiled RISC-V binary: the checker (D26, D27) is the memory model,
the schedulers and recorded schedules (D21, D28) are the schedule control, and
the kernel corpus (D31) measures how well the two work together.

### How a corpus run works

1. Load a kernel binary compiled by stock clang; the host writes its inputs into
   per-buffer allocations (D29) and computes the **golden output on the CPU**.
2. Run it under a scheduler (round-robin, a seeded random schedule, or a delay
   schedule). Every issued warp instruction is recorded (D21).
3. During the run, every lane's load, store and atomic goes to the checker.
4. At the end, collect two independent verdicts:
   - **Output vs. golden:** did this interleaving compute the right answer?
   - **Detectors:** errors (fault, divergence, barrier misuse) and findings
     (race, uninitialized read, redundant barrier).
5. Replay the first failing run from its recorded schedule and confirm the same
   verdicts come back.

### D26. Race detection: happens-before over warps, inside the machine
**Decision.** The checker keeps a **vector clock per warp**. Order between warps
comes from exactly two things:
- an `nx.bar` release joins the clocks of every warp of that SM;
- an **atomic** on a word *acquires* that word's clock and *releases* into it,
  so a flag set with an atomic orders the setter's earlier writes before the
  reader's later reads (message passing).

Each memory word remembers its last write and its last read per warp. An access
is a **race** if it conflicts with a remembered access from a different warp (at
least one is a plain write; two atomics never race) and the vector clocks do not
order the remembered one before it. Each race is reported once per pair of PCs,
with both accesses' SM, warp, lane, PC and step, and a count of occurrences.

Two related findings:
- **Intra-warp write conflict:** several lanes of one store instruction write the
  same word (D10 makes the result deterministic, but it is still a race in the
  program). Reported with the lanes and whether the values were equal.
- **Redundant barrier** (Simulee's third class): the checker logs its whole
  input (every access and release). After a race-free run it re-analyses that
  same log once per barrier PC, *as if that barrier ordered nothing*. If no new
  race appears, the barrier was not needed in that execution. The corpus runner
  reports a barrier redundant only if this holds in **every** run, because one
  run in which removing it creates a race proves it is needed.

**Why.**
- **It finds races even when the output is right.** A race only corrupts the
  result when the unlucky interleaving happens; the checker sees that the two
  accesses were *unordered*, which is true in every interleaving. In the corpus,
  the reduction without its barrier gave a wrong answer in 9 of 25 runs, but the
  race was reported in 25 of 25.
- **Warp granularity is exact here:** lanes of a warp execute in lockstep (D3), so
  accesses by the same warp are always ordered by program order; only different
  warps can race (plus the intra-warp same-instruction case, handled separately).
- **Atomics as acquire/release** is what makes correct cross-SM code pass:
  without it, the correct message-passing kernel would be flagged.
- **Counterfactual redundancy** asks the real question ("would removing this
  barrier create a race?") instead of guessing from the code layout.

**How the design got here (worth telling).** The first version credited a
barrier only for conflicting pairs inside one SM. On the corpus, the *correct*
message-passing kernel was then reported as having a redundant barrier: its
producer barrier is needed only transitively (it orders warp 1's data writes
before warp 0's atomic flag, which the consumer on the other SM relies on). The
counterfactual re-analysis replaced that rule, and two further refinements
followed from the results: redundancy is judged only on race-free executions,
and only if it holds in all runs. Afterwards: 0 false alarms on the clean kernels.

**Rejected.**
- *Running a separate interpreter of the program, as Simulee does on LLVM
  bytecode:* NEXUS checks the actual RISC-V binary the compiler produced, on the
  machine that defines its semantics, so what is checked is what runs.
- *Locksets (Eraser-style):* GPU kernels synchronize with barriers and atomics,
  not locks.
- *Reporting only wrong outputs:* misses most schedule-dependent bugs (see
  results).

### D27. Uninitialized reads
**Decision.** Every data-memory byte has an "initialized" bit, set by kernel
stores, atomics and host writes. A load (or atomic) of any byte not yet written
is reported as an **uninitialized read** finding. Shared memory starts fully
uninitialized at launch, matching CUDA, where `__shared__` memory has no
defined initial value.

**Why.** It covers a bug class that is neither a race nor a fault: reading a slot
nobody wrote, often from an index off by one *inside* the buffer. It is cheap,
since NEXUS sees every store. It also found three mistakes in our own
hand-written tests (counters and a shared accumulator that were never
initialized), which were fixed.

### D28. Random and delay schedulers
**Decision.** Two more policies behind the scheduler interface (D21):
- **Random(seed):** picks uniformly among runnable warps using `std::mt19937`
  and `rng() % n`. The generator's output is fixed by the C++ standard, and the
  modulo avoids `std::uniform_int_distribution`, whose algorithm differs between
  standard libraries, so a seed gives the same schedule on every platform.
- **Delay(victim, start, length):** round-robin, but one chosen warp is held back
  for a window of steps unless nothing else can run. This is the CHESS-style
  "make one thread slow" experiment.

Both are recorded like every run, so any failure they expose can be replayed.

**Why.** Round-robin alone is too regular: it advances all warps evenly, which
hides bugs that need one warp to run ahead. In the corpus, the missing-barrier
reduction never produced a wrong answer under round-robin, in either
configuration, but did under 6 of the 20 random seeds in each. (The race
checker reports that bug under every schedule, round-robin included, D26.)

**Rejected (for now).** PCT (Burckhardt et al., ASPLOS 2010), a randomized
priority scheduler with a probabilistic bug-finding guarantee. With strict
priorities, a spin-waiting warp (the message-passing consumer) can starve the
producer forever, turning a correct kernel into a "hang". Making PCT fair for
spin loops is listed as future work.

### D29. Per-buffer allocations with guard gaps
**Decision.** `Gpu::alloc(name, bytes)` maps each buffer as its **own region**
starting at `0x3000_0000`, followed by an unmapped guard gap of at least 4 KB.
The corpus allocates every input and output this way.

**Why.** With one big global region (D5), writing one element past a buffer lands
silently in the next buffer. With a region per buffer, the same off-by-one is an
immediate fault naming the lane, PC and address, like a memory checker. In the
corpus, `vecadd-oob-yes` faults on lane 31 of the last warp at the first address
past the output buffer, in every run.

### D30. `nexus_kernel.h`: the kernel programming interface
**Decision.** Kernels are plain C, compiled by stock clang
(`--target=riscv32 -march=rv32ima -O2 -ffreestanding -nostdlib`) and linked
with `kernel.ld`, which places the kernel function at `0x8000_0000`. A small
header gives them familiar names, each a macro for one NEXUS mechanism:

| Name in kernels | NEXUS mechanism | Decision |
|---|---|---|
| `threadIdx.x` | warp ID × lanes + lane, from ID CSRs | D7 |
| `blockIdx.x`, `gridDim.x` | SM ID, number of SMs | D19 |
| `blockDim.x` | warps per SM × lanes | D7 |
| `__syncthreads()` | `nx.bar` via `.insn` | D22, D25 |
| `atomicAdd`, `atomicExch`, `atomicLoad` | `amoadd.w`, `amoswap.w`, `amoor.w` with 0 | D23 |
| `nx_shared(T)` | per-SM shared window `0x2000_0000` | D20 |

**Why.**
- There is **no runtime** behind the header and nothing from CUDA; the names are
  borrowed only so kernels read familiarly, and every one maps to a decision
  in this document.
- Kernels are C rather than C++ because they run with no startup code or
  runtime support (D8); C compiles to exactly the code written.
- **Code only:** NEXUS loads a kernel binary into instruction memory (D4), so a
  kernel cannot use static data (constant tables, globals). The build script
  rejects any kernel whose binary contains a data section.

### D31. Evaluation method: a corpus of clean kernels and buggy twins
**Decision.** 21 small kernels in 9 patterns. Each pattern has a correct kernel
(`-no`) and buggy twins (`-yes`) labelled with the bug they contain, following
common practice in race-detector benchmarks (e.g. the labelled correct/buggy
suites Indigo and DataRaceBench). The labels follow Simulee's classes (race,
barrier divergence, redundant barrier) plus the classes a functional model adds
(out-of-bounds, uninitialized read, barrier deadlock, control divergence,
intra-warp write conflict).

| Pattern | Clean | Buggy twins (label) |
|---|---|---|
| map (vecadd) | ✓ | off-by-one write (oob) |
| reduce (shared-memory tree) | ✓ | missing barrier (race) · duplicated barrier (redundant_barrier) |
| hist (16 bins) | ✓ atomic | plain read-modify-write (race) |
| accum (one total per warp) | ✓ atomic | plain `+=` by all 32 lanes at once (intra_warp_write) |
| stencil (1-D, 4 rounds) | ✓ | missing second barrier (race) |
| matmul (tiled, 16×16) | ✓ | missing barrier after tile load (race) |
| exchange (uneven warps) | ✓ | barrier in warp-dependent branch (barrier_divergence) · warp 0 exits early (barrier_deadlock) · neighbour index not wrapped (uninit_read) |
| msgpass (between SMs) | ✓ | flag set before data (race) |
| simt limits | — | lane-dependent loop (divergence) · per-lane spinlock (divergence) |

Every kernel runs on two configurations (1 SM × 4 warps and 2 × 2; message
passing uses 2 × 2 and 2 × 4; the accumulator also runs on 1 × 1, to show its bug
needs no scheduling at all) under round-robin, 20 random seeds, and one delay
schedule per warp. Metrics per kernel and configuration: runs in which the
labelled bug was **detected**, runs with **wrong output** against the CPU golden
reference, **other categories** reported, and whether the first failing run
**replays** identically. A clean kernel passes only with no finding, no error
and correct output in every run.

Each detector reports its own category: an intra-warp write conflict is
`intra_warp_write`, not folded into `race`. That is why `hist-rmw` lists
`intra_warp_write` as an *other* category: lanes of one warp that hit the same
bin collide inside the instruction, besides racing with other warps.

**Why.** Pairs isolate exactly one bug each, so a detection can be attributed.
Small kernels let every one run hundreds of times. Diversity is in *bug classes*,
not applications, because the question is what NEXUS can catch.

### D32. Every report names a line of C (source-line attribution)
**Problem.** After D26–D31 every report already said *who* (SM, warp, lane),
*when* (scheduler step) and *where in the machine* (PC, address). But a PC such
as `0x80000078` means nothing to the person who wrote the kernel: to act on a
race they have to open the disassembly and work back to their C. Simulee and
CUDA tools report source lines; ours should too.

**Decision.** The kernel build emits one more file next to each binary, a
*line table* `<kernel>.lines`, and the simulator loads it if present. Each row
is one instruction:

```
0x80000078	sum-nobar-yes.c:9	s[tid] = acc;
```

- **Build side** (`kernels/build_corpus.sh`): compile with `-g` so clang emits
  DWARF line information; list every instruction address from the disassembly;
  ask `llvm-addr2line` for the file and line of each; append the text of that
  line from the source file. The ELF (and its DWARF) is then discarded.
- **Simulator side** (`source_map.{h,cpp}`): `SourceMap` is a `pc → (file:line,
  text)` hash table. `Gpu::load_source(path)` fills it; the GPU hands a pointer
  to the checker and to every SM, so **every** report gets the line: races
  (both accesses), intra-warp write conflicts, uninitialized reads, redundant
  barriers, memory faults, illegal instructions, divergence, and both barriers
  in a barrier-divergence or deadlock error.
- The corpus runner and `nexus -b k.bin` look for `k.lines` automatically.
  With no line table (hand-assembled tests, binaries built elsewhere) reports
  fall back to PCs only — nothing else changes.

A race now reads:

```
race (write-read) on shared(sm 0) 0x20000080, not ordered by a barrier or an atomic:
    first: sm 0 warp 1 lane 0 pc 0x80000078 (step 261)   sum-nobar-yes.c:9  s[tid] = acc;
    then:  sm 0 warp 0 lane 0 pc 0x800000ac (step 304)   sum-nobar-yes.c:12  if (warp % (2 * step) == 0) s[tid] += s[tid + step * lanes];
```

**Why this design.**
- *`-g` does not change the program.* We checked: every `.bin` built with `-g`
  is byte-identical to the one built without it. Debug information lives in
  non-loaded ELF sections, which `objcopy -O binary` drops. So adding source
  lines cannot change any result in Part 7.
- *A text table instead of parsing DWARF in the simulator.* DWARF line programs
  are a small state machine with many versions; `llvm-addr2line` already
  implements them. Doing the lookup once at build time keeps the simulator
  free of an ELF/DWARF dependency (consistent with loading raw binaries,
  D30), and the table is human-readable — you can `grep` it.
- *Attribution is optional and read-only.* The simulator never needs the table
  to execute; it only decorates messages. A missing or stale table cannot
  change behaviour.
- *One table per binary, keyed by exact PC.* No address ranges or nearest-match
  guessing: every instruction in `.text` has its own row, so a lookup is exact.

**Limits.** At `-O2` the compiler moves and merges code, so a line is "the line
the compiler attributed this instruction to"; occasionally that is a loop
header rather than the statement inside it. Some instructions belong to no line
at all (DWARF line 0: prologue, spills, code shared by several statements);
the table leaves them out rather than guess, and a report at such a PC shows
the PC only. The table records whichever file DWARF names, so code from an
inline function in a header would point at the header; today every helper in
`nexus_kernel.h` is a macro, so all rows point into the kernel itself.

### D33. Every run can be exported as a trace
**Problem.** A report says *that* a race happened and where. To understand a
schedule-dependent bug — and to explain it in a presentation — you want to *see*
the run: which warp issued when, who wrote each word last, when warps waited at
a barrier, and why one schedule gave the right answer and another did not.

**Decision.** A `Tracer` (`trace.{h,cpp}`) records one run and writes it as one
JSON file (`format: nexus-trace-1`). Turn it on with `Gpu::start_trace()`; from
the command line, `nexus -b k.bin ... --trace t.json`. The corpus runner writes
traces automatically to `results/traces/` (with an `index.json`):

| Kernel kind | Traces written per configuration |
|---|---|
| clean (`-no`) | `_run`: the round-robin run |
| buggy, some run gave wrong output or an error | `_fail`: the first such run; `_pass`: the first run whose output was correct, if any |
| buggy, output always correct (e.g. a redundant barrier) | `_detected`: the first run that reported the bug |

Each traced run is a **replay** of the recorded schedule (D21), so the trace is
exactly the run the table counted. What a trace holds:

- **steps** — one entry per issued warp instruction, in order (this *is* the
  schedule): SM, warp, PC, lane mask, barrier event (arrived and waits / arrived
  last and released everyone / exited), and its memory accesses: kind, address
  space, and per lane the address and value. Addresses that form
  `base + stride × k` are stored as `{b, s}` — almost every access is like that —
  which keeps all 51 traces of the corpus at about 4 MB.
- **program** — every PC that ran: disassembly, `file:line`, source text (D32).
- **regions** and **init** — shared memories and buffers, and every word the
  host had written before the kernel started (so the viewer knows the starting
  values and which words are uninitialized).
- **findings** with **hits** — every finding, and every *occurrence* of it:
  step, word, and both parties of a race (SM/warp/lane of each, and the step of
  the earlier access). The checker already keeps the first occurrence's text
  per finding (D26); for the trace it now also keeps the list of occurrences
  (capped at 20 000).
- **outcome** — finished or stopped (with the error), and the output compared
  with the CPU golden reference: expected and actual words.

**Why this design.**
- *Recording cannot change the run.* The tracer only observes: the GPU calls it
  before and after each warp instruction, the SM calls it once per lane access,
  and nothing it does feeds back. With tracing off the hooks are a null-pointer
  test. The corpus runner checks this every time: each traced replay must give
  the same schedule, detector verdicts and output as the run it records (it
  reports `traced replays differing from their run: 0`).
- *The checker does not know the trace exists.* It keeps its list of
  occurrences as plain data; the tracer reads it after the run. The detectors
  stay independent of how their results are shown.
- *Atomics record their operand, not the new value.* The viewer recomputes the
  value after each `amoadd`/`amomax`/… from the previous value and the
  instruction (the same definition as D23). That keeps the SM's atomic path
  untouched; a trace is self-consistent because the starting values are in it.
- *JSON, one file per run.* Readable, diffable, loads in any browser, and any
  other tool (a Python notebook, a test) can use it too.
- *A cap, not a crash.* Traces stop recording after 200 000 steps and say so
  (`truncated`), so a hang caught by the instruction limit still gives a
  (partial) trace.

### D34. The trace viewer
**Decision.** `viewer/nexus_viewer.html` is one HTML page with no libraries and
no server: open it, choose trace files (or drop them on the page), and it shows
one run or two side by side. `./nexus <kernel or folder>` checks those kernels and
writes `results/<name>/viewer.html`, a copy of the viewer with that run's traces
embedded (failing runs first), and opens it: one file, no server, offline.
`./nexus all` does the same for the whole corpus.

Per run (a *pane*):
- **Warp timeline** — one row per warp, one column per step. Exactly one cell
  per column is filled: that is the schedule. Colour = what the instruction did
  (compute, load, store, atomic, `nx.bar`); hatched band = waiting at a barrier;
  dashed green line = a barrier release; red ▼ = an access that took part in a
  race or read uninitialized memory; ✕ = where an error stopped the run. Zoom
  with Ctrl+wheel or the buttons; click to move the cursor; ←/→ step; space plays.
- **This step** — the instruction under the cursor: warp, PC, disassembly, line
  of C, active lanes, and the memory it touched with the values.
- **Kernel source** — the lines that produced code, with the current one
  highlighted; selecting a finding marks its lines.
- **Memory at this step** — every word of shared memory and of the buffers the
  kernel touched, as it is *at the cursor*: value, coloured by the warp that last
  wrote it; hatched = never written; outlined = touched at this step; red border
  = has raced. Hovering shows the word's recent history.
- **Findings** — wrong output (with the differing words), the error, and every
  finding with its source-attributed text. Clicking a finding jumps to its first
  occurrence and draws an arc between the two racing accesses; clicking again
  steps through the occurrences.

Two runs: picking a `_fail` trace opens its `_pass` partner next to it. A
banner states both outcomes and where the schedules first differ; cursors can
be linked.

**Why this design.**
- *The timeline is the schedule.* Our central idea is that the scheduler is the
  only source of nondeterminism (D21); a picture with one filled cell per step
  makes that literal, and two such pictures side by side show exactly what
  differs between a passing and a failing run.
- *Memory as of the cursor, not as of the end.* Races are about *when*. For the
  missing barrier in the reduction (`sum-nobar`) the failing pane shows, at the
  racing read, warp 2's slot still hatched — warp 0 reads a partial sum that does
  not exist yet; in the passing pane the same slot is already filled because
  warp 2 happened to run first. The race is flagged in both.
- *Offline, single file, no build step.* It has to work in a lecture room and in
  a viva without network, and it must not add a toolchain to the project.
- *Colour never carries meaning alone.* Warp colours come from a categorical
  palette designed to stay distinguishable with colour-vision deficiency; every colour has a legend and a
  tooltip, and problems also use a shape (▼, ✕) and a label.

**Limits.** The memory view shows words the kernel touched, not whole regions
(an untouched 16 KB window would be noise). Private stack traffic appears in
the step inspector but not in the memory view, since no other thread can see it.

---

## Part 7 — Verification and corpus results

Run with `nexus` (no arguments). **All 22 test groups pass**, and the code
builds warning-free with `-Wall -Wextra`. Since milestone 4 every test of a
correct program must also produce **zero checker findings**, and the tests of
deliberately buggy runs must produce the expected ones.

### Milestone 1 — one warp

| Test | What it proves |
|---|---|
| **vecadd** | 32 lanes run one instruction stream on different data; ID CSRs; per-lane loads/stores; 100% lane utilization |
| **saxpy grid-stride loop** (N = 128) | Uniform backward branches, `mul`, signed arithmetic, 4 elements per lane |
| **call + per-thread stack** | `jal`/`jalr` calls and returns, private stacks (D8), kernel ends by returning |
| **ISA corner cases** | Byte/halfword sign and zero extension, `x0` ignores writes, divide-by-zero and overflow rules, arithmetic shift |
| **error detection** | Divergent branch reported with taken mask `0x0000ffff`; unmapped store reported with lane and address; infinite loop stopped |

In milestone 2 the vecadd, saxpy and call kernels were generalized to compute
the full global thread ID (D18), so one kernel runs on every configuration.
Their single-warp instruction counts therefore grew (vecadd 10 → 18 warp
instructions, saxpy 52 → 64, call 18 → 26); results are unchanged.

### Milestone 2 — warps and SMs

| Test | Config | What it proves |
|---|---|---|
| **multi-warp vecadd** | 1 SM × 4 warps | Warp ID selects each warp's slice; 128 elements |
| **multi-warp saxpy** | 1 × 4 | Four warps share one grid-stride loop, interleaving round-robin |
| **2-SM vecadd** | 2 × 2 | SM ID enters the global ID (D18); both SMs write one array; 36/36 instructions per SM |
| **2-SM saxpy** | 2 × 2 | Grid-stride loop across SMs; both SMs advance evenly |
| **2-SM call + stack** | 2 × 2 | All 128 threads keep private stacks across SMs |
| **shared memory is per SM** | 2 × 1 | Same shared address, different data per SM (D20) |
| **schedule record + replay** | 2 × 2 | 160-step schedule round-trips through text; replay reproduces schedule and output; a tampered schedule is rejected (D21) |
| **2-SM error names the SM** | 2 × 2 | A fault only on SM 1 is reported as `sm 1 …` (D12) |

### Milestone 3 — atomics and the checked barrier

| Test | Config | What it proves |
|---|---|---|
| **atomic counter** | 2 × 2 | 128 threads `amoadd.w` one counter: final value 128, 128 distinct old values, lanes of the first warp get 0–31 in order (D23) |
| **AMO operations** | 1 × 1 | All AMOs with 32 lanes on one word: exact final values and per-lane old values, signed vs unsigned min (D23) |
| **LR/SC reservations** | 1 × 1, 2 × 1 | Own words: all succeed; one word: only lane 0 succeeds; SC without LR fails; a store from SM 1 between SM 0's LR and SC makes it fail (D24) |
| **nx.bar exchange** | 1 × 4 | Warps arriving at very different times exchange data correctly; without the barrier the result is wrong (D25) |
| **nx.bar exchange per SM** | 2 × 2 | Barriers are per SM: 2 releases, each SM synchronizes independently |
| **nx.bar in a loop** | 1 × 4 | 5 rounds × 2 barriers = 10 releases; every lane sees exactly round × 128 after each barrier |
| **nx.bar misuse detected** | 1 × 2 | Barrier divergence; deadlock (arrive after exit); deadlock (exit while waiting) — each reported with warps and PCs |
| **custom-3 opcode space** | 1 × 1 | Unassigned `funct3`, nonzero `rd`, nonzero `funct7` are illegal; `0x0000007B` decodes as `nx.bar` (D22) |

### Milestone 4 — detectors and schedulers (unit level)

| Test | What it proves |
|---|---|
| **nx.bar exchange** (with and without the barrier) | With `nx.bar`: correct output and zero findings. Without it: wrong output, and the checker reports the races and uninitialized reads (D26, D27) |
| **LR/SC reservations** (cross-SM part) | The deliberately racy store from SM 1 is reported as a race |
| **random and delay schedulers** | Same seed gives an identical schedule, different seeds differ; the delayed warp issues nothing during its window (D28) |
| **every clean test** | Zero findings — this rule found three uninitialized counters in our own earlier tests (D27) |

### Kernel corpus results (`./nexus all`)

1096 runs (21 kernels × 2–3 configurations × about 25 schedules), about 2 seconds.

**All 13 buggy kernels detected, in every run of every configuration. 0 false
alarms on the 8 clean kernels. Every first failure replays identically from
its recorded schedule.**

| Buggy kernel | Label | Detected | Wrong output (runs that finished) |
|---|---|---|---|
| `vecadd-oob` | oob | 50/50 | — (faults) |
| `sum-nobar` | race | 50/50 | 17/50 |
| `sum-extrabar` | redundant_barrier | 50/50 | 0/50 (output is correct) |
| `hist-rmw` | race | 50/50 | 50/50 |
| `accum` | intra_warp_write | 72/72 | 72/72 (also with a single warp) |
| `stencil-nobar2` | race | 50/50 | 48/50 |
| `matmul-noloadbar` | race | 50/50 | 15/50 |
| `exchange-divbar` | barrier_divergence | 50/50 | — (error) |
| `exchange-exit` | barrier_deadlock | 50/50 | — (error) |
| `exchange-uninit` | uninit_read | 50/50 | 50/50 |
| `msgpass-flagfirst` | race | 54/54 | 51/54 |
| `lanebranch` | divergence | 47/47 | — (error) |
| `spinlock` | divergence | 47/47 | — (error) |

What the numbers show:
- **Testing outputs alone misses most schedule-dependent bugs.** The missing
  barrier in the reduction gave a wrong answer in only 17 of 50 runs, and in the
  tiled matrix multiply in 15 of 50; the race checker reported both in every run.
  A redundant barrier never changes the output at all.
- **Not every bug needs a bad schedule.** The accumulator's `+=` is wrong in
  every run, including with one warp and therefore no scheduling at all: the
  32 lanes of one instruction read the same old value and only one store
  survives. That bug comes from lockstep (SIMD) execution itself, and the
  intra-warp check reports it at the instruction.
- **Errors are deterministic, races are not.** Barrier misuse, faults and
  divergence are caught at the first instruction in every schedule; races
  depend on the interleaving for their *effect* but not for their *detection*.
- **Buggy kernels often show secondary symptoms** (listed as "other categories"
  in `results/corpus_results.md`): a missing barrier also produces uninitialized
  reads, because the fast warp reads a slot before its owner writes it.

Full per-configuration table, the first detection message for every kernel
(each naming the file, line and source text of the instructions involved, D32),
golden outputs and failing schedules: `results/`. Rebuilding the kernels with
`-g` for D32 left every binary byte-identical, so these numbers are unchanged.

### Checks against a real compiler

- **Encodings:** 34 instructions (all base formats, all of RV32A, `nx.bar`) are
  bit-identical between our test assembler and LLVM's assembler.
- **Compiled C kernel, milestone 1:** compiled with
  `clang --target=riscv32 -march=rv32im -O1`, linked at `0x8000_0000`, run with
  `nexus -b`: all 32 lanes correct, kernel ends by returning.
- **Compiled C kernel, milestone 3** (`kernels/atomic_barrier.c`): uses
  `__atomic_fetch_add` (compiled to `amoadd.w`), shared memory through an
  ordinary pointer, and `nx.bar` through `.insn`. Built with
  `clang --target=riscv32 -march=rv32ima -mabi=ilp32 -O1 -ffreestanding -nostdlib`,
  `ld.lld -Ttext=0x80000000 -e kernel`, `llvm-objcopy -O binary`, run with
  `nexus -b kernel.bin --sms 2 --warps 2 --dump 0x10000100 128`: counter = 128,
  2 barrier releases, all 128 exchanged values correct. LLVM's disassembler
  prints `nx.bar` as `<unknown>`, which is expected: the instruction is ours, yet
  the stock assembler emitted it through `.insn`.

---

## Part 8 — Limitations, next steps and stretch goals

| Item | Plan |
|---|---|
| PCT scheduler | Probabilistic priority scheduling (D28), made fair for spin-wait loops |
| Races are judged per execution | The checker reports races in the executions it sees; a race on a path no schedule reaches is not found. Many schedules per kernel mitigate this |
| Kernels in CUDA-style C, not CUDA | Real CUDA would need a CUDA front end and runtime; the kernel interface (D30) maps the same concepts onto NEXUS directly |
| Divergent branches abort (D9) | Stretch: reconvergence through `split`/`join` in custom-3 (`funct3` 1–2) or an implicit reconvergence stack |
| Non-coherent per-SM L1 cache | Stretch: model stale reads between SMs until a `fence` or atomic, which would give `fence` real meaning (D11) and expose a real class of GPU bugs |
| One block per SM (D19) | Block dispatcher with a separate block-ID CSR, only if a workload needs more blocks than SMs |
| Raw binaries only (`-b`), code only (D30) | ELF loader: `.text` into instruction memory, `.data` into global memory, which would also allow static data in kernels |
| No floating point | F extension, if a workload needs it |

---

## Part 9 — Questions to expect, with short answers

**Why a functional model and not a cycle-accurate one?** Our questions are about
correctness: does the kernel compute the right result, and does it under every
interleaving? Timing does not change those answers, and leaving it out keeps
the model small enough to extend and explain (D1).

**What is the difference between SIMT and SIMD here?** SIMT is how the programmer
sees it: each thread is a scalar program with its own registers, stack and ID.
SIMD is how the machine runs it: one fetch and one decode drive 32 lanes under a
mask (D2, D3).

**How does a thread know which element to work on?** It reads its IDs with
standard `csrr` instructions (lane, warp, SM, counts) and computes its global ID
(D7, D18).

**What happens on a divergent branch?** NEXUS detects it and stops with the taken
and active masks. Running both sides needs reconvergence, which is a stretch
goal; silently following one side would give wrong answers (D9).

**Why do several lanes writing the same address give the highest lane's value?**
We fixed the order so runs are deterministic; CUDA leaves it undefined (D10).

**Why two SMs, and why not more?** Two is the smallest number with true
inter-SM concurrency: blocks on different SMs share global memory but cannot
use a barrier, so only atomics order them. More SMs repeat the same behaviour;
the count is a parameter (D17, D19).

**How is shared memory kept private to an SM?** The address window is the same on
every SM, but each SM's loads and stores in that window go to its own memory
(D20). A test writes different values to the same shared address on both SMs.

**What is new about your scheduler?** It is a separate, swappable policy at
warp-instruction granularity, and every run's schedule is recorded as data, so
any interleaving that exposes a bug can be replayed exactly; replay refuses to
continue if the program no longer matches (D21).

**Why use RISC-V atomics instead of your own?** They already exist and compilers
emit them. What we designed is their meaning for 32 lanes: per-lane
indivisible, lane order 0–31, no other warp in between (D23).

**Why does an LR/SC retry loop not work well on a warp?** All 32 lanes reserve
the same word; lane 0's `sc.w` succeeds and breaks the others' reservations, so
the retry branch diverges. AMOs avoid this (D24).

**Why a custom barrier, and why is it different?** RISC-V has no instruction that
makes thread groups wait for each other; `fence` only orders memory. Our barrier
has no operands, uses its PC as its identity, and reports barrier divergence
and deadlocks with the warps involved, instead of hanging (D25).

**How do you emit a custom instruction without changing the compiler?** With the
standard assembler's `.insn` directive in custom-3 opcode space (D22). LLVM
assembles it without knowing what it means, and its disassembler prints it as
`<unknown>`.

**How much of this comes from Vortex?** Only the compiler toolchain and a few
constants (start address, stack layout, ID CSR numbers) so compiled code runs
unchanged. No simulator code, and no instruction encodings: Vortex's extensions
use custom-0/1/2, ours custom-3 (D6, D7, D16, D22).

**How do you know the simulator is right?** 22 test groups with exact expected
results, including negative tests that must fail; encodings bit-identical to
LLVM's assembler; clang-compiled kernels that produce correct results on 1
and 2 SMs; and a corpus of 21 kernels checked against CPU golden references
(Part 7).

**How does race detection work?** Each warp has a vector clock; barriers and
atomics are the only things that order warps. Every word remembers its last
write and reads; a conflicting access from another warp that the clocks do not
order is a race (D26).

**Why report a race if the output was correct?** Because the output was correct
only for that interleaving. The reduction with a missing barrier was right in 33
of 50 runs; the race was there in all 50 (Part 7).

**How do you know there are no false alarms?** Every correct kernel runs about 50
times across two configurations and many schedules and must produce no finding
and the golden output each time; all 7 do. One false alarm appeared during
development (message passing) and led to the counterfactual redundancy check
(D26).

**What is a redundant barrier and how do you find it?** A barrier whose removal
creates no race. The checker re-analyses the same execution as if that barrier
did nothing, and reports it only if that holds in every run (D26).

**What are Simulee and CHESS to this project?** Simulee's memory-access model and
bug classes are the checker (D26); CHESS's controlled, reproducible scheduling
is the scheduler interface with recorded schedules (D21, D28).

**The simulator runs raw binaries — how does it know the C line?** The build
asks `llvm-addr2line` for the line of every instruction and writes a small
`pc → file:line + text` table next to the binary; the simulator loads it and
uses it only to print messages. `-g` leaves the binary byte-identical, so it
cannot affect results (D32).

**How do you know the viewer shows what really happened?** It draws a trace,
and the trace is recorded from a replay of the exact schedule the results table
counted (D21, D33). The tracer only observes, and the corpus runner checks that
every traced replay reaches the same verdicts and output as the original run. Values after atomics are recomputed from the trace with the
same rules as the SM (D23).

**Why show a passing and a failing run side by side?** Because the passing run
is the dangerous one: its output is correct, so testing outputs would accept
the kernel. The viewer shows the same race flagged in both, and where the two
schedules first differ (D34).

**Is every detector actually tested?** Yes, each by a planted bug in the corpus:
races (five kernels), intra-warp write conflict (`accum-yes`), uninitialized
read, redundant barrier, out-of-bounds, barrier divergence, barrier deadlock and
control divergence. The one exception is the partial-warp barrier rule, which
cannot fire while lane divergence stops the kernel first; it is a safeguard for
split/join (D25, D31).

---

## Index of decisions

| ID | Decision | Part |
|---|---|---|
| D1 | Functional model, not cycle-accurate | 1 |
| D2 | Warp = 32 threads, one PC, thread mask | 3 |
| D3 | Decode once per warp, execute per lane | 3 |
| D4 | Separate instruction and data memories | 2 |
| D5 | Named data regions; anything else faults | 2 |
| D6 | Address map matches the toolchain | 2 |
| D7 | Thread identity via standard CSR reads | 3 |
| D8 | Kernel launch ABI | 3 |
| D9 | Divergence detected and reported | 3 |
| D10 | Lanes commit stores in ascending order | 3 |
| D11 | Sequentially consistent; `fence` no-op | 3 |
| D12 | Errors with full context; instruction budget | 3 |
| D13 | ISA subset: RV32IMA + Zicsr + NEXUS | 2 |
| D14 | Round-robin in the core (superseded by D21) | 4 |
| D15 | In-C++ test assembler, cross-checked with LLVM | 1 |
| D16 | Written from scratch, standalone | 1 |
| D17 | GPU = set of SMs; private vs shared state | 4 |
| D18 | Global thread ID selects the private stack | 4 |
| D19 | One block per SM; block ID = SM ID | 4 |
| D20 | Per-SM shared memory at one fixed address | 4 |
| D21 | Swappable scheduler; recorded, replayable schedules | 4 |
| D22 | NEXUS instructions in custom-3 opcode space | 5 |
| D23 | RISC-V atomics with lane-ordered semantics | 5 |
| D24 | LR/SC reservations shared across the GPU | 5 |
| D25 | `nx.bar`: checked barrier, identity = PC | 5 |
| D26 | Happens-before race checker; intra-warp conflicts; counterfactual redundant barriers | 6 |
| D27 | Uninitialized-read detection | 6 |
| D28 | Random and delay schedulers | 6 |
| D29 | Per-buffer allocations with guard gaps | 6 |
| D30 | `nexus_kernel.h`: kernel programming interface | 6 |
| D31 | Evaluation: corpus of clean kernels and buggy twins | 6 |
| D32 | Source-line attribution in every report | 6 |
| D33 | Execution traces (JSON) for every run | 6 |
| D34 | Offline trace viewer: timeline, memory, findings, side-by-side runs | 6 |

GPU is 32 bit system (builds and simulates faster) instead of 64.

toolchain:
1. VS Code: write c++
2. POCL: uses Clang front end to compile C++ to LLVM IR (ISA independent)
3. LLVM: LLVM IR --> RISC-V machine code
4. RISC-V GNU Toolchain: linker and C lib
5. POCL: compile/load kernels, allocate device mem, launches kernels.
6. SimX: C++ model of GPU. loads kernel and executes

additional software (used by SimX)
1. SoftFloat: C lib that emulates floating point math
2. Ramulator: DRAM timing simulator

Reg File sim:
1. cd src && make
2. ./nexus --regfile

Register file:
1. size: 4 warps x 4 threads x 32 registers. Each reg is 32 bits
2. read and write for one thread, read_warp and write_warp for all threads of a warp
3. 2 read ports, 1 write port per cycle by default
4. stats: cycles, reads, writes, read stalls, write stalls
5. features: thread mask, reset(), and dump(warp) which prints a warp's registers

NEXUS (2 SMs x N warps x 32 threads, RV32IMA + nx.bar)
======================================================
Everything goes through one command, run from the NEXUS folder (MSYS2):

   ./nexus                  list the kernels (kernels/corpus/<folder>/<kernel>.c)
   ./nexus matmul           check every kernel in kernels/corpus/matmul/
   ./nexus sum-nobar-yes    check one kernel (sum-nobar-yes.c works too)
   ./nexus all              check the whole corpus (21 kernels)
   ./nexus test             the simulator's own 22 self-tests

"Check" = run the kernel on its GPU shapes under 25-ish schedules (round-robin,
20 random seeds, one delay per warp), compare the output with the CPU golden
reference, and print what NEXUS found, with the line of C. Then it opens the
viewer page with the failing run next to a passing one.
./nexus rebuilds the simulator by itself when a src/ file changed (and the
kernels, when a .c changed and clang is installed).

Where things are:
   src/                      the simulator (design: docs/nexus_design_decisions.md, D1-D34)
   kernels/corpus/           the 21 kernels: -no = correct, -yes = one planted bug
   kernels/build/            compiled kernels: .bin (code), .dis (disassembly),
                             .lines (pc -> line of C)
   results/<name>/           written by ./nexus <name>: viewer.html, corpus_results.md,
                             traces/, schedules/, golden/
   results/                  written by ./nexus all: the full results table + viewer.html
   viewer/nexus_viewer.html  the viewer (./nexus embeds traces into a copy of it)

Lower-level (rarely needed):
   kernels/build_corpus.sh                      recompile all kernels (clang, ld.lld, llvm tools)
   src/nexus -b k.bin --sms 2 --warps 2         run a raw binary (no inputs set up)
        --record s.txt / --replay s.txt / --trace t.json / --dump <addr> <n>
   src/nexus --regfile                          the old register-file port demo

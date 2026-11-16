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
1. cd NEXUS
2. mkdir build && cd build
3. ../configure
4. make -C sim/NEXUS run

Register file:
1. size: 4 warps x 4 threads x 32 registers. Each reg is 32 bits
2. read and write for one thread, read_warp and write_warp for all threads of a warp
3. 2 read ports, 1 write port per cycle by default
4. stats: cycles, reads, writes, read stalls, write stalls
5. features: thread mask, reset(), and dump(warp) which prints a warp's registers

SIMT functional model (1 warp x 32 threads, lockstep):
1. design decisions: docs/designs/nexus_simt_functional_model.md
2. files (sim/NEXUS): memory.* (instr + data memory), decode.* (RV32IM decoder),
   simt_core.* (warp/PC/thread mask/execute), rv_asm.h (assembler for tests),
   nexus.cpp (tests + driver), regfile_demo.cpp (old reg file demo)
3. build without make (Windows, MSYS2 g++):
   cd sim/NEXUS
   g++ -std=c++17 -O2 nexus.cpp regfile_demo.cpp reg_file.cpp memory.cpp decode.cpp simt_core.cpp -o nexus
4. run:
   ./nexus              SIMT tests
   ./nexus -t           same, with per-instruction trace
   ./nexus --regfile    old register file demo
   ./nexus -b k.bin     run a raw RV32 binary linked at 0x80000000

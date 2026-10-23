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

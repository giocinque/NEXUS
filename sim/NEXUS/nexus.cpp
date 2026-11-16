// NEXUS GPU simulator - entry point and SIMT functional tests
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "memory.h"
#include "rv_asm.h"
#include "simt_core.h"

using namespace nexus;
using namespace nexus::rv;

int run_regfile_demo();

namespace {

// Memory map (RV32). IMEM_BASE matches the Vortex startup address so binaries
// linked for Vortex land at the same PC; the stack region comes from CoreConfig.
constexpr uint32_t IMEM_BASE   = 0x80000000;
constexpr uint32_t IMEM_SIZE   = 64 * 1024;
constexpr uint32_t GLOBAL_BASE = 0x10000000;
constexpr uint32_t GLOBAL_SIZE = 1024 * 1024;

bool g_trace = false;

// One simulated GPU: instruction memory, data memory, one SIMT core.
struct Machine {
  InstrMemory imem{IMEM_BASE, IMEM_SIZE};
  DataMemory  dmem;
  SimtCore    core;

  explicit Machine(const CoreConfig& cfg = CoreConfig())
    : core(cfg, imem, dmem) {
    dmem.map("global", GLOBAL_BASE, GLOBAL_SIZE);
    core.set_trace(g_trace);
  }

  void run(const std::vector<uint32_t>& code, const std::vector<uint32_t>& args,
           uint64_t max_instrs = 100000) {
    imem.load(code);
    core.launch(IMEM_BASE, args);
    core.run(max_instrs);
  }
};

// Host-side buffer allocation in the global region (bump allocator).
struct Alloc {
  uint32_t next = GLOBAL_BASE;
  uint32_t words(uint32_t n) { uint32_t p = next; next += 4 * n; return p; }
};

bool check(const char* what, const std::vector<uint32_t>& got, const std::vector<uint32_t>& want) {
  for (size_t i = 0; i < want.size(); ++i) {
    if (got[i] != want[i]) {
      std::printf("  %s mismatch at [%zu]: got %d, want %d\n", what, i, int32_t(got[i]), int32_t(want[i]));
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Test 1: vector add, one element per lane.  C[tid] = A[tid] + B[tid]
// ---------------------------------------------------------------------------
bool test_vecadd() {
  Machine m;
  const uint32_t N = m.core.config().num_threads;
  Alloc al;
  uint32_t A = al.words(N), B = al.words(N), C = al.words(N);
  std::vector<uint32_t> a(N), b(N), want(N);
  for (uint32_t i = 0; i < N; ++i) { a[i] = i; b[i] = 100 * i + 7; want[i] = a[i] + b[i]; }
  m.dmem.write_words(A, a);
  m.dmem.write_words(B, b);

  Asm s(IMEM_BASE);                 // a0 = A, a1 = B, a2 = C
  s.csrr(t0, csr::THREAD_ID);       // t0 = tid (different in every lane)
  s.slli(t0, t0, 2);                // byte offset
  s.add(t1, a0, t0); s.lw(t2, 0, t1);
  s.add(t1, a1, t0); s.lw(t3, 0, t1);
  s.add(t4, t2, t3);
  s.add(t1, a2, t0); s.sw(t4, 0, t1);
  s.ecall();

  m.run(s.finish(), {A, B, C});
  m.core.print_stats();
  return check("C", m.dmem.read_words(C, N), want);
}

// ---------------------------------------------------------------------------
// Test 2: grid-stride SAXPY over N = 4 * warp size, using a uniform loop.
//   for (i = tid; i < n; i += num_threads) C[i] = alpha * A[i] + B[i]
// ---------------------------------------------------------------------------
bool test_saxpy_loop() {
  Machine m;
  const uint32_t N = 4 * m.core.config().num_threads;
  const int32_t alpha = -3;
  Alloc al;
  uint32_t A = al.words(N), B = al.words(N), C = al.words(N);
  std::vector<uint32_t> a(N), b(N), want(N);
  for (uint32_t i = 0; i < N; ++i) {
    a[i] = i;
    b[i] = uint32_t(1000 - 5 * int32_t(i));
    want[i] = uint32_t(alpha * int32_t(a[i]) + int32_t(b[i]));
  }
  m.dmem.write_words(A, a);
  m.dmem.write_words(B, b);

  Asm s(IMEM_BASE);                 // a0 = A, a1 = B, a2 = C, a3 = alpha, a4 = n
  s.csrr(t0, csr::THREAD_ID);       // i
  s.csrr(t5, csr::NUM_THREADS);     // stride
  s.label("loop");
  s.bge(t0, a4, "done");            // uniform: n is a multiple of the warp size
  s.slli(t1, t0, 2);
  s.add(t2, a0, t1); s.lw(t3, 0, t2);
  s.mul(t3, t3, a3);
  s.add(t2, a1, t1); s.lw(t4, 0, t2);
  s.add(t3, t3, t4);
  s.add(t2, a2, t1); s.sw(t3, 0, t2);
  s.add(t0, t0, t5);
  s.j("loop");
  s.label("done");
  s.ecall();

  m.run(s.finish(), {A, B, C, uint32_t(alpha), N});
  m.core.print_stats();
  return check("C", m.dmem.read_words(C, N), want);
}

// ---------------------------------------------------------------------------
// Test 3: function call + per-thread stack, kernel exits by returning.
// Each lane spills its tid to its own stack, clobbers the register, reloads it
// and calls square(). If lanes shared a stack, every lane would reload 31.
// ---------------------------------------------------------------------------
bool test_call_and_stack() {
  Machine m;
  const uint32_t N = m.core.config().num_threads;
  Alloc al;
  uint32_t OUT = al.words(N);
  std::vector<uint32_t> want(N);
  for (uint32_t i = 0; i < N; ++i) want[i] = i * i;

  Asm s(IMEM_BASE);                 // a0 = OUT
  s.addi(sp, sp, -16);
  s.sw(ra, 12, sp);
  s.mv(s1, a0);
  s.csrr(s0, csr::THREAD_ID);
  s.sw(s0, 8, sp);
  s.li(s0, 0xDEAD);                 // clobber
  s.lw(s0, 8, sp);                  // reload from this lane's stack
  s.mv(a0, s0);
  s.call("square");
  s.slli(t1, s0, 2);
  s.add(t1, s1, t1);
  s.sw(a0, 0, t1);
  s.lw(ra, 12, sp);
  s.addi(sp, sp, 16);
  s.ret();                          // ra = EXIT_PC: warp finishes
  s.label("square");
  s.mul(a0, a0, a0);
  s.ret();

  m.run(s.finish(), {OUT});
  m.core.print_stats();
  return check("OUT", m.dmem.read_words(OUT, N), want);
}

// ---------------------------------------------------------------------------
// Test 4: sub-word loads/stores, sign extension, x0, RISC-V M edge cases.
// ---------------------------------------------------------------------------
bool test_isa_corners() {
  Machine m;
  const uint32_t N = m.core.config().num_threads;
  const uint32_t SLOTS = 8;
  Alloc al;
  uint32_t SCRATCH = al.words(2 * N), OUT = al.words(SLOTS * N);

  Asm s(IMEM_BASE);                 // a0 = SCRATCH, a1 = OUT
  s.csrr(t0, csr::THREAD_ID);
  s.slli(t1, t0, 3); s.add(a0, a0, t1);   // 8 scratch bytes per lane
  s.slli(t1, t0, 5); s.add(a1, a1, t1);   // 8 result words per lane
  s.li(t2, 0x80);       s.sb(t2, 0, a0);
  s.lb(t3, 0, a0);      s.sw(t3, 0, a1);  // -128
  s.lbu(t3, 0, a0);     s.sw(t3, 4, a1);  // 128
  s.li(t2, 0x8001);     s.sh(t2, 4, a0);
  s.lh(t3, 4, a0);      s.sw(t3, 8, a1);  // 0xffff8001
  s.lhu(t3, 4, a0);     s.sw(t3, 12, a1); // 0x8001
  s.addi(zero, zero, 5);
  s.sw(zero, 16, a1);                     // x0 stays 0
  s.li(t2, 7);
  s.div(t3, t2, zero);  s.sw(t3, 20, a1); // div by 0 -> -1
  s.li(t4, 0x80000000); s.li(t5, uint32_t(-1));
  s.div(t3, t4, t5);    s.sw(t3, 24, a1); // INT_MIN / -1 -> INT_MIN
  s.srai(t3, t4, 31);   s.sw(t3, 28, a1); // arithmetic shift -> -1
  s.ecall();

  m.run(s.finish(), {SCRATCH, OUT});
  std::vector<uint32_t> want;
  for (uint32_t t = 0; t < N; ++t) {
    std::vector<uint32_t> lane = {uint32_t(-128), 128, 0xFFFF8001u, 0x8001, 0,
                                  uint32_t(-1), 0x80000000u, uint32_t(-1)};
    want.insert(want.end(), lane.begin(), lane.end());
  }
  return check("OUT", m.dmem.read_words(OUT, SLOTS * N), want);
}

// ---------------------------------------------------------------------------
// Test 5: the simulator must detect, not silently mis-execute, errors.
// ---------------------------------------------------------------------------
bool test_error_detection() {
  bool ok = true;

  {  // divergent branch: if (tid < 16)
    Machine m;
    Asm s(IMEM_BASE);
    s.csrr(t0, csr::THREAD_ID);
    s.li(t1, 16);
    s.blt(t0, t1, "low");
    s.ecall();
    s.label("low");
    s.ecall();
    try {
      m.run(s.finish(), {});
      std::printf("  divergent branch NOT detected\n");
      ok = false;
    } catch (const DivergenceError& e) {
      std::printf("  detected: %s\n", e.what());
      ok &= (e.taken_mask() == 0x0000FFFFu);
    }
  }

  {  // wild store
    Machine m;
    Asm s(IMEM_BASE);
    s.li(t0, 0x00001000);
    s.sw(t0, 0, t0);
    s.ecall();
    try {
      m.run(s.finish(), {});
      std::printf("  unmapped store NOT detected\n");
      ok = false;
    } catch (const SimtError& e) {
      std::printf("  detected: %s\n", e.what());
    }
  }

  {  // runaway kernel
    Machine m;
    Asm s(IMEM_BASE);
    s.label("spin");
    s.j("spin");
    try {
      m.run(s.finish(), {}, 1000);
      std::printf("  infinite loop NOT detected\n");
      ok = false;
    } catch (const SimtError& e) {
      std::printf("  detected: %s\n", e.what());
    }
  }

  return ok;
}

int run_tests() {
  struct Test { const char* name; std::function<bool()> fn; };
  const std::vector<Test> tests = {
    {"vecadd (1 elem / lane)",        test_vecadd},
    {"saxpy grid-stride loop",        test_saxpy_loop},
    {"call + per-thread stack",       test_call_and_stack},
    {"ISA corner cases",              test_isa_corners},
    {"error detection",               test_error_detection},
  };
  int failed = 0;
  for (auto& t : tests) {
    std::printf("=== %s ===\n", t.name);
    bool ok = false;
    try {
      ok = t.fn();
    } catch (const std::exception& e) {
      std::printf("  unexpected exception: %s\n", e.what());
    }
    std::printf("%s\n\n", ok ? "PASS" : "FAIL");
    failed += !ok;
  }
  std::printf("%zu/%zu tests passed\n", tests.size() - failed, tests.size());
  return failed ? 1 : 0;
}

int run_binary(const char* path) {
  Machine m;
  m.imem.load_binary(path);
  m.core.launch(IMEM_BASE);
  try {
    m.core.run();
  } catch (const SimtError& e) {
    std::printf("error: %s\n", e.what());
    m.core.regs().dump(e.warp());
    return 1;
  }
  m.core.print_stats();
  m.core.regs().dump(0);
  return 0;
}

void usage() {
  std::printf("usage: nexus [-t] [--regfile | -b <program.bin>]\n"
              "  (no args)        run the SIMT functional tests (1 warp x 32 threads)\n"
              "  -t               trace every warp instruction\n"
              "  -b <file>        run a raw RV32 binary loaded at 0x%08x\n"
              "  --regfile        run the register file port-model demo\n", IMEM_BASE);
}

} // namespace

int main(int argc, char** argv) {
  const char* binary = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "-t")) g_trace = true;
    else if (!std::strcmp(argv[i], "--regfile")) return run_regfile_demo();
    else if (!std::strcmp(argv[i], "-b") && i + 1 < argc) binary = argv[++i];
    else { usage(); return 1; }
  }
  std::printf("NEXUS SIMT functional simulator\n\n");
  return binary ? run_binary(binary) : run_tests();
}

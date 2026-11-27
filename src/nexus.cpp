// NEXUS GPU simulator - entry point and SIMT functional tests
//
// What this file does
// --------------------
// 1. main(): reads the command line and runs one of
//      - the 22 self-tests (no arguments; `./nexus test`),
//      - the kernel corpus (--corpus, used by `./nexus <kernel>`, corpus.cpp),
//      - a raw binary (-b file.bin),
//      - the old register-file demo (--regfile).
// 2. The self-tests. Each one writes a small program in RISC-V assembly using
//    the C++ assembler in rv_asm.h (s.add(...), s.lw(...) emit one instruction
//    each), runs it on a GPU of some shape, and compares the memory afterwards
//    with the expected values. They test the machine itself: every instruction
//    family, multiple warps and SMs, atomics, barriers, schedulers, and that
//    errors are reported instead of mis-executed.
//
// Tests marked `clean` in run_tests() are correct programs: the checker must
// report nothing during them, or the test fails (this is how false alarms in
// the checker would show up).
//
// Register names in the assembly follow the RISC-V ABI: a0..a7 = arguments,
// t0..t6 = temporaries, s0..s11 = saved, ra = return address, sp = stack.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "gpu.h"
#include "rv_asm.h"

using namespace nexus;
using namespace nexus::rv;

int run_regfile_demo();
namespace nexus {
int run_corpus(const std::string& bin_dir, const std::string& out_dir, uint32_t seeds,
               const std::string& only, const std::string& viewer);
}

namespace {

bool g_trace = false;
uint64_t g_findings = 0;     // checker findings in the current test (clean tests need 0)

// One simulated GPU plus the host-side helpers the tests need.
// Machine::run loads a program, launches it on every SM with `args` in
// a0..a7, runs it to the end, and prints any checker findings.
struct Machine {
  Gpu gpu;

  explicit Machine(const GpuConfig& cfg = GpuConfig()) : gpu(cfg) { gpu.set_trace(g_trace); }

  uint32_t entry() const { return gpu.config().imem_base; }
  DataMemory& mem() { return gpu.global(); }
  uint32_t total_threads() const {
    const auto& c = gpu.config();
    return c.num_sms * c.warps_per_sm * c.threads_per_warp;
  }

  void run(const std::vector<uint32_t>& code, const std::vector<uint32_t>& args,
           uint64_t max_instrs = 100000) {
    gpu.imem().load(code);
    gpu.launch(entry(), args);
    gpu.run(max_instrs);
    for (auto& f : gpu.checker().findings()) {
      std::printf("  checker: %s (x%llu)\n", f.text.c_str(), (unsigned long long)f.count);
      ++g_findings;
    }
  }
};

// A GPU shape: `sms` SMs with `warps` warps each (32 lanes per warp).
GpuConfig shape(uint32_t sms, uint32_t warps) {
  GpuConfig c;
  c.num_sms = sms;
  c.warps_per_sm = warps;
  return c;
}

// Host-side buffer allocation in the global region (bump allocator).
struct Alloc {
  uint32_t next;
  explicit Alloc(const Machine& m) : next(m.gpu.config().global_base) {}
  uint32_t words(uint32_t n) { uint32_t p = next; next += 4 * n; return p; }
};

// Compare memory read back from the GPU with the expected values; print the
// first mismatch.
bool check(const char* what, const std::vector<uint32_t>& got, const std::vector<uint32_t>& want) {
  for (size_t i = 0; i < want.size(); ++i) {
    if (got[i] != want[i]) {
      std::printf("  %s mismatch at [%zu]: got %d, want %d\n", what, i, int32_t(got[i]), int32_t(want[i]));
      return false;
    }
  }
  return true;
}

// rd = global thread ID = (sm * warps_per_sm + warp) * lanes + lane, from CSRs only.
// Assembly helpers: the instruction sequences a compiled kernel would use to
// compute threadIdx-style IDs from the ID CSRs (D7).
void emit_global_id(Asm& s, Reg rd, Reg tmp) {
  s.csrr(rd, csr::CORE_ID);
  s.csrr(tmp, csr::NUM_WARPS);  s.mul(rd, rd, tmp);
  s.csrr(tmp, csr::WARP_ID);    s.add(rd, rd, tmp);
  s.csrr(tmp, csr::NUM_THREADS); s.mul(rd, rd, tmp);
  s.csrr(tmp, csr::THREAD_ID);  s.add(rd, rd, tmp);
}

// rd = total threads in the GPU = sms * warps_per_sm * lanes.
void emit_total_threads(Asm& s, Reg rd, Reg tmp) {
  s.csrr(rd, csr::NUM_CORES);
  s.csrr(tmp, csr::NUM_WARPS);   s.mul(rd, rd, tmp);
  s.csrr(tmp, csr::NUM_THREADS); s.mul(rd, rd, tmp);
}

// ---------------------------------------------------------------------------
// Kernels shared by several tests
// ---------------------------------------------------------------------------

// C[gid] = A[gid] + B[gid]; one element per thread.   a0 = A, a1 = B, a2 = C
std::vector<uint32_t> vecadd_kernel(uint32_t base) {
  Asm s(base);
  emit_global_id(s, t0, t6);
  s.slli(t0, t0, 2);
  // Above: t0 = global thread ID x 4 (each element is a 4-byte word).
  // Next: t2 = A[gid], t3 = B[gid]   (address = array base + byte offset),
  // then C[gid] = t2 + t3, and ecall ends the warp.
  s.add(t1, a0, t0); s.lw(t2, 0, t1);
  s.add(t1, a1, t0); s.lw(t3, 0, t1);
  s.add(t4, t2, t3);
  s.add(t1, a2, t0); s.sw(t4, 0, t1);
  s.ecall();
  return s.finish();
}

// Host side of vecadd: fill A and B, run, check C. Used for several shapes.
bool run_vecadd(const GpuConfig& cfg) {
  Machine m(cfg);
  const uint32_t N = m.total_threads();
  Alloc al(m);
  uint32_t A = al.words(N), B = al.words(N), C = al.words(N);
  std::vector<uint32_t> a(N), b(N), want(N);
  for (uint32_t i = 0; i < N; ++i) { a[i] = i; b[i] = 100 * i + 7; want[i] = a[i] + b[i]; }
  m.mem().write_words(A, a);
  m.mem().write_words(B, b);
  m.run(vecadd_kernel(m.entry()), {A, B, C});
  m.gpu.print_stats();
  return check("C", m.mem().read_words(C, N), want);
}

// Grid-stride SAXPY: for (i = gid; i < n; i += total) C[i] = alpha * A[i] + B[i]
// a0 = A, a1 = B, a2 = C, a3 = alpha, a4 = n (a multiple of the total thread count)
bool run_saxpy(const GpuConfig& cfg, uint32_t per_thread) {
  Machine m(cfg);
  const uint32_t N = per_thread * m.total_threads();
  const int32_t alpha = -3;
  Alloc al(m);
  uint32_t A = al.words(N), B = al.words(N), C = al.words(N);
  std::vector<uint32_t> a(N), b(N), want(N);
  for (uint32_t i = 0; i < N; ++i) {
    a[i] = i;
    b[i] = uint32_t(1000 - 5 * int32_t(i));
    want[i] = uint32_t(alpha * int32_t(a[i]) + int32_t(b[i]));
  }
  m.mem().write_words(A, a);
  m.mem().write_words(B, b);

  Asm s(m.entry());
  emit_global_id(s, t0, t6);       // i
  emit_total_threads(s, t5, t6);   // stride
  s.label("loop");
  s.bge(t0, a4, "done");           // uniform: n is a multiple of the stride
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
  m.gpu.print_stats();
  return check("C", m.mem().read_words(C, N), want);
}

// Each thread spills its global ID to its own stack, clobbers the register,
// reloads it and calls square(). Any two threads sharing a stack slice would
// reload each other's ID.   a0 = OUT
bool run_call_and_stack(const GpuConfig& cfg) {
  Machine m(cfg);
  const uint32_t N = m.total_threads();
  Alloc al(m);
  uint32_t OUT = al.words(N);
  std::vector<uint32_t> want(N);
  for (uint32_t i = 0; i < N; ++i) want[i] = i * i;

  Asm s(m.entry());
  s.addi(sp, sp, -16);
  s.sw(ra, 12, sp);
  s.mv(s1, a0);
  emit_global_id(s, s0, t6);
  s.sw(s0, 8, sp);
  s.li(s0, 0xDEAD);                 // clobber
  s.lw(s0, 8, sp);                  // reload from this thread's stack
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
  m.gpu.print_stats();
  return check("OUT", m.mem().read_words(OUT, N), want);
}

// ---------------------------------------------------------------------------
// Single-SM, single-warp tests (milestone 1)
// ---------------------------------------------------------------------------

// The first three tests run the shared kernels on one warp of one SM.
bool test_vecadd()         { return run_vecadd(shape(1, 1)); }
bool test_saxpy_loop()     { return run_saxpy(shape(1, 1), 4); }
bool test_call_and_stack() { return run_call_and_stack(shape(1, 1)); }

// Sub-word loads/stores, sign extension, x0, RISC-V M edge cases.
bool test_isa_corners() {
  Machine m;
  const uint32_t N = m.gpu.config().threads_per_warp;
  const uint32_t SLOTS = 8;
  Alloc al(m);
  uint32_t SCRATCH = al.words(2 * N), OUT = al.words(SLOTS * N);

  Asm s(m.entry());                 // a0 = SCRATCH, a1 = OUT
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
  return check("OUT", m.mem().read_words(OUT, SLOTS * N), want);
}

// The simulator must detect, not silently mis-execute, errors.
bool test_error_detection() {
  bool ok = true;

  {  // divergent branch: if (tid < 16)
    Machine m;
    Asm s(m.entry());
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
    Asm s(m.entry());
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
    Asm s(m.entry());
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

// ---------------------------------------------------------------------------
// Multi-warp and 2-SM tests (milestone 2)
// ---------------------------------------------------------------------------

// 4 warps on one SM: warp ID selects each warp's slice of the arrays.
bool test_multiwarp_vecadd() { return run_vecadd(shape(1, 4)); }

// 4 warps share one grid-stride loop; their iterations interleave round-robin.
bool test_multiwarp_saxpy() { return run_saxpy(shape(1, 4), 4); }

// 2 SMs x 2 warps: SM ID enters the global thread ID; both SMs write one array.
bool test_2sm_vecadd() { return run_vecadd(shape(2, 2)); }

// The same grid-stride loop spread over 2 SMs.
bool test_2sm_saxpy() { return run_saxpy(shape(2, 2), 4); }

// 128 threads across 2 SMs each keep a private stack slice.
bool test_2sm_call_and_stack() { return run_call_and_stack(shape(2, 2)); }

// Shared memory is per SM: both SMs write their own tag to the same shared
// address, then read it back. The default schedule alternates SMs between the
// write and the read, so if the window were one physical memory, SM 0 would
// read SM 1's tag.   a0 = OUT
bool test_shared_is_per_sm() {
  GpuConfig cfg = shape(2, 1);
  Machine m(cfg);
  const uint32_t N = m.total_threads();
  Alloc al(m);
  uint32_t OUT = al.words(N);

  Asm s(m.entry());
  s.csrr(t0, csr::THREAD_ID);
  s.slli(t0, t0, 2);
  s.li(t1, cfg.shared_base);
  s.add(t1, t1, t0);                // &shared[lane]
  s.csrr(t2, csr::CORE_ID);
  s.addi(t2, t2, 100);              // tag = 100 + sm
  s.sw(t2, 0, t1);
  s.nop(); s.nop();                 // the other SM writes here
  s.lw(t3, 0, t1);
  emit_global_id(s, t4, t6);
  s.slli(t4, t4, 2);
  s.add(t4, a0, t4);
  s.sw(t3, 0, t4);
  s.ecall();

  m.run(s.finish(), {OUT});
  m.gpu.print_stats();
  std::vector<uint32_t> want(N);
  for (uint32_t i = 0; i < N; ++i) want[i] = 100 + i / cfg.threads_per_warp;
  bool ok = check("OUT", m.mem().read_words(OUT, N), want);
  // Each SM's shared memory holds only its own tag.
  ok &= m.gpu.sm(0).shared().read_words(cfg.shared_base, 1)[0] == 100;
  ok &= m.gpu.sm(1).shared().read_words(cfg.shared_base, 1)[0] == 101;
  return ok;
}

// The issued schedule is recorded; replaying it reproduces the run exactly,
// and a schedule that cannot be followed is rejected, not silently ignored.
bool test_schedule_record_replay() {
  GpuConfig cfg = shape(2, 2);
  bool ok = true;

  Machine rec(cfg);
  Alloc al(rec);
  const uint32_t N = 2 * rec.total_threads();
  uint32_t A = al.words(N), B = al.words(N), C = al.words(N);
  std::vector<uint32_t> a(N, 2), b(N, 5);
  rec.mem().write_words(A, a);
  rec.mem().write_words(B, b);

  // Saxpy with a 2-element grid-stride loop: 4 warps on 2 SMs.
  Asm s(rec.entry());
  emit_global_id(s, t0, t6);
  emit_total_threads(s, t5, t6);
  s.label("loop");
  s.bge(t0, a4, "done");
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
  std::vector<uint32_t> code = s.finish();
  std::vector<uint32_t> args = {A, B, C, 3, N};

  rec.run(code, args);
  const std::string text = schedule_to_string(rec.gpu.schedule());
  std::printf("  recorded %zu steps: %.70s...\n", rec.gpu.schedule().size(), text.c_str());

  ok &= schedule_from_string(text) == rec.gpu.schedule();   // text round-trip

  Machine rep(cfg);
  rep.mem().write_words(A, a);
  rep.mem().write_words(B, b);
  rep.gpu.set_scheduler(std::make_unique<ReplayScheduler>(schedule_from_string(text)));
  rep.run(code, args);
  ok &= rep.gpu.schedule() == rec.gpu.schedule();
  ok &= rep.mem().read_words(C, N) == rec.mem().read_words(C, N);
  ok &= check("C", rep.mem().read_words(C, N), std::vector<uint32_t>(N, 11));

  // A schedule that names a warp which already finished must be rejected.
  Schedule bad = rec.gpu.schedule();
  if (bad.empty()) return false;             // never: the run above issued instructions
  const WarpSlot last = bad.back();          // (a copy: GCC 15 warns on push_back(back()))
  bad.push_back(last);                       // one step too many for that warp
  bad.erase(bad.begin());                    // and one step missing at the start
  Machine bad_m(cfg);
  bad_m.gpu.set_scheduler(std::make_unique<ReplayScheduler>(bad));
  try {
    bad_m.run(code, args);
    std::printf("  inconsistent replay NOT detected\n");
    ok = false;
  } catch (const ScheduleError& e) {
    std::printf("  detected: %s\n", e.what());
  }
  return ok;
}

// Errors on a multi-SM GPU name the SM: only SM 1 dereferences a bad pointer.
bool test_2sm_error_location() {
  Machine m(shape(2, 2));
  Asm s(m.entry());
  s.csrr(t0, csr::CORE_ID);
  s.beq(t0, zero, "ok");            // uniform within each warp
  s.li(t1, 0x00001000);
  s.sw(t1, 0, t1);                  // SM 1: unmapped store
  s.label("ok");
  s.ecall();
  try {
    m.run(s.finish(), {});
    std::printf("  unmapped store on SM 1 NOT detected\n");
    return false;
  } catch (const SimtError& e) {
    std::printf("  detected: %s\n", e.what());
    return e.sm() == 1;
  }
}

// ---------------------------------------------------------------------------
// Atomics and the checked barrier (milestone 3)
// ---------------------------------------------------------------------------

// All 128 threads on 2 SMs add 1 to one counter with amoadd.w. Every update
// must survive, and every thread must see a distinct old value. Within the
// first warp issued (s0w0), lanes are served in order 0..31 (D23).
bool test_atomic_counter_2sm() {
  Machine m(shape(2, 2));
  const uint32_t N = m.total_threads();
  Alloc al(m);
  uint32_t CNT = al.words(1), OLD = al.words(N);
  m.mem().write_words(CNT, {0});

  Asm s(m.entry());                 // a0 = CNT, a1 = OLD
  s.li(t1, 1);
  s.amoadd_w(t2, t1, a0);           // t2 = value before this lane's add
  emit_global_id(s, t0, t6);
  s.slli(t0, t0, 2);
  s.add(t0, a1, t0);
  s.sw(t2, 0, t0);
  s.ecall();

  m.run(s.finish(), {CNT, OLD});
  m.gpu.print_stats();
  bool ok = m.mem().read_words(CNT, 1)[0] == N;
  std::vector<uint32_t> old = m.mem().read_words(OLD, N);
  std::vector<bool> seen(N, false);
  for (uint32_t v : old) {
    if (v >= N || seen[v]) { std::printf("  old value %u repeated or out of range\n", v); return false; }
    seen[v] = true;
  }
  for (uint32_t t = 0; t < 32; ++t) ok &= old[t] == t;   // s0w0 issued first, lanes in order
  if (!ok) std::printf("  counter = %u, want %u\n", m.mem().read_words(CNT, 1)[0], N);
  return ok;
}

// Every AMO operation, with all 32 lanes of one warp hitting the same word, so
// the result also checks the lane-ordered semantics (D23).
bool test_amo_operations() {
  Machine m;
  Alloc al(m);
  const uint32_t X = al.words(8), OLD = al.words(2 * 32);
  m.mem().write_words(X, {0, 1000, 0, 5, 0xFFFFFFFFu, 0, uint32_t(-5), uint32_t(-5)});

  Asm s(m.entry());                 // a0 = X, a1 = OLD
  s.csrr(t0, csr::THREAD_ID);
  s.slli(t5, t0, 2); s.add(t5, a1, t5);         // &OLD[lane]
  s.li(t1, 1); s.sll(t1, t1, t0);               // 1 << lane
  s.amoor_w(t2, t1, a0);   s.sw(t2, 0, t5);     // X0 |= 1<<lane; keep old
  s.li(t3, 10); s.mul(t3, t3, t0);
  s.addi(t4, a0, 4);  s.amomin_w(zero, t3, t4); // X1 = min(1000, 10*lane...)
  s.addi(t4, a0, 8);  s.amomaxu_w(zero, t0, t4);// X2 = max(0, lane...)
  s.addi(t4, a0, 12); s.amoswap_w(t2, t0, t4);  // X3 = lane; keep old
  s.sw(t2, 128, t5);
  s.xori(t1, t1, -1);                           // ~(1 << lane)
  s.addi(t4, a0, 16); s.amoand_w(zero, t1, t4); // X4 &= ~(1<<lane)
  s.li(t1, 1);
  s.addi(t4, a0, 20); s.amoxor_w(zero, t1, t4); // X5 ^= 1, 32 times
  s.li(t1, 3);
  s.addi(t4, a0, 24); s.amomin_w(zero, t1, t4); // signed:   min(-5, 3) = -5
  s.addi(t4, a0, 28); s.amominu_w(zero, t1, t4);// unsigned: min(0xFFFFFFFB, 3) = 3
  s.ecall();

  m.run(s.finish(), {X, OLD});
  bool ok = check("X", m.mem().read_words(X, 8),
                  {0xFFFFFFFFu, 0, 31, 31, 0, 0, uint32_t(-5), 3});
  std::vector<uint32_t> want(64);
  for (uint32_t t = 0; t < 32; ++t) {
    want[t] = (t == 0) ? 0 : (0xFFFFFFFFu >> (32 - t));   // bits of lanes 0..t-1
    want[32 + t] = (t == 0) ? 5 : t - 1;                   // previous lane's swap
  }
  return ok && check("OLD", m.mem().read_words(OLD, 64), want);
}

// LR/SC semantics (D24): distinct addresses all succeed; on one shared address
// only the first lane succeeds; sc.w without lr.w fails; and a store from the
// other SM between lr.w and sc.w breaks the reservation.
bool test_lr_sc() {
  bool ok = true;
  {
    Machine m;
    Alloc al(m);
    const uint32_t MINE = al.words(32), ONE = al.words(1), RC = al.words(3 * 32);
    m.mem().write_words(MINE, std::vector<uint32_t>(32, 0));
    m.mem().write_words(ONE, {0});
    Asm s(m.entry());               // a0 = MINE, a1 = ONE, a2 = RC
    s.csrr(t0, csr::THREAD_ID);
    s.slli(t5, t0, 2);
    s.add(t1, a0, t5);              // &MINE[lane]
    s.add(t4, a2, t5);              // &RC[lane]
    s.addi(t3, t0, 500);
    s.lr_w(t2, t1);  s.sc_w(t2, t3, t1);  s.sw(t2, 0, t4);    // own word: succeeds
    s.lr_w(t2, a1);  s.sc_w(t2, t3, a1);  s.sw(t2, 128, t4);  // one word: lane 0 wins
    s.sc_w(t2, t3, t1);              s.sw(t2, 256, t4);       // no reservation: fails
    s.ecall();
    m.run(s.finish(), {MINE, ONE, RC});
    std::vector<uint32_t> mine(32), rc(96);
    for (uint32_t t = 0; t < 32; ++t) {
      mine[t] = 500 + t;
      rc[t] = 0; rc[32 + t] = (t == 0) ? 0 : 1; rc[64 + t] = 1;
    }
    ok &= check("MINE", m.mem().read_words(MINE, 32), mine);
    ok &= check("ONE", m.mem().read_words(ONE, 1), {500});
    ok &= check("RC", m.mem().read_words(RC, 96), rc);
  }
  {  // SM 1's plain store lands between SM 0's lr.w and sc.w (round-robin s0, s1, s0, ...)
    Machine m(shape(2, 1));
    Alloc al(m);
    const uint32_t X = al.words(1), RC = al.words(32);
    m.mem().write_words(X, {0});
    Asm s(m.entry());               // a0 = X, a1 = RC
    s.csrr(t0, csr::CORE_ID);       // step 0
    s.bne(t0, zero, "sm1");         // step 1 (uniform per warp)
    s.lr_w(t1, a0);                 // step 2  SM 0 reserves X
    s.nop();                        // step 3  (SM 1 stores X here)
    s.li(t3, 9);                    // step 4
    s.sc_w(t2, t3, a0);             // step 5  must fail
    s.csrr(t4, csr::THREAD_ID); s.slli(t4, t4, 2); s.add(t4, a1, t4);
    s.sw(t2, 0, t4);
    s.ecall();
    s.label("sm1");
    s.li(t3, 77);                   // step 2
    s.sw(t3, 0, a0);                // step 3
    s.ecall();
    m.run(s.finish(), {X, RC});
    ok &= check("RC", m.mem().read_words(RC, 32), std::vector<uint32_t>(32, 1));
    ok &= check("X", m.mem().read_words(X, 1), {77});
    // This interleaving is a deliberate cross-SM race; the checker must see it (D26).
    ok &= m.gpu.checker().count(Finding::Kind::RACE) >= 1;
  }
  return ok;
}

// Kernel used by the barrier tests. Warp w first spins w*20 loop iterations
// (uniform per warp), so warps reach the exchange at very different times.
// Each thread writes its global ID + 1000 into shared memory, the warps
// synchronize, and each thread reads the slot of the same lane in the next
// warp of its SM.   a0 = OUT
std::vector<uint32_t> exchange_kernel(uint32_t base, uint32_t shared_base, bool with_barrier) {
  Asm s(base);
  s.csrr(t0, csr::WARP_ID);
  s.li(t1, 20); s.mul(t1, t1, t0);              // spin count
  s.label("spin");
  s.beq(t1, zero, "work");
  s.addi(t1, t1, -1);
  s.j("spin");
  s.label("work");
  s.csrr(t2, csr::NUM_THREADS);
  s.csrr(t3, csr::THREAD_ID);
  s.mul(t4, t0, t2); s.add(t4, t4, t3);         // my slot = warp * lanes + lane
  s.slli(t4, t4, 2);
  s.li(t5, shared_base);
  emit_global_id(s, a1, t6);
  s.addi(a2, a1, 1000);
  s.add(a3, t5, t4); s.sw(a2, 0, a3);           // shared[my slot] = gid + 1000
  if (with_barrier) s.nx_bar(); else s.nop();
  s.addi(t0, t0, 1);                            // next warp, wrapping
  s.csrr(a4, csr::NUM_WARPS);
  s.remu(t0, t0, a4);
  s.mul(t4, t0, t2); s.add(t4, t4, t3); s.slli(t4, t4, 2);
  s.add(a3, t5, t4); s.lw(a2, 0, a3);           // neighbour's value
  s.slli(a1, a1, 2); s.add(a1, a0, a1);
  s.sw(a2, 0, a1);                              // OUT[gid] = neighbour's value
  s.ecall();
  return s.finish();
}

std::vector<uint32_t> exchange_expected(const GpuConfig& c) {
  std::vector<uint32_t> want;
  for (uint32_t sm = 0; sm < c.num_sms; ++sm)
    for (uint32_t w = 0; w < c.warps_per_sm; ++w)
      for (uint32_t t = 0; t < c.threads_per_warp; ++t) {
        uint32_t nw = (w + 1) % c.warps_per_sm;
        want.push_back((sm * c.warps_per_sm + nw) * c.threads_per_warp + t + 1000);
      }
  return want;
}

// With nx.bar, every thread reads its neighbour's value even though the warps
// arrive at very different times. Without it (nx.bar replaced by a nop), the
// fast warps read slots the slow warps have not written yet, which shows the
// barrier is doing real work.
bool run_exchange(const GpuConfig& cfg, uint64_t want_releases) {
  bool ok = true;
  for (bool with_barrier : {true, false}) {
    Machine m(cfg);
    Alloc al(m);
    const uint32_t N = m.total_threads();
    uint32_t OUT = al.words(N);
    m.run(exchange_kernel(m.entry(), cfg.shared_base, with_barrier), {OUT});
    bool correct = m.mem().read_words(OUT, N) == exchange_expected(cfg);
    const auto& chk = m.gpu.checker();
    if (with_barrier) {
      m.gpu.print_stats();
      ok &= correct && m.gpu.totals().barriers == want_releases && chk.findings().empty();
      if (!correct) check("OUT", m.mem().read_words(OUT, N), exchange_expected(cfg));
    } else {
      std::printf("  without nx.bar: %s; checker reports %llu race(s)\n",
                  correct ? "result still correct" : "wrong result, as expected",
                  (unsigned long long)chk.count(Finding::Kind::RACE));
      ok &= !correct && chk.count(Finding::Kind::RACE) >= 1;
    }
  }
  return ok;
}

// Warps exchange values through shared memory across an nx.bar, on 1 SM and
// on 2 SMs (each SM's barrier only waits for its own warps).
bool test_barrier_exchange()     { return run_exchange(shape(1, 4), 1); }
bool test_barrier_exchange_2sm() { return run_exchange(shape(2, 2), 2); }

// A barrier inside a loop, two per round (after the update and after the
// read), as a reduction needs. 4 warps x 5 rounds: each round every lane adds
// 1 to a shared counter, and after the barrier every lane must see exactly
// round * 128. err accumulates any difference.   a0 = ERR, a1 = FINAL
bool test_barrier_in_loop() {
  GpuConfig cfg = shape(1, 4);
  Machine m(cfg);
  Alloc al(m);
  const uint32_t N = m.total_threads();
  uint32_t ERR = al.words(N);
  m.gpu.sm(0).shared().write_words(cfg.shared_base, {0});   // host-initialized counter

  Asm s(m.entry());
  s.li(s0, cfg.shared_base);        // shared counter
  s.li(s1, 0);                      // round
  s.li(t6, 0);                      // err
  s.li(a2, 5);                      // rounds
  s.li(a3, 128);                    // threads per round
  s.li(t1, 1);
  s.label("round");
  s.beq(s1, a2, "done");
  s.amoadd_w(zero, t1, s0);
  s.nx_bar();
  s.lw(t2, 0, s0);
  s.addi(s1, s1, 1);
  s.mul(t3, s1, a3);
  s.xor_(t2, t2, t3); s.or_(t6, t6, t2);
  s.nx_bar();
  s.j("round");
  s.label("done");
  emit_global_id(s, t0, t5);
  s.slli(t0, t0, 2); s.add(t0, a0, t0);
  s.sw(t6, 0, t0);
  s.ecall();

  m.run(s.finish(), {ERR});
  m.gpu.print_stats();
  bool ok = check("ERR", m.mem().read_words(ERR, N), std::vector<uint32_t>(N, 0));
  ok &= check("FINAL", m.gpu.sm(0).shared().read_words(cfg.shared_base, 1), {640});
  ok &= m.gpu.totals().barriers == 10;
  return ok;
}

// Misuse of nx.bar is reported with the warps and PCs involved (D25).
bool test_barrier_errors() {
  bool ok = true;
  auto expect = [&](const char* what, std::vector<uint32_t> code, BarrierError::Rule kind) {
    Machine m(shape(1, 2));
    try {
      m.run(code, {});
      std::printf("  %s NOT detected\n", what);
      ok = false;
    } catch (const BarrierError& e) {
      std::printf("  detected %s: %s\n", what, e.what());
      ok &= e.rule() == kind;
    }
  };

  {  // warp 0 and warp 1 wait at different nx.bar instructions
    Asm s(GpuConfig().imem_base);
    s.csrr(t0, csr::WARP_ID);
    s.bne(t0, zero, "other");
    s.nx_bar();
    s.ecall();
    s.label("other");
    s.nx_bar();
    s.ecall();
    expect("barrier divergence", s.finish(), BarrierError::Rule::DIVERGENCE);
  }
  {  // warp 0 exits first; warp 1 then arrives at a barrier nobody else can reach
    Asm s(GpuConfig().imem_base);
    s.csrr(t0, csr::WARP_ID);
    s.beq(t0, zero, "quit");
    s.nop();
    s.nx_bar();
    s.ecall();
    s.label("quit");
    s.ecall();
    expect("deadlock (arrive after exit)", s.finish(), BarrierError::Rule::DEADLOCK);
  }
  {  // warp 1 is already waiting when warp 0 exits
    Asm s(GpuConfig().imem_base);
    s.csrr(t0, csr::WARP_ID);
    s.bne(t0, zero, "wait");
    s.nop(); s.nop();
    s.ecall();
    s.label("wait");
    s.nx_bar();
    s.ecall();
    expect("deadlock (exit while waiting)", s.finish(), BarrierError::Rule::DEADLOCK);
  }
  return ok;
}

// Encodings in the NEXUS opcode space that are not defined are illegal, so a
// mistyped .insn fails loudly instead of being read as something else (D22).
bool test_custom_opcode_space() {
  bool ok = true;
  const std::vector<std::pair<const char*, uint32_t>> bad = {
    {"funct3 = 1 (unassigned)",   0x0000107Bu},
    {"nx.bar with rd = x5",       0x000002FBu},
    {"nx.bar with funct7 = 1",    0x0200007Bu},
  };
  for (auto& [what, w] : bad) {
    Machine m;
    Asm s(m.entry());
    s.word(w);
    s.ecall();
    try {
      m.run(s.finish(), {});
      std::printf("  %s NOT rejected\n", what);
      ok = false;
    } catch (const SimtError& e) {
      std::printf("  rejected %s: %s\n", what, e.what());
    }
  }
  // And the defined encoding decodes and disassembles as nx.bar.
  ok &= decode(0x0000007Bu).op == Op::NX_BAR && disasm(decode(0x0000007Bu)) == "nx.bar";
  return ok;
}

// Seeded random schedules are reproducible, different seeds differ, and the
// delay scheduler really holds its victim back (D28).
bool test_schedulers() {
  auto run_with = [](std::unique_ptr<Scheduler> sch) {
    Machine m(shape(2, 2));
    Alloc al(m);
    const uint32_t N = m.total_threads();
    uint32_t A = al.words(N), B = al.words(N), C = al.words(N);
    m.mem().write_words(A, std::vector<uint32_t>(N, 1));
    m.mem().write_words(B, std::vector<uint32_t>(N, 2));
    m.gpu.set_scheduler(std::move(sch));
    m.run(vecadd_kernel(m.entry()), {A, B, C});
    bool out_ok = m.mem().read_words(C, N) == std::vector<uint32_t>(N, 3);
    return std::make_pair(m.gpu.schedule(), out_ok);
  };
  auto r7a = run_with(std::make_unique<RandomScheduler>(7));
  auto r7b = run_with(std::make_unique<RandomScheduler>(7));
  auto r8  = run_with(std::make_unique<RandomScheduler>(8));
  bool ok = r7a.second && r7b.second && r8.second;
  ok &= r7a.first == r7b.first;          // same seed, same schedule
  ok &= !(r7a.first == r8.first);        // different seed, different schedule
  std::printf("  seed 7: %.60s...\n", schedule_to_string(r7a.first).c_str());

  auto d = run_with(std::make_unique<DelayScheduler>(WarpSlot{0, 0}, 0, 40));
  bool held = true;
  for (size_t i = 0; i < 40 && i < d.first.size(); ++i)
    held &= !(d.first[i] == WarpSlot{0, 0});
  std::printf("  delay: s0w0 first issues at step %zu\n",
              size_t(std::find(d.first.begin(), d.first.end(), WarpSlot{0, 0}) - d.first.begin()));
  return ok && held && d.second;
}

// Run all self-tests in order and print PASS/FAIL for each.
int run_tests() {
  // clean = a correct program: the checker must report nothing during it.
  struct Test { const char* name; std::function<bool()> fn; bool clean = true; };
  const std::vector<Test> tests = {
    {"vecadd (1 SM x 1 warp)",                 test_vecadd},
    {"saxpy grid-stride loop (1 x 1)",         test_saxpy_loop},
    {"call + per-thread stack (1 x 1)",        test_call_and_stack},
    {"ISA corner cases",                       test_isa_corners},
    {"error detection",                        test_error_detection, false},
    {"multi-warp vecadd (1 SM x 4 warps)",     test_multiwarp_vecadd},
    {"multi-warp saxpy (1 x 4)",               test_multiwarp_saxpy},
    {"2-SM vecadd (2 SMs x 2 warps)",          test_2sm_vecadd},
    {"2-SM saxpy (2 x 2)",                     test_2sm_saxpy},
    {"2-SM call + per-thread stack (2 x 2)",   test_2sm_call_and_stack},
    {"shared memory is per SM (2 x 1)",        test_shared_is_per_sm},
    {"schedule record + replay (2 x 2)",       test_schedule_record_replay},
    {"2-SM error names the SM",                test_2sm_error_location, false},
    {"atomic counter (2 x 2, amoadd.w)",       test_atomic_counter_2sm},
    {"AMO operations, lane order",             test_amo_operations},
    {"LR/SC reservations",                     test_lr_sc, false},
    {"nx.bar exchange (1 x 4)",                test_barrier_exchange, false},
    {"nx.bar exchange per SM (2 x 2)",         test_barrier_exchange_2sm, false},
    {"nx.bar in a loop (1 x 4)",               test_barrier_in_loop},
    {"nx.bar misuse detected",                 test_barrier_errors, false},
    {"custom-3 opcode space",                  test_custom_opcode_space, false},
    {"random and delay schedulers (2 x 2)",    test_schedulers},
  };
  int failed = 0;
  for (auto& t : tests) {
    std::printf("=== %s ===\n", t.name);
    bool ok = false;
    g_findings = 0;
    try {
      ok = t.fn();
    } catch (const std::exception& e) {
      std::printf("  unexpected exception: %s\n", e.what());
    }
    if (t.clean && g_findings) {
      std::printf("  correct program, but the checker reported %llu finding(s)\n",
                  (unsigned long long)g_findings);
      ok = false;
    }
    std::printf("%s\n\n", ok ? "PASS" : "FAIL");
    failed += !ok;
  }
  std::printf("%zu/%zu tests passed\n", tests.size() - failed, tests.size());
  return failed ? 1 : 0;
}

std::string read_file(const char* path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error(std::string("cannot open ") + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

// -b file.bin: run a raw binary with no inputs set up (mainly for experiments;
// `./nexus <kernel>` is the normal way to run a kernel with its inputs).
// --dump prints memory afterwards, --record/--replay save or follow a
// schedule, --trace writes a trace for the viewer.
struct Dump { uint32_t addr = 0, count = 0; };

int run_binary(const char* path, const GpuConfig& cfg, const char* record, const char* replay,
               const Dump& dump, const char* trace) {
  Machine m(cfg);
  if (trace) m.gpu.start_trace();
  m.gpu.imem().load_binary(path);
  std::string lines(path);
  if (lines.size() > 4 && lines.substr(lines.size() - 4) == ".bin")
    m.gpu.load_source(lines.substr(0, lines.size() - 4) + ".lines");
  if (replay)
    m.gpu.set_scheduler(std::make_unique<ReplayScheduler>(schedule_from_string(read_file(replay))));
  m.gpu.launch(m.entry());
  int rc = 0;
  Tracer::Outcome out;
  out.kernel = path;
  out.label = "run";
  out.scheduler = m.gpu.scheduler().name();
  try {
    m.gpu.run();
  } catch (const SimtError& e) {
    std::printf("error: %s\n", e.what());
    m.gpu.sm(e.sm()).regs().dump(e.warp());
    out.finished = false;
    out.error = e.what();
    rc = 1;
  } catch (const ScheduleError& e) {
    std::printf("schedule error: %s\n", e.what());
    out.finished = false;
    out.error = e.what();
    rc = 1;
  }
  if (trace) {
    std::ofstream f(trace);
    m.gpu.tracer()->write_json(f, out);
    std::printf("trace (%llu steps) written to %s\n",
                (unsigned long long)m.gpu.tracer()->steps(), trace);
  }
  if (record) {
    std::ofstream(record) << schedule_to_string(m.gpu.schedule()) << "\n";
    std::printf("schedule (%zu steps) written to %s\n", m.gpu.schedule().size(), record);
  }
  if (rc == 0) {
    m.gpu.print_stats();
    if (dump.count) {
      std::vector<uint32_t> w = m.mem().read_words(dump.addr, dump.count);
      for (uint32_t i = 0; i < dump.count; ++i)
        std::printf("%s0x%08x: %u", i % 4 ? "   " : (i ? "\n" : ""), dump.addr + 4 * i, w[i]);
      std::printf("\n");
    } else {
      m.gpu.sm(0).regs().dump(0);
    }
  }
  return rc;
}

void usage() {
  std::printf("usage: nexus [-t] [--sms N] [--warps N] [--regfile | -b <program.bin>\n"
              "             [--record <file>] [--replay <file>] [--trace <file.json>]\n"
              "             [--dump <addr> <n>]]\n"
              "  (no args)          run the functional tests\n"
              "  -t                 trace every warp instruction\n"
              "  --sms N            SMs in the GPU for -b (default 1)\n"
              "  --warps N          warps per SM for -b (default 1)\n"
              "  -b <file>          run a raw RV32 binary loaded at 0x80000000\n"
              "  --record <file>    write the issued schedule to <file>\n"
              "  --replay <file>    issue warps exactly as recorded in <file>\n"
              "  --trace <file>     write an execution trace (JSON) for the viewer (D33)\n"
              "  --dump <addr> <n>  after -b, print n words of global memory from addr\n"
              "  --corpus <dir>     run the kernel corpus (built binaries in <dir>)\n"
              "  --out <dir>        corpus results directory (default: results)\n"
              "  --seeds N          random schedules per kernel and config (default 20)\n"
              "  --only <name>      with --corpus: only this folder (matmul) or kernel (matmul-no)\n"
              "  --viewer <file>    viewer page to embed traces in (default viewer/nexus_viewer.html)\n"
              "  --regfile          run the register file port-model demo\n");
}

} // namespace

// Parse the options, then run the corpus, a binary, or the self-tests.
int main(int argc, char** argv) {
  const char* binary = nullptr;
  const char* record = nullptr;
  const char* replay = nullptr;
  const char* trace = nullptr;
  Dump dump;
  GpuConfig cfg;
  const char* corpus_dir = nullptr;
  std::string out_dir = "results";
  uint32_t seeds = 20;
  std::string only, viewer = "viewer/nexus_viewer.html";
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "-t")) g_trace = true;
    else if (!std::strcmp(argv[i], "--regfile")) return run_regfile_demo();
    else if (!std::strcmp(argv[i], "-b") && i + 1 < argc) binary = argv[++i];
    else if (!std::strcmp(argv[i], "--sms") && i + 1 < argc) cfg.num_sms = uint32_t(std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--warps") && i + 1 < argc) cfg.warps_per_sm = uint32_t(std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    else if (!std::strcmp(argv[i], "--viewer") && i + 1 < argc) viewer = argv[++i];
    else if (!std::strcmp(argv[i], "--record") && i + 1 < argc) record = argv[++i];
    else if (!std::strcmp(argv[i], "--replay") && i + 1 < argc) replay = argv[++i];
    else if (!std::strcmp(argv[i], "--trace") && i + 1 < argc) trace = argv[++i];
    else if (!std::strcmp(argv[i], "--corpus") && i + 1 < argc) corpus_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--seeds") && i + 1 < argc) seeds = uint32_t(std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--dump") && i + 2 < argc) {
      dump.addr = uint32_t(std::strtoul(argv[i + 1], nullptr, 0));
      dump.count = uint32_t(std::strtoul(argv[i + 2], nullptr, 0));
      i += 2;
    }
    else { usage(); return 1; }
  }
  std::printf("NEXUS SIMT functional simulator\n\n");
  if (corpus_dir) return nexus::run_corpus(corpus_dir, out_dir, seeds, only, viewer);
  return binary ? run_binary(binary, cfg, record, replay, dump, trace) : run_tests();
}

// NEXUS GPU simulator - the GPU: several SMs, shared memories, warp scheduling
#pragma once

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "memory.h"
#include "simt_core.h"
#include "trace.h"

namespace nexus {

// One schedulable unit: warp `warp` of SM `sm`.
struct WarpSlot {
  uint32_t sm   = 0;
  uint32_t warp = 0;
  bool operator==(const WarpSlot& o) const { return sm == o.sm && warp == o.warp; }
};

// A schedule is the exact sequence of warp instructions the GPU issued. Text
// form: "s0w0 s1w0x3 s0w1" (x3 = the same slot three times in a row) (D21).
using Schedule = std::vector<WarpSlot>;
std::string schedule_to_string(const Schedule& s);
Schedule    schedule_from_string(const std::string& text);

// Raised when a replayed schedule cannot be followed (the program or its input
// changed since the schedule was recorded).
class ScheduleError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// Decides which warp issues next. Execution never depends on anything but
// this choice, so swapping the policy changes only the interleaving (D21).
class Scheduler {
public:
  virtual ~Scheduler() = default;
  virtual std::string name() const = 0;
  // slots: every warp in the GPU, in a fixed order. runnable: indices into
  // slots of warps that can issue now (never empty). Returns one of them.
  virtual size_t pick(const std::vector<WarpSlot>& slots, const std::vector<size_t>& runnable) = 0;
  virtual void reset() {}
};

// Fair rotation over the fixed slot order; the default policy.
class RoundRobinScheduler : public Scheduler {
public:
  std::string name() const override { return "round-robin"; }
  size_t pick(const std::vector<WarpSlot>& slots, const std::vector<size_t>& runnable) override;
  void reset() override { last_ = SIZE_MAX; }
private:
  size_t last_ = SIZE_MAX;
};

// Re-issues a recorded schedule step for step, so any interleaving that
// exposed a bug can be reproduced exactly.
class ReplayScheduler : public Scheduler {
public:
  explicit ReplayScheduler(Schedule s) : sched_(std::move(s)) {}
  std::string name() const override { return "replay"; }
  size_t pick(const std::vector<WarpSlot>& slots, const std::vector<size_t>& runnable) override;
  void reset() override { pos_ = 0; }
private:
  Schedule sched_;
  size_t pos_ = 0;
};

// Picks uniformly among runnable warps using a seeded generator, so the same
// seed always gives the same schedule on every platform (D28).
class RandomScheduler : public Scheduler {
public:
  explicit RandomScheduler(uint32_t seed) : seed_(seed), rng_(seed) {}
  std::string name() const override { return "random(seed " + std::to_string(seed_) + ")"; }
  size_t pick(const std::vector<WarpSlot>& slots, const std::vector<size_t>& runnable) override;
  void reset() override { rng_.seed(seed_); }
private:
  uint32_t seed_;
  std::mt19937 rng_;       // output sequence is fixed by the C++ standard
};

// Round-robin, except that one warp is held back for `length` steps starting
// at step `start`, unless nothing else can run (D28). This is the CHESS-style
// "make one thread slow" experiment.
class DelayScheduler : public Scheduler {
public:
  DelayScheduler(WarpSlot victim, uint64_t start, uint64_t length)
    : victim_(victim), start_(start), length_(length) {}
  std::string name() const override;
  size_t pick(const std::vector<WarpSlot>& slots, const std::vector<size_t>& runnable) override;
  void reset() override { rr_.reset(); step_ = 0; }
private:
  WarpSlot victim_;
  uint64_t start_, length_, step_ = 0;
  RoundRobinScheduler rr_;
};

// The GPU's shape and its address map (all addresses are 32-bit):
//
//   0x1000_0000  global memory (1 MB)      shared by all SMs
//   0x2000_0000  shared memory (16 KB)     same address on every SM, but each
//                                          SM has its own private copy (D20)
//   0x3000_0000  buffers from alloc()      one region per buffer, unmapped
//                                          guard gap after each (D29)
//   0x8000_0000  instruction memory        the kernel's code (D4, D8)
//   0xFFFF_0000  top of the stacks         8 KB per thread, growing down (D18)
//
// Any address outside these regions faults.
struct GpuConfig {
  uint32_t num_sms          = 1;
  uint32_t warps_per_sm     = 1;
  uint32_t threads_per_warp = 32;
  uint32_t imem_base   = 0x80000000;   // kernel entry; matches the toolchain's link address
  uint32_t imem_size   = 64u << 10;
  uint32_t global_base = 0x10000000;   // host-visible buffers, shared by all SMs
  uint32_t global_size = 1u << 20;
  uint32_t stack_top   = 0xFFFF0000;   // private stacks grow down from here
  uint32_t stack_size  = 8u << 10;     // per thread
  uint32_t shared_base = 0x20000000;   // per-SM shared-memory window
  uint32_t shared_size = 16u << 10;
  uint32_t heap_base   = 0x30000000;   // per-buffer allocations with guard gaps (D29)
  uint32_t heap_guard  = 4u << 10;
};

class Gpu {
public:
  struct Totals {
    uint64_t warp_instrs = 0, thread_instrs = 0, branches = 0, loads = 0, stores = 0;
    uint64_t atomics = 0, barriers = 0;
  };

  explicit Gpu(const GpuConfig& cfg = GpuConfig());

  InstrMemory& imem()   { return imem_; }
  DataMemory&  global() { return global_; }
  Checker&     checker() { return checker_; }

  // Loads a `.lines` table so every error and finding names a line of C (D32).
  bool load_source(const std::string& lines_path);
  const SourceMap& source() const { return source_; }

  // Record an execution trace of the next run (D33); nullptr when not tracing.
  Tracer& start_trace(uint64_t max_steps = 200000);
  Tracer* tracer() { return tracer_.get(); }

  // A separate region per buffer, with an unmapped guard gap after it, so an
  // access even one word past a buffer faults (D29). Returns the base address.
  uint32_t alloc(const std::string& name, uint32_t bytes);
  SimtCore&    sm(uint32_t i) { return *sms_.at(i); }
  const GpuConfig& config() const { return cfg_; }

  void set_scheduler(std::unique_ptr<Scheduler> s) { sched_ = std::move(s); }
  Scheduler& scheduler() { return *sched_; }

  // Every SM starts every warp at entry (grid = one block per SM, D19).
  void launch(uint32_t entry, const std::vector<uint32_t>& args = {});

  // Issue warp instructions, one at a time as the scheduler picks them,
  // until every warp has finished. The issued sequence is recorded. Warps
  // waiting at a barrier are not offered to the scheduler.
  void run(uint64_t max_instrs = 1000000);

  bool any_active() const;
  const Schedule& schedule() const { return schedule_; }

  Totals totals() const;
  void print_stats() const;
  void set_trace(bool on);

private:
  GpuConfig cfg_;
  InstrMemory imem_;
  DataMemory  global_;
  ReservationSet resv_;                  // LR/SC reservations of every thread (D24)
  Checker checker_;                      // race / init / barrier analysis (D26, D27)
  SourceMap source_;                     // pc -> line of C, when available (D32)
  uint32_t heap_next_;
  std::vector<std::unique_ptr<SimtCore>> sms_;
  std::vector<WarpSlot> slots_;
  std::unique_ptr<Scheduler> sched_;
  Schedule schedule_;
  std::unique_ptr<Tracer> tracer_;
};

} // namespace nexus

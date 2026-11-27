// NEXUS GPU simulator - execution trace for the viewer (D33)
//
// A trace is everything the viewer needs to replay one run on screen: which
// warp issued at every step (the schedule), its PC and lane mask, the memory
// words each lane touched and the values involved, barrier arrivals and
// releases, warp exits, every finding with every place it occurred, and how
// the run ended. It is written as one JSON file per run.
//
// Recording is off unless asked for (Gpu::start_trace), so normal runs pay
// nothing. The trace is a by-product of a run, never an input to one: the same
// schedule replayed with or without tracing executes identically.
#pragma once

#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include "checker.h"

namespace nexus {

class Gpu;

class Tracer {
public:
  // How the run ended and what it was for; filled in by whoever ran it.
  struct Outcome {
    std::string kernel;            // e.g. "reduce/sum-nobar-yes"
    std::string label;             // e.g. "fail", "pass", "run"
    std::string scheduler;         // e.g. "random(seed 7)"
    bool        finished = true;   // false: stopped by an error
    std::string error;             // error message (finished == false)
    std::string error_kind;        // "oob", "barrier_divergence", ...
    std::string output = "unchecked";   // "correct" | "wrong" | "unchecked"
    uint32_t    out_addr = 0;      // output buffer, for expected-vs-got
    std::vector<uint32_t> expected, got;
  };

  explicit Tracer(Gpu& gpu, uint64_t max_steps = 200000) : gpu_(gpu), max_steps_(max_steps) {}

  // Called by the GPU around every issued warp instruction.
  void begin_step(uint64_t step, uint32_t sm, uint32_t warp, uint32_t pc, uint32_t mask);
  void end_step(bool at_barrier, bool released, bool exited);
  // Called by the SM for every lane's memory access.
  void on_access(const MemAccess& a);

  uint64_t steps() const { return steps_.size(); }
  bool truncated() const { return truncated_; }

  void write_json(std::ostream& os, const Outcome& out) const;

private:
  struct Access { uint32_t lane, addr, value; };
  struct Step {
    uint32_t sm, warp, pc, mask;
    int      kind = -1;            // -1: no memory access; else MemAccess::Kind
    uint32_t space = 0;
    uint8_t  bar = 0;              // 1 = arrived and waits, 2 = arrived and released all, 3 = exited
    std::vector<Access> acc;
  };
  struct InitWord { uint32_t space, addr, value; };

  void snapshot();                 // memory as the host left it, before step 0

  Gpu& gpu_;
  uint64_t max_steps_;
  bool truncated_ = false, snapped_ = false;
  std::vector<Step> steps_;
  std::vector<InitWord> init_;
};

} // namespace nexus

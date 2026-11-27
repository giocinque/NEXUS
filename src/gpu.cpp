// NEXUS GPU simulator - the GPU: several SMs, shared memories, warp scheduling
//
// What this file does
// --------------------
// The Gpu is everything above one SM:
//   * the SMs themselves (simt_core.cpp), each with its warps and shared memory;
//   * what all SMs share: instruction memory, global memory (buffers and
//     stacks), the LR/SC reservations and the checker;
//   * the scheduler, which decides which warp issues the next instruction.
//
// The main loop is Gpu::run(): repeatedly collect the warps that can run, ask
// the scheduler to pick one, and let that warp execute one instruction. The
// list of picks is recorded as the run's *schedule*. Because the scheduler's
// choice is the only thing that differs between runs of the same kernel and
// input, replaying a recorded schedule reproduces a run exactly (D21).
#include "gpu.h"
#include "decode.h"

#include <cstdio>
#include <sstream>

namespace nexus {

// ---------------------------------------------------------------------------
// Schedule text form
// ---------------------------------------------------------------------------

// A schedule as text, e.g. "s0w0 s0w1x3 s1w0": SM 0 warp 0 issues one
// instruction, then SM 0 warp 1 issues three in a row, then SM 1 warp 0.
// Consecutive repeats are compressed with xN to keep the files short.
std::string schedule_to_string(const Schedule& s) {
  std::string out;
  for (size_t i = 0; i < s.size();) {
    size_t j = i;
    while (j < s.size() && s[j] == s[i]) ++j;
    if (!out.empty()) out += ' ';
    out += "s" + std::to_string(s[i].sm) + "w" + std::to_string(s[i].warp);
    if (j - i > 1) out += "x" + std::to_string(j - i);
    i = j;
  }
  return out;
}

// The reverse: read such a text back into a list of warp slots.
Schedule schedule_from_string(const std::string& text) {
  Schedule s;
  std::istringstream in(text);
  std::string tok;
  while (in >> tok) {
    unsigned sm = 0, warp = 0, count = 1;
    int used = 0;
    if (std::sscanf(tok.c_str(), "s%uw%u%n", &sm, &warp, &used) != 2)
      throw ScheduleError("bad schedule token '" + tok + "'");
    if (tok[size_t(used)] == 'x' && std::sscanf(tok.c_str() + used, "x%u", &count) != 1)
      throw ScheduleError("bad repeat count in '" + tok + "'");
    s.insert(s.end(), count, WarpSlot{sm, warp});
  }
  return s;
}

// ---------------------------------------------------------------------------
// Schedulers
// ---------------------------------------------------------------------------

// Each scheduler's pick() gets the list of runnable warps (indices into the
// fixed slot order) and returns one of them.
//
// Round-robin: take turns. Choose the first runnable warp after the one picked
// last time, wrapping around to the start.
size_t RoundRobinScheduler::pick(const std::vector<WarpSlot>& slots,
                                 const std::vector<size_t>& runnable) {
  // First runnable slot after the last one picked, wrapping around.
  size_t best = runnable.front();
  for (size_t r : runnable) {
    if (last_ == SIZE_MAX || r > last_) { best = r; break; }
  }
  (void)slots;
  last_ = best;
  return best;
}

// Replay: issue exactly the warp the recorded schedule says for this step. If
// that warp cannot run (the kernel or its input changed), stop with an error
// rather than silently diverging from the recording.
size_t ReplayScheduler::pick(const std::vector<WarpSlot>& slots,
                             const std::vector<size_t>& runnable) {
  if (pos_ >= sched_.size())
    throw ScheduleError("replay ran out of recorded steps at step " + std::to_string(pos_));
  const WarpSlot want = sched_[pos_];
  for (size_t r : runnable) {
    if (slots[r] == want) { ++pos_; return r; }
  }
  throw ScheduleError("replay step " + std::to_string(pos_) + " wants s" +
                      std::to_string(want.sm) + "w" + std::to_string(want.warp) +
                      ", which is not runnable");
}

// Random: any runnable warp, chosen by a seeded generator (mt19937), so the
// same seed gives the same schedule every time and on every computer (D28).
size_t RandomScheduler::pick(const std::vector<WarpSlot>&, const std::vector<size_t>& runnable) {
  // rng() % n rather than std::uniform_int_distribution, whose algorithm is
  // left to each standard library; this keeps seeds portable (D28).
  return runnable[rng_() % runnable.size()];
}

// Delay: behave like round-robin, except that one chosen warp (the victim) is
// held back for `length` steps starting at step `start`, as long as some other
// warp can run. This makes one warp very late, the situation in which missing
// barriers and wrong flag orderings show up (D28).
std::string DelayScheduler::name() const {
  return "delay(s" + std::to_string(victim_.sm) + "w" + std::to_string(victim_.warp) + ", from " +
         std::to_string(start_) + ", for " + std::to_string(length_) + ")";
}

size_t DelayScheduler::pick(const std::vector<WarpSlot>& slots,
                            const std::vector<size_t>& runnable) {
  const bool holding = step_ >= start_ && step_ < start_ + length_;
  ++step_;
  if (holding) {
    std::vector<size_t> others;
    for (size_t r : runnable)
      if (!(slots[r] == victim_)) others.push_back(r);
    if (!others.empty()) return rr_.pick(slots, others);
  }
  return rr_.pick(slots, runnable);
}

// ---------------------------------------------------------------------------
// Gpu
// ---------------------------------------------------------------------------

// Build the GPU: map global memory and the stacks, create the SMs, connect
// them to the shared checker and line table, and fix the order of warp slots.
Gpu::Gpu(const GpuConfig& cfg)
  : cfg_(cfg)
  , imem_(cfg.imem_base, cfg.imem_size)
  , heap_next_(cfg.heap_base)
  , sched_(std::make_unique<RoundRobinScheduler>()) {
  if (cfg.num_sms == 0)
    throw std::invalid_argument("Gpu: num_sms must be at least 1");

  global_.map("global", cfg.global_base, cfg.global_size);

  // One private stack per thread in the whole GPU, all in one region below
  // stack_top. A thread's slice is picked by its global thread ID (D18).
  uint32_t threads = cfg.num_sms * cfg.warps_per_sm * cfg.threads_per_warp;
  uint32_t total = threads * cfg.stack_size;
  global_.map("stack", cfg.stack_top - total, total);

  for (uint32_t s = 0; s < cfg.num_sms; ++s) {
    CoreConfig cc;
    cc.num_warps   = cfg.warps_per_sm;
    cc.num_threads = cfg.threads_per_warp;
    cc.core_id     = s;
    cc.num_cores   = cfg.num_sms;
    cc.stack_top   = cfg.stack_top;
    cc.stack_size  = cfg.stack_size;
    cc.shared_base = cfg.shared_base;
    cc.shared_size = cfg.shared_size;
    sms_.push_back(std::make_unique<SimtCore>(cc, imem_, global_, resv_));
    sms_.back()->set_checker(&checker_);
    sms_.back()->set_source(&source_);
  }
  checker_.set_source(&source_);
  checker_.configure(cfg.num_sms, cfg.warps_per_sm);

  // Fixed slot order, SM-interleaved (s0w0, s1w0, s0w1, s1w1, ...), so the
  // default rotation advances every SM evenly, as if they ran side by side.
  for (uint32_t w = 0; w < cfg.warps_per_sm; ++w)
    for (uint32_t s = 0; s < cfg.num_sms; ++s)
      slots_.push_back({s, w});
}

// Record the next run for the viewer (D33). Off unless asked for.
Tracer& Gpu::start_trace(uint64_t max_steps) {
  tracer_ = std::make_unique<Tracer>(*this, max_steps);
  for (auto& sm : sms_) sm->set_tracer(tracer_.get());
  return *tracer_;
}

// Load the kernel's line table (pc -> line of C, D32) so messages name lines.
bool Gpu::load_source(const std::string& lines_path) {
  return source_.load(lines_path);
}

// Allocate a buffer in global memory for the host (inputs and outputs). Each
// buffer is its own mapped region, and the next one starts after an unmapped
// guard gap rounded up to 4 KB. An access just past the end of a buffer
// therefore lands in the gap and faults: off-by-one bugs are caught (D29).
uint32_t Gpu::alloc(const std::string& name, uint32_t bytes) {
  bytes = (bytes + 3) & ~3u;
  uint32_t base = heap_next_;
  global_.map(name, base, bytes);
  heap_next_ = base + ((bytes + cfg_.heap_guard + 0xFFF) & ~0xFFFu);   // leave a guard gap
  return base;
}

// Console trace of every instruction on every SM (`nexus -t`).
void Gpu::set_trace(bool on) {
  for (auto& sm : sms_) sm->set_trace(on);
}

// Start a kernel on every SM, and reset everything a run depends on, so that
// two launches of the same kernel with the same scheduler behave identically.
void Gpu::launch(uint32_t entry, const std::vector<uint32_t>& args) {
  for (auto& sm : sms_) sm->launch(entry, args);
  resv_.clear();
  checker_.reset();
  sched_->reset();
  schedule_.clear();
}

// True while any warp on any SM has not exited.
bool Gpu::any_active() const {
  for (auto& sm : sms_)
    if (sm->any_active()) return true;
  return false;
}

// Run the launched kernel to completion, one warp instruction per step.
// Stops when every warp has exited, or with an error (from an SM, or the
// instruction limit, which catches kernels that never finish).
void Gpu::run(uint64_t max_instrs) {
  std::vector<size_t> runnable;
  runnable.reserve(slots_.size());
  for (;;) {
    runnable.clear();
    // 1. Which warps can issue now? (not exited, not waiting at a barrier)
    for (size_t i = 0; i < slots_.size(); ++i)
      if (sms_[slots_[i].sm]->warp_runnable(slots_[i].warp)) runnable.push_back(i);
    if (runnable.empty()) {
      if (!any_active()) {                 // every warp has exited: done
        checker_.finish();
        return;
      }
      // Unreachable while nx.bar reports deadlocks as they arise (D25);
      // kept so a future instruction that blocks warps cannot hang the model.
      throw SimtError("no runnable warp, but some warps have not exited", 0, 0, 0);
    }

    // 2. The scheduler picks one of them.
    size_t pick = sched_->pick(slots_, runnable);
    const WarpSlot slot = slots_.at(pick);
    SimtCore& sm = *sms_[slot.sm];
    if (!sm.warp_runnable(slot.warp))
      throw ScheduleError(sched_->name() + " scheduler picked a warp that cannot run");

    // 3. Too many steps: the kernel probably loops forever. Report where.
    if (schedule_.size() >= max_instrs) {
      uint32_t pc = sm.warp(slot.warp).pc;
      uint32_t waiting = 0;
      for (auto& s : sms_) waiting += s->warps_at_barrier();
      char buf[192];
      std::snprintf(buf, sizeof(buf), "sm %u warp %u pc 0x%08x: instruction limit (%llu) exceeded%s",
                    slot.sm, slot.warp, pc, (unsigned long long)max_instrs,
                    waiting ? " while other warps wait at a barrier" : "");
      throw SimtError(buf, slot.sm, slot.warp, pc, SimtError::Kind::LIMIT);
    }
    // 4. Record the pick, tell the checker which step this is, and execute one
    //    instruction of that warp.
    checker_.set_step(schedule_.size());
    schedule_.push_back(slot);
    if (!tracer_) {
      sm.step(slot.warp);
      continue;
    }
    // Tracing (D33): note the warp before it issues, then what it became.
    const auto& w = sm.warp(slot.warp);
    const uint32_t pc_before = w.pc;
    tracer_->begin_step(schedule_.size() - 1, slot.sm, slot.warp, w.pc, w.tmask);
    sm.step(slot.warp);
    const bool was_bar = decode(imem_.fetch(pc_before)).op == Op::NX_BAR;
    tracer_->end_step(w.at_barrier, was_bar && !w.at_barrier, !w.active);
  }
}

// Statistics summed over all SMs.
Gpu::Totals Gpu::totals() const {
  Totals t;
  for (auto& sm : sms_) {
    const auto& s = sm->stats();
    t.warp_instrs += s.warp_instrs;
    t.thread_instrs += s.thread_instrs;
    t.branches += s.branches;
    t.loads += s.loads;
    t.stores += s.stores;
    t.atomics += s.atomics;
    t.barriers += s.barriers;
  }
  return t;
}

// Print the statistics. lane_utilization = how many lanes were active on
// average per warp instruction (100% here, since warps never diverge).
void Gpu::print_stats() const {
  Totals t = totals();
  uint64_t lane_loads = global_.stats().loads, lane_stores = global_.stats().stores;
  for (auto& sm : sms_) {
    lane_loads += sm->shared().stats().loads;
    lane_stores += sm->shared().stats().stores;
  }
  double util = t.warp_instrs
      ? 100.0 * double(t.thread_instrs) / double(t.warp_instrs * cfg_.threads_per_warp) : 0.0;
  std::printf("GPU stats: %u SM x %u warps x %u lanes, scheduler=%s\n", cfg_.num_sms,
              cfg_.warps_per_sm, cfg_.threads_per_warp, sched_->name().c_str());
  std::printf("  warp_instrs=%llu thread_instrs=%llu lane_utilization=%.1f%% "
              "branches=%llu loads=%llu stores=%llu lane_loads=%llu lane_stores=%llu\n",
              (unsigned long long)t.warp_instrs, (unsigned long long)t.thread_instrs, util,
              (unsigned long long)t.branches, (unsigned long long)t.loads,
              (unsigned long long)t.stores, (unsigned long long)lane_loads,
              (unsigned long long)lane_stores);
  if (t.atomics || t.barriers)
    std::printf("  atomics=%llu barrier_releases=%llu\n", (unsigned long long)t.atomics,
                (unsigned long long)t.barriers);
  if (sms_.size() > 1) {
    std::printf("  per SM:");
    for (auto& sm : sms_)
      std::printf(" sm%u=%llu", sm->config().core_id,
                  (unsigned long long)sm->stats().warp_instrs);
    std::printf(" warp_instrs\n");
  }
}

} // namespace nexus

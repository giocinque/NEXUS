// NEXUS GPU simulator - SIMT functional core (one streaming multiprocessor, SM)
//
// Declares one SM (SimtCore), the errors it can raise, and the LR/SC
// reservation set. Read simt_core.cpp for how one warp instruction executes.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "checker.h"
#include "decode.h"
#include "memory.h"
#include "reg_file.h"

namespace nexus {

class Tracer;   // trace.h (D33)

// CSR numbers shared with the Vortex toolchain (VX_types.toml), so kernels
// compiled against Vortex headers read their IDs the same way here.
namespace csr {
constexpr uint16_t MHARTID     = 0xF14;   // global thread ID across the whole GPU
constexpr uint16_t THREAD_ID   = 0xCC0;   // lane index within the warp
constexpr uint16_t WARP_ID     = 0xCC1;   // warp index within the SM
constexpr uint16_t CORE_ID     = 0xCC2;   // SM index (= block index, see D19)
constexpr uint16_t NUM_THREADS = 0xFC0;   // lanes per warp
constexpr uint16_t NUM_WARPS   = 0xFC1;   // warps per SM
constexpr uint16_t NUM_CORES   = 0xFC2;   // SMs in the GPU
}

// Any architectural error raised while executing a kernel. Carries the SM,
// warp and PC so a failure points at one exact instruction of one warp.
class SimtError : public std::runtime_error {
public:
  enum class Kind { GENERIC, MEMORY_FAULT, ILLEGAL_INSTRUCTION, DIVERGENCE, BARRIER, LIMIT };
  SimtError(const std::string& what, uint32_t sm, uint32_t warp, uint32_t pc,
            Kind kind = Kind::GENERIC)
    : std::runtime_error(what), sm_(sm), warp_(warp), pc_(pc), kind_(kind) {}
  uint32_t sm() const { return sm_; }
  uint32_t warp() const { return warp_; }
  uint32_t pc() const { return pc_; }
  Kind kind() const { return kind_; }
private:
  uint32_t sm_, warp_, pc_;
  Kind kind_;
};

// Active lanes disagreed on the next PC. Lockstep execution with one PC per
// warp cannot follow both paths until split/join reconvergence is added.
class DivergenceError : public SimtError {
public:
  DivergenceError(const std::string& what, uint32_t sm, uint32_t warp, uint32_t pc,
                  uint32_t taken_mask)
    : SimtError(what, sm, warp, pc, Kind::DIVERGENCE), taken_mask_(taken_mask) {}
  uint32_t taken_mask() const { return taken_mask_; }
private:
  uint32_t taken_mask_;
};

// nx.bar misuse (D25). rule says which rule was broken; the message names the
// warps involved and the PCs they are at.
class BarrierError : public SimtError {
public:
  enum class Rule { DIVERGENCE, DEADLOCK, PARTIAL_WARP };
  BarrierError(const std::string& what, Rule rule, uint32_t sm, uint32_t warp, uint32_t pc)
    : SimtError(what, sm, warp, pc, SimtError::Kind::BARRIER), rule_(rule) {}
  Rule rule() const { return rule_; }
private:
  Rule rule_;
};

// LR/SC reservations of every thread in the GPU, shared by all SMs so a store
// on one SM breaks a reservation held on another (D24). A reservation covers
// one aligned word in one memory space (global, or one SM's shared memory).
class ReservationSet {
public:
  void reserve(uint32_t thread, uint32_t space, uint32_t addr);
  // True if `thread` still holds a reservation on (space, addr). The thread's
  // reservation is cleared either way, as RISC-V requires for sc.w.
  bool take(uint32_t thread, uint32_t space, uint32_t addr);
  // Any write to the word breaks every reservation on it.
  void invalidate(uint32_t space, uint32_t addr);
  void clear() { held_.clear(); }
private:
  struct Entry { uint32_t thread, space, word; };
  std::vector<Entry> held_;
};

struct CoreConfig {
  uint32_t num_warps   = 1;           // warps resident on this SM
  uint32_t num_threads = 32;          // lanes per warp; thread mask is 32-bit
  uint32_t core_id     = 0;           // this SM's index
  uint32_t num_cores   = 1;           // SMs in the GPU (for IDs and NUM_CORES)
  uint32_t stack_top   = 0xFFFF0000;  // VX_MEM_STACK_BASE_ADDR (RV32)
  uint32_t stack_size  = 1u << 13;    // per thread, VX_MEM_STACK_LOG2_SIZE
  uint32_t shared_base = 0x20000000;  // per-SM shared-memory window (D20)
  uint32_t shared_size = 16u << 10;   // 16 KB; 0 = no shared memory
};

// One SM: its warps, its register file and its private shared memory.
// Instruction memory and global data memory belong to the GPU and are shared
// by all SMs. Which warp runs next is decided outside the SM (D21).
class SimtCore {
public:
  // Kernels that `ret` from their entry function jump here, which ends the warp.
  static constexpr uint32_t EXIT_PC = 0;

  struct Warp {
    uint32_t id         = 0;
    uint32_t pc         = 0;
    uint32_t tmask      = 0;          // bit t set = lane t executes
    bool     active     = false;      // false once the warp has exited
    bool     at_barrier = false;      // waiting at nx.bar (not runnable)
    uint64_t instrs     = 0;
  };

  struct Stats {
    uint64_t warp_instrs   = 0;       // instructions issued (one per warp step)
    uint64_t thread_instrs = 0;       // sum of active lanes over all issued instructions
    uint64_t branches      = 0;
    uint64_t loads         = 0;       // warp-level load instructions
    uint64_t stores        = 0;
    uint64_t atomics       = 0;       // warp-level lr/sc/amo instructions
    uint64_t barriers      = 0;       // barrier releases (all warps of the SM passed)
  };

  SimtCore(const CoreConfig& cfg, InstrMemory& imem, DataMemory& global, ReservationSet& resv);

  // Start every warp at entry with all lanes active. args are copied into
  // a0..a7 of every lane (uniform kernel parameters).
  void launch(uint32_t entry, const std::vector<uint32_t>& args = {});

  // Execute one instruction of warp `warp_idx`.
  void step(uint32_t warp_idx);

  bool warp_active(uint32_t warp_idx) const { return warps_.at(warp_idx).active; }
  // Can issue now: not exited and not waiting at a barrier.
  bool warp_runnable(uint32_t warp_idx) const {
    const Warp& w = warps_.at(warp_idx);
    return w.active && !w.at_barrier;
  }
  bool any_active() const;
  uint32_t warps_at_barrier() const;

  // Global thread ID: unique across all SMs; selects the thread's private stack.
  static uint32_t global_thread_id(const CoreConfig& cfg, uint32_t warp, uint32_t lane) {
    return (cfg.core_id * cfg.num_warps + warp) * cfg.num_threads + lane;
  }

  void set_trace(bool on) { trace_ = on; }
  void set_checker(Checker* c) { checker_ = c; }
  void set_source(const SourceMap* src) { src_ = src; }
  void set_tracer(Tracer* t) { tracer_ = t; }
  const Stats& stats() const { return stats_; }

  RegFile&          regs()        { return rf_; }
  DataMemory&       shared()      { return shared_; }
  const DataMemory& shared() const { return shared_; }
  const Warp&       warp(uint32_t i) const { return warps_.at(i); }
  const CoreConfig& config() const { return cfg_; }

private:
  uint32_t csr_read(const Warp& w, uint32_t lane, uint16_t addr) const;
  uint32_t full_mask() const;
  DataMemory& mem_for(uint32_t addr);   // shared window -> this SM, else global
  uint32_t space_of(uint32_t addr) const; // 0 = global, 1 + SM ID = that SM's shared
  bool in_shared(uint32_t addr) const;
  void arrive_at_barrier(Warp& w);
  void check_exit(const Warp& w);
  [[noreturn]] void fail(const Warp& w, const std::string& msg,
                         SimtError::Kind kind = SimtError::Kind::GENERIC) const;
  std::string where(const Warp& w) const;
  // Reports one lane's access to the checker, including uninitialized reads.
  void observe(const Warp& w, uint32_t lane, uint32_t pc, MemAccess::Kind kind, uint32_t addr,
               uint32_t size, uint32_t value);

  CoreConfig cfg_;
  InstrMemory& imem_;
  DataMemory&  global_;
  ReservationSet& resv_;
  DataMemory   shared_;
  RegFile rf_;
  std::vector<Warp> warps_;
  Stats stats_;
  bool trace_ = false;
  Checker* checker_ = nullptr;
  const SourceMap* src_ = nullptr;
  Tracer* tracer_ = nullptr;
  std::string src(uint32_t pc) const { return src_ ? src_->suffix(pc) : ""; }
};

} // namespace nexus

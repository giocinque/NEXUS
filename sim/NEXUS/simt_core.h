// NEXUS GPU simulator - SIMT functional core
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "decode.h"
#include "memory.h"
#include "reg_file.h"

namespace nexus {

// CSR numbers shared with the Vortex toolchain (VX_types.toml), so kernels
// compiled against Vortex headers read their IDs the same way here.
namespace csr {
constexpr uint16_t MHARTID     = 0xF14;
constexpr uint16_t THREAD_ID   = 0xCC0;   // lane index within the warp
constexpr uint16_t WARP_ID     = 0xCC1;
constexpr uint16_t CORE_ID     = 0xCC2;
constexpr uint16_t NUM_THREADS = 0xFC0;
constexpr uint16_t NUM_WARPS   = 0xFC1;
constexpr uint16_t NUM_CORES   = 0xFC2;
}

// Any architectural error raised while executing a kernel.
class SimtError : public std::runtime_error {
public:
  SimtError(const std::string& what, uint32_t warp, uint32_t pc)
    : std::runtime_error(what), warp_(warp), pc_(pc) {}
  uint32_t warp() const { return warp_; }
  uint32_t pc() const { return pc_; }
private:
  uint32_t warp_, pc_;
};

// Active lanes disagreed on the next PC. Lockstep execution with one PC per
// warp cannot follow both paths until split/join reconvergence is added.
class DivergenceError : public SimtError {
public:
  DivergenceError(const std::string& what, uint32_t warp, uint32_t pc, uint32_t taken_mask)
    : SimtError(what, warp, pc), taken_mask_(taken_mask) {}
  uint32_t taken_mask() const { return taken_mask_; }
private:
  uint32_t taken_mask_;
};

struct CoreConfig {
  uint32_t num_warps   = 1;
  uint32_t num_threads = 32;          // lanes per warp; thread mask is 32-bit
  uint32_t core_id     = 0;
  uint32_t stack_top   = 0xFFFF0000;  // VX_MEM_STACK_BASE_ADDR (RV32)
  uint32_t stack_size  = 1u << 13;    // per thread, VX_MEM_STACK_LOG2_SIZE
};

class SimtCore {
public:
  // Kernels that `ret` from their entry function jump here, which ends the warp.
  static constexpr uint32_t EXIT_PC = 0;

  struct Warp {
    uint32_t id     = 0;
    uint32_t pc     = 0;
    uint32_t tmask  = 0;              // bit t set = lane t executes
    bool     active = false;
    uint64_t instrs = 0;
  };

  struct Stats {
    uint64_t warp_instrs   = 0;       // instructions issued (one per warp step)
    uint64_t thread_instrs = 0;       // sum of active lanes over all issued instructions
    uint64_t branches      = 0;
    uint64_t loads         = 0;       // warp-level load instructions
    uint64_t stores        = 0;
  };

  // Maps the per-thread stack region into dmem.
  SimtCore(const CoreConfig& cfg, InstrMemory& imem, DataMemory& dmem);

  // Start every warp at entry with all lanes active. args are copied into
  // a0..a7 of every lane (uniform kernel parameters).
  void launch(uint32_t entry, const std::vector<uint32_t>& args = {});

  // Execute one instruction for one warp.
  void step(Warp& w);

  // Round-robin over active warps until all finish. Throws SimtError if
  // max_instrs warp instructions are exceeded (runaway kernel).
  void run(uint64_t max_instrs = 1000000);

  bool any_active() const;

  void set_trace(bool on) { trace_ = on; }
  const Stats& stats() const { return stats_; }
  void print_stats() const;

  RegFile&       regs()       { return rf_; }
  const Warp&    warp(uint32_t i) const { return warps_.at(i); }
  const CoreConfig& config() const { return cfg_; }

private:
  uint32_t csr_read(const Warp& w, uint32_t lane, uint16_t addr) const;
  uint32_t full_mask() const;
  [[noreturn]] void fail(const Warp& w, const std::string& msg) const;

  CoreConfig cfg_;
  InstrMemory& imem_;
  DataMemory&  dmem_;
  RegFile rf_;
  std::vector<Warp> warps_;
  Stats stats_;
  bool trace_ = false;
};

} // namespace nexus

// NEXUS GPU simulator - integer register file
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nexus {

// Per-warp, per-thread RISC-V integer register file (RV32: 32 x 32-bit).
// Storage is indexed [warp][thread][reg]. x0 always reads 0; writes to it are ignored.
//
// Port model: each cycle allows num_read_ports warp-wide reads and
// num_write_ports warp-wide writes through the port_* functions. When the
// ports are used up, port_* returns false (port conflict) and the caller must
// retry next cycle. Call tick() once per cycle to free the ports.
// read/write/read_warp/write_warp bypass the port model (debug/functional use).
class RegFile {
public:
  static constexpr uint32_t NUM_REGS = 32;

  struct Stats {
    uint64_t cycles       = 0;
    uint64_t reads        = 0;   // successful port reads
    uint64_t writes       = 0;   // successful port writes
    uint64_t read_stalls  = 0;   // reads rejected: no read port free
    uint64_t write_stalls = 0;   // writes rejected: no write port free
  };

  explicit RegFile(uint32_t num_warps = 4, uint32_t num_threads = 4,
                   uint32_t num_read_ports = 2, uint32_t num_write_ports = 1);

  // Timed (port-limited) warp-wide access. Return false on port conflict.
  bool port_read(uint32_t warp, uint32_t reg, std::vector<uint32_t>& out);
  bool port_write(uint32_t warp, uint32_t reg,
                  const std::vector<uint32_t>& values, uint32_t thread_mask);

  void tick();                           // advance one cycle, free all ports
  const Stats& stats() const { return stats_; }
  void print_stats() const;

  // Single-thread access
  uint32_t read(uint32_t warp, uint32_t thread, uint32_t reg) const;
  void     write(uint32_t warp, uint32_t thread, uint32_t reg, uint32_t value);

  // Warp-wide (SIMT) access: one value per thread.
  // write_warp only updates threads whose bit is set in thread_mask.
  std::vector<uint32_t> read_warp(uint32_t warp, uint32_t reg) const;
  void write_warp(uint32_t warp, uint32_t reg,
                  const std::vector<uint32_t>& values, uint32_t thread_mask);

  void reset();                          // zero everything
  void dump(uint32_t warp) const;        // print one warp's registers

  uint32_t num_warps() const   { return num_warps_; }
  uint32_t num_threads() const { return num_threads_; }

private:
  size_t index(uint32_t warp, uint32_t thread, uint32_t reg) const;

  uint32_t num_warps_;
  uint32_t num_threads_;
  std::vector<uint32_t> regs_;           // flat [warp][thread][reg]

  uint32_t num_read_ports_;
  uint32_t num_write_ports_;
  uint32_t reads_this_cycle_  = 0;
  uint32_t writes_this_cycle_ = 0;
  Stats stats_;
};

} // namespace nexus

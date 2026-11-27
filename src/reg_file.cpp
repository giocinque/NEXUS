// NEXUS GPU simulator - integer register file
//
// What this file does
// --------------------
// Every thread (lane) has its own 32 RISC-V registers x0..x31, each 32 bits.
// One RegFile holds the registers of all warps of one SM, stored in a single
// flat array in the order [warp][thread][register]. Register x0 always reads
// as 0 and ignores writes, as the RISC-V spec requires.
//
// The SM uses the plain read/write functions: a functional simulator does not
// need timing. The port_* functions and tick() model a register file with a
// limited number of read/write ports per cycle; they come from the first
// milestone and are exercised by the register-file demo (`--regfile`), not by
// the SIMT core (D16: functional, not cycle-accurate).
#include "reg_file.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace nexus {

RegFile::RegFile(uint32_t num_warps, uint32_t num_threads,
                 uint32_t num_read_ports, uint32_t num_write_ports)
  : num_warps_(num_warps)
  , num_threads_(num_threads)
  , regs_(size_t(num_warps) * num_threads * NUM_REGS, 0)
  , num_read_ports_(num_read_ports)
  , num_write_ports_(num_write_ports) {
  if (num_threads > 32)
    throw std::invalid_argument("RegFile: num_threads must be <= 32 (thread mask is 32-bit)");
}

// Position of (warp, thread, reg) in the flat array, with bounds checking.
size_t RegFile::index(uint32_t warp, uint32_t thread, uint32_t reg) const {
  if (warp >= num_warps_ || thread >= num_threads_ || reg >= NUM_REGS)
    throw std::out_of_range("RegFile: index out of range");
  return (size_t(warp) * num_threads_ + thread) * NUM_REGS + reg;
}

// One thread's register. x0 is always 0.
uint32_t RegFile::read(uint32_t warp, uint32_t thread, uint32_t reg) const {
  if (reg == 0) {
    index(warp, thread, reg);            // still bounds-check
    return 0;
  }
  return regs_[index(warp, thread, reg)];
}

void RegFile::write(uint32_t warp, uint32_t thread, uint32_t reg, uint32_t value) {
  size_t i = index(warp, thread, reg);
  if (reg != 0)                          // x0 is hardwired to zero
    regs_[i] = value;
}

// The same register for every thread of a warp, one value per thread.
std::vector<uint32_t> RegFile::read_warp(uint32_t warp, uint32_t reg) const {
  std::vector<uint32_t> out(num_threads_);
  for (uint32_t t = 0; t < num_threads_; ++t)
    out[t] = read(warp, t, reg);
  return out;
}

// Write one value per thread, but only for threads whose bit is set in
// `thread_mask` (the SIMT thread mask: inactive lanes keep their old value).
void RegFile::write_warp(uint32_t warp, uint32_t reg,
                         const std::vector<uint32_t>& values, uint32_t thread_mask) {
  if (values.size() != num_threads_)
    throw std::invalid_argument("RegFile: write_warp needs one value per thread");
  for (uint32_t t = 0; t < num_threads_; ++t) {
    if (thread_mask & (1u << t))
      write(warp, t, reg, values[t]);
  }
}

// Port model (demo only): a warp-wide read succeeds only while this cycle
// still has a free read port; otherwise it counts a stall and returns false.
bool RegFile::port_read(uint32_t warp, uint32_t reg, std::vector<uint32_t>& out) {
  if (reads_this_cycle_ >= num_read_ports_) {
    ++stats_.read_stalls;
    return false;
  }
  out = read_warp(warp, reg);
  ++reads_this_cycle_;
  ++stats_.reads;
  return true;
}

bool RegFile::port_write(uint32_t warp, uint32_t reg,
                         const std::vector<uint32_t>& values, uint32_t thread_mask) {
  if (writes_this_cycle_ >= num_write_ports_) {
    ++stats_.write_stalls;
    return false;
  }
  write_warp(warp, reg, values, thread_mask);
  ++writes_this_cycle_;
  ++stats_.writes;
  return true;
}

// Start a new cycle: all ports are free again.
void RegFile::tick() {
  reads_this_cycle_  = 0;
  writes_this_cycle_ = 0;
  ++stats_.cycles;
}

void RegFile::print_stats() const {
  std::printf("RegFile stats: cycles=%llu reads=%llu writes=%llu read_stalls=%llu write_stalls=%llu\n",
              (unsigned long long)stats_.cycles, (unsigned long long)stats_.reads,
              (unsigned long long)stats_.writes, (unsigned long long)stats_.read_stalls,
              (unsigned long long)stats_.write_stalls);
}

void RegFile::reset() {
  std::fill(regs_.begin(), regs_.end(), 0);
  reads_this_cycle_  = 0;
  writes_this_cycle_ = 0;
  stats_ = Stats();
}

void RegFile::dump(uint32_t warp) const {
  std::printf("RegFile warp %u:\n", warp);
  for (uint32_t r = 0; r < NUM_REGS; ++r) {
    std::printf("  x%-2u:", r);
    for (uint32_t t = 0; t < num_threads_; ++t)
      std::printf(" 0x%08x", read(warp, t, r));
    std::printf("\n");
  }
}

} // namespace nexus

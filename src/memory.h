// NEXUS GPU simulator - instruction and data memories
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace nexus {

// Thrown for any illegal memory access (unmapped, misaligned, out of range).
// Carries the faulting address so the core can report which lane caused it.
class MemFault : public std::runtime_error {
public:
  MemFault(const std::string& what, uint32_t addr)
    : std::runtime_error(what), addr_(addr) {}
  uint32_t addr() const { return addr_; }
private:
  uint32_t addr_;
};

// Read-only (during execution) word-addressed program store.
// Separate from data memory (Harvard): kernels cannot overwrite their own code,
// and fetch never contends with per-lane loads/stores.
class InstrMemory {
public:
  InstrMemory(uint32_t base, uint32_t size_bytes);

  void load(const std::vector<uint32_t>& words);   // place words at base
  void load_binary(const std::string& path);       // raw little-endian image (objcopy -O binary)

  uint32_t fetch(uint32_t pc) const;

  uint32_t base() const { return base_; }
  uint32_t size() const { return uint32_t(words_.size() * 4); }

private:
  uint32_t base_;
  std::vector<uint32_t> words_;
};

// Byte-addressable, little-endian data memory made of named regions.
// Accesses outside every mapped region fault instead of silently succeeding,
// so wild pointers in a kernel are caught at the faulting instruction.
class DataMemory {
public:
  struct Stats {
    uint64_t loads  = 0;   // per-lane accesses
    uint64_t stores = 0;
  };

  void map(const std::string& name, uint32_t base, uint32_t size_bytes);

  // size is 1, 2 or 4 bytes; address must be naturally aligned.
  // load returns the raw zero-extended value; sign extension is the core's job.
  uint32_t load(uint32_t addr, uint32_t size);
  void     store(uint32_t addr, uint32_t value, uint32_t size);

  // Host-side access (kernel argument setup / result readback); not counted in stats.
  void write_words(uint32_t addr, const std::vector<uint32_t>& words);
  std::vector<uint32_t> read_words(uint32_t addr, uint32_t count) const;

  // Initialization tracking (D27): every byte remembers whether anything
  // (a kernel store or a host write) has written it since it was mapped.
  bool initialized(uint32_t addr, uint32_t size) const;

  bool mapped(uint32_t addr, uint32_t size) const;

  // The mapped regions, for tools that show memory (the trace, D33).
  struct RegionInfo { std::string name; uint32_t base, size; };
  std::vector<RegionInfo> regions() const;

  const Stats& stats() const { return stats_; }
  void reset_stats() { stats_ = Stats(); }

private:
  struct Region {
    std::string name;
    uint32_t base;
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> init;     // 1 = byte has been written
  };

  const Region*  region_of(uint32_t addr, uint32_t size) const;
  uint8_t*       locate(uint32_t addr, uint32_t size);
  const uint8_t* locate(uint32_t addr, uint32_t size) const;
  void           mark_init(uint32_t addr, uint32_t size);

  std::vector<Region> regions_;
  Stats stats_;
};

} // namespace nexus

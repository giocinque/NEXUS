// NEXUS GPU simulator - instruction and data memories
#include "memory.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>

namespace nexus {

static std::string hex(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", v);
  return buf;
}

InstrMemory::InstrMemory(uint32_t base, uint32_t size_bytes)
  : base_(base), words_(size_bytes / 4, 0) {
  if (base % 4 != 0 || size_bytes % 4 != 0)
    throw std::invalid_argument("InstrMemory: base and size must be word aligned");
}

void InstrMemory::load(const std::vector<uint32_t>& words) {
  if (words.size() > words_.size())
    throw std::invalid_argument("InstrMemory: program does not fit");
  std::fill(words_.begin(), words_.end(), 0);
  std::copy(words.begin(), words.end(), words_.begin());
}

void InstrMemory::load_binary(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    throw std::runtime_error("InstrMemory: cannot open " + path);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  bytes.resize((bytes.size() + 3) & ~size_t(3), 0);
  std::vector<uint32_t> words(bytes.size() / 4);
  for (size_t i = 0; i < words.size(); ++i) {
    words[i] = uint32_t(bytes[4 * i]) | (uint32_t(bytes[4 * i + 1]) << 8) |
               (uint32_t(bytes[4 * i + 2]) << 16) | (uint32_t(bytes[4 * i + 3]) << 24);
  }
  load(words);
}

uint32_t InstrMemory::fetch(uint32_t pc) const {
  if (pc % 4 != 0)
    throw MemFault("instruction fetch misaligned at " + hex(pc), pc);
  uint32_t off = pc - base_;   // wraps for pc < base, caught by the range check
  if (pc < base_ || off / 4 >= words_.size())
    throw MemFault("instruction fetch outside instruction memory at " + hex(pc), pc);
  return words_[off / 4];
}

void DataMemory::map(const std::string& name, uint32_t base, uint32_t size_bytes) {
  uint64_t end = uint64_t(base) + size_bytes;
  for (auto& r : regions_) {
    uint64_t r_end = uint64_t(r.base) + r.bytes.size();
    if (base < r_end && r.base < end)
      throw std::invalid_argument("DataMemory: region " + name + " overlaps " + r.name);
  }
  regions_.push_back({name, base, std::vector<uint8_t>(size_bytes, 0)});
}

const uint8_t* DataMemory::locate(uint32_t addr, uint32_t size) const {
  if (size != 1 && size != 2 && size != 4)
    throw std::invalid_argument("DataMemory: access size must be 1, 2 or 4");
  if (addr % size != 0)
    throw MemFault("misaligned " + std::to_string(size) + "-byte access at " + hex(addr), addr);
  for (auto& r : regions_) {
    if (addr >= r.base && uint64_t(addr) + size <= uint64_t(r.base) + r.bytes.size())
      return &r.bytes[addr - r.base];
  }
  throw MemFault("access to unmapped data address " + hex(addr), addr);
}

uint8_t* DataMemory::locate(uint32_t addr, uint32_t size) {
  return const_cast<uint8_t*>(static_cast<const DataMemory*>(this)->locate(addr, size));
}

uint32_t DataMemory::load(uint32_t addr, uint32_t size) {
  const uint8_t* p = locate(addr, size);
  uint32_t v = 0;
  for (uint32_t i = 0; i < size; ++i)
    v |= uint32_t(p[i]) << (8 * i);
  ++stats_.loads;
  return v;
}

void DataMemory::store(uint32_t addr, uint32_t value, uint32_t size) {
  uint8_t* p = locate(addr, size);
  for (uint32_t i = 0; i < size; ++i)
    p[i] = uint8_t(value >> (8 * i));
  ++stats_.stores;
}

void DataMemory::write_words(uint32_t addr, const std::vector<uint32_t>& words) {
  for (size_t i = 0; i < words.size(); ++i) {
    uint8_t* p = locate(addr + uint32_t(4 * i), 4);
    for (int b = 0; b < 4; ++b)
      p[b] = uint8_t(words[i] >> (8 * b));
  }
}

std::vector<uint32_t> DataMemory::read_words(uint32_t addr, uint32_t count) const {
  std::vector<uint32_t> out(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t* p = locate(addr + 4 * i, 4);
    out[i] = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  }
  return out;
}

} // namespace nexus

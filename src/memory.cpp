// NEXUS GPU simulator - instruction and data memories
//
// What this file does
// --------------------
// Two memories, kept separate like a Harvard machine (D4):
//
//  * InstrMemory holds the kernel's code. Warps only *fetch* from it; nothing
//    can write it while the kernel runs, so a kernel cannot overwrite itself.
//  * DataMemory holds data. It is a list of named *regions* (global memory,
//    each buffer, the stacks, an SM's shared memory). An address that falls
//    in no region faults immediately, which is how out-of-bounds accesses are
//    caught at the exact instruction (D29).
//
// Both are little-endian, like RISC-V: the lowest byte of a word is stored at
// the lowest address.
//
// DataMemory also remembers, for every byte, whether anything has written it
// yet (`init`). Reading a byte nobody wrote is reported as an uninitialized
// read (D27).
#include "memory.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>

namespace nexus {

// Formats an address as 0x%08x for error messages.
static std::string hex(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", v);
  return buf;
}

// ---------------------------------------------------------------------------
// Instruction memory
// ---------------------------------------------------------------------------

// `base` is where the code starts (0x8000_0000, D8); `size_bytes` how much room
// there is. It is an array of 32-bit words, all zero until a program is loaded.
InstrMemory::InstrMemory(uint32_t base, uint32_t size_bytes)
  : base_(base), words_(size_bytes / 4, 0) {
  if (base % 4 != 0 || size_bytes % 4 != 0)
    throw std::invalid_argument("InstrMemory: base and size must be word aligned");
}

// Place a program (already split into words) at the start of instruction memory.
// Used by the hand-written tests, which assemble their programs in C++.
void InstrMemory::load(const std::vector<uint32_t>& words) {
  if (words.size() > words_.size())
    throw std::invalid_argument("InstrMemory: program does not fit");
  std::fill(words_.begin(), words_.end(), 0);
  std::copy(words.begin(), words.end(), words_.begin());
}

// Load a raw binary file, as produced by `llvm-objcopy -O binary` from a
// compiled kernel: just the instruction bytes, no headers. Every 4 bytes are
// reassembled into one little-endian word (byte 0 is the lowest).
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

// Read the instruction word at address `pc`. Instructions are 4 bytes and must
// be 4-byte aligned; jumping outside the program is a fault, not garbage.
uint32_t InstrMemory::fetch(uint32_t pc) const {
  if (pc % 4 != 0)
    throw MemFault("instruction fetch misaligned at " + hex(pc), pc);
  uint32_t off = pc - base_;   // wraps for pc < base, caught by the range check
  if (pc < base_ || off / 4 >= words_.size())
    throw MemFault("instruction fetch outside instruction memory at " + hex(pc), pc);
  return words_[off / 4];
}

// ---------------------------------------------------------------------------
// Data memory
// ---------------------------------------------------------------------------

// Create a region of `size_bytes` bytes starting at `base`, filled with zeros
// and marked "not written". Regions may not overlap. The GPU maps global
// memory, every buffer (with an unmapped gap between buffers), the stacks, and
// each SM maps its own shared memory (D20, D29).
void DataMemory::map(const std::string& name, uint32_t base, uint32_t size_bytes) {
  uint64_t end = uint64_t(base) + size_bytes;
  for (auto& r : regions_) {
    uint64_t r_end = uint64_t(r.base) + r.bytes.size();
    if (base < r_end && r.base < end)
      throw std::invalid_argument("DataMemory: region " + name + " overlaps " + r.name);
  }
  regions_.push_back({name, base, std::vector<uint8_t>(size_bytes, 0),
                      std::vector<uint8_t>(size_bytes, 0)});
}

// Find the region that contains all `size` bytes starting at `addr`, or
// nullptr if there is none (an access straddling two regions also fails).
// A linear search is fine: there are only a handful of regions.
const DataMemory::Region* DataMemory::region_of(uint32_t addr, uint32_t size) const {
  for (auto& r : regions_) {
    if (addr >= r.base && uint64_t(addr) + size <= uint64_t(r.base) + r.bytes.size())
      return &r;
  }
  return nullptr;
}

// Whether an access would succeed, without performing it.
bool DataMemory::mapped(uint32_t addr, uint32_t size) const {
  return region_of(addr, size) != nullptr;
}

std::vector<DataMemory::RegionInfo> DataMemory::regions() const {
  std::vector<RegionInfo> v;
  for (auto& r : regions_) v.push_back({r.name, r.base, uint32_t(r.bytes.size())});
  return v;
}

// True only if *every* byte of the access has been written (D27).
bool DataMemory::initialized(uint32_t addr, uint32_t size) const {
  const Region* r = region_of(addr, size);
  if (!r) return false;
  for (uint32_t i = 0; i < size; ++i)
    if (!r->init[addr - r->base + i]) return false;
  return true;
}

// Record that these bytes now hold real data. Called on every kernel store
// and every host write.
void DataMemory::mark_init(uint32_t addr, uint32_t size) {
  const Region* r = region_of(addr, size);
  if (!r) return;
  Region* w = const_cast<Region*>(r);
  for (uint32_t i = 0; i < size; ++i) w->init[addr - w->base + i] = 1;
}

// Turn an address into a pointer to the backing bytes, after checking the
// three rules of a legal access:
//   1. size is 1, 2 or 4 bytes;
//   2. the address is a multiple of the size (natural alignment);
//   3. the bytes lie inside a mapped region.
// Breaking rule 2 or 3 throws MemFault; the SM turns it into an error that
// names the warp, lane, PC and line of C.
const uint8_t* DataMemory::locate(uint32_t addr, uint32_t size) const {
  if (size != 1 && size != 2 && size != 4)
    throw std::invalid_argument("DataMemory: access size must be 1, 2 or 4");
  if (addr % size != 0)
    throw MemFault("misaligned " + std::to_string(size) + "-byte access at " + hex(addr), addr);
  if (const Region* r = region_of(addr, size))
    return &r->bytes[addr - r->base];
  throw MemFault("access to unmapped data address " + hex(addr), addr);
}

// Same, for writing (reuses the const version above).
uint8_t* DataMemory::locate(uint32_t addr, uint32_t size) {
  return const_cast<uint8_t*>(static_cast<const DataMemory*>(this)->locate(addr, size));
}

// A kernel load of 1, 2 or 4 bytes. Returns the bytes zero-extended; whether
// to sign-extend (lb vs lbu) is decided by the SM.
uint32_t DataMemory::load(uint32_t addr, uint32_t size) {
  const uint8_t* p = locate(addr, size);
  uint32_t v = 0;
  for (uint32_t i = 0; i < size; ++i)
    v |= uint32_t(p[i]) << (8 * i);
  ++stats_.loads;
  return v;
}

// A kernel store: write the low `size` bytes of `value`, lowest byte first.
void DataMemory::store(uint32_t addr, uint32_t value, uint32_t size) {
  uint8_t* p = locate(addr, size);
  for (uint32_t i = 0; i < size; ++i)
    p[i] = uint8_t(value >> (8 * i));
  mark_init(addr, size);
  ++stats_.stores;
}

// Host-side write (the simulator setting up inputs before a kernel runs).
// Counts as initializing the memory, but not as a kernel access.
void DataMemory::write_words(uint32_t addr, const std::vector<uint32_t>& words) {
  for (size_t i = 0; i < words.size(); ++i) {
    uint8_t* p = locate(addr + uint32_t(4 * i), 4);
    for (int b = 0; b < 4; ++b)
      p[b] = uint8_t(words[i] >> (8 * b));
    mark_init(addr + uint32_t(4 * i), 4);
  }
}

// Host-side read (checking the kernel's output after it ran).
std::vector<uint32_t> DataMemory::read_words(uint32_t addr, uint32_t count) const {
  std::vector<uint32_t> out(count);
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t* p = locate(addr + 4 * i, 4);
    out[i] = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
  }
  return out;
}

} // namespace nexus

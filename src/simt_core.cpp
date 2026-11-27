// NEXUS GPU simulator - SIMT functional core (one streaming multiprocessor, SM)
//
// What this file does
// --------------------
// This is the heart of the machine: one streaming multiprocessor (SM). An SM
// owns several warps; a warp is 32 lanes (threads) that share ONE program
// counter and execute every instruction together, in lockstep (SIMT on a SIMD
// datapath, D2). Each lane has its own registers, so the same instruction
// computes different values in different lanes.
//
// The SM does not decide which warp runs: the GPU's scheduler (gpu.cpp) calls
// step(w) for one warp at a time (D21). One call = one warp instruction:
//
//   1. fetch the 32-bit word at the warp's PC      (instruction memory, D4)
//   2. decode it ONCE for the whole warp            (decode.cpp, D5)
//   3. read the source registers of all 32 lanes
//   4. execute the operation in every active lane   (the thread mask, D9)
//   5. write the result register of every active lane
//   6. move the warp's single PC to the next instruction
//
// Rules that make the model a checker rather than just an emulator:
//   * If the lanes of a warp disagree on where to go next (a branch taken by
//     some lanes and not others), there is no single next PC. NEXUS stops with
//     a DivergenceError instead of guessing (D9).
//   * Every memory access of every lane is reported to the checker
//     (checker.cpp), which finds races and uninitialized reads (D26, D27).
//   * nx.bar, the barrier, checks how it is used and reports misuse (D25).
//
// Memory routing: addresses inside the shared-memory window go to this SM's
// own shared memory; everything else goes to global memory, which all SMs
// share (D20).
#include "simt_core.h"
#include "trace.h"

#include <climits>
#include <cstdio>
#include <map>

namespace nexus {

namespace {

// The arithmetic/logic unit for ONE lane: computes `a <op> b`.
// Registers hold raw 32-bit patterns (uint32_t); `sa`/`sb` reinterpret them as
// signed numbers for the operations that care about the sign (slt, sra, mul,
// div). Shift amounts use only the low 5 bits, as in RISC-V.
// MULH/MULHSU/MULHU return the UPPER 32 bits of the 64-bit product.
uint32_t alu(Op op, uint32_t a, uint32_t b) {
  int32_t sa = int32_t(a), sb = int32_t(b);
  switch (op) {
  case Op::ADD:  case Op::ADDI:  return a + b;
  case Op::SUB:                  return a - b;
  case Op::SLL:  case Op::SLLI:  return a << (b & 31);
  case Op::SRL:  case Op::SRLI:  return a >> (b & 31);
  case Op::SRA:  case Op::SRAI:  return uint32_t(sa >> (b & 31));
  case Op::SLT:  case Op::SLTI:  return sa < sb;
  case Op::SLTU: case Op::SLTIU: return a < b;
  case Op::XOR:  case Op::XORI:  return a ^ b;
  case Op::OR:   case Op::ORI:   return a | b;
  case Op::AND:  case Op::ANDI:  return a & b;
  case Op::MUL:    return uint32_t(int64_t(sa) * int64_t(sb));
  case Op::MULH:   return uint32_t((int64_t(sa) * int64_t(sb)) >> 32);
  case Op::MULHSU: return uint32_t((int64_t(sa) * int64_t(uint64_t(b))) >> 32);
  case Op::MULHU:  return uint32_t((uint64_t(a) * uint64_t(b)) >> 32);
  // Division by zero and INT_MIN / -1 follow the RISC-V spec (no trap).
  case Op::DIV:
    if (b == 0) return UINT32_MAX;
    if (sa == INT_MIN && sb == -1) return a;
    return uint32_t(sa / sb);
  case Op::DIVU: return b == 0 ? UINT32_MAX : a / b;
  case Op::REM:
    if (b == 0) return a;
    if (sa == INT_MIN && sb == -1) return 0;
    return uint32_t(sa % sb);
  case Op::REMU: return b == 0 ? a : a % b;
  default: return 0;
  }
}

// Whether ONE lane takes a conditional branch (comparing rs1 = a with rs2 = b).
bool branch_taken(Op op, uint32_t a, uint32_t b) {
  switch (op) {
  case Op::BEQ:  return a == b;
  case Op::BNE:  return a != b;
  case Op::BLT:  return int32_t(a) < int32_t(b);
  case Op::BGE:  return int32_t(a) >= int32_t(b);
  case Op::BLTU: return a < b;
  case Op::BGEU: return a >= b;
  default: return false;
  }
}

// Formats a value as 0x%08x for messages.
std::string hex(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", v);
  return buf;
}

// New memory value of an AMO given the old value and the lane's operand.
uint32_t amo(Op op, uint32_t old, uint32_t v) {
  switch (op) {
  case Op::AMOSWAP_W: return v;
  case Op::AMOADD_W:  return old + v;
  case Op::AMOXOR_W:  return old ^ v;
  case Op::AMOAND_W:  return old & v;
  case Op::AMOOR_W:   return old | v;
  case Op::AMOMIN_W:  return int32_t(old) < int32_t(v) ? old : v;
  case Op::AMOMAX_W:  return int32_t(old) > int32_t(v) ? old : v;
  case Op::AMOMINU_W: return old < v ? old : v;
  case Op::AMOMAXU_W: return old > v ? old : v;
  default:            return old;
  }
}

} // namespace

// ---------------------------------------------------------------------------
// LR/SC reservations (D24)
// ---------------------------------------------------------------------------

// lr.w by `thread`: remember that it reserved this word. A thread holds at most
// one reservation, so a newer lr.w replaces the older one.
void ReservationSet::reserve(uint32_t thread, uint32_t space, uint32_t addr) {
  for (auto& e : held_) {
    if (e.thread == thread) { e.space = space; e.word = addr & ~3u; return; }
  }
  held_.push_back({thread, space, addr & ~3u});
}

// sc.w by `thread`: succeeds only if the thread still holds a reservation on
// exactly this word. The reservation is used up either way.
bool ReservationSet::take(uint32_t thread, uint32_t space, uint32_t addr) {
  for (size_t i = 0; i < held_.size(); ++i) {
    if (held_[i].thread != thread) continue;
    bool ok = held_[i].space == space && held_[i].word == (addr & ~3u);
    held_.erase(held_.begin() + long(i));
    return ok;
  }
  return false;
}

// Someone wrote this word (a store, an atomic, or a successful sc.w, on any
// SM): every thread's reservation on it is broken, so their sc.w will fail.
// This is what makes an lr.w/sc.w pair atomic.
void ReservationSet::invalidate(uint32_t space, uint32_t addr) {
  const uint32_t word = addr & ~3u;
  for (size_t i = 0; i < held_.size();) {
    if (held_[i].space == space && held_[i].word == word) held_.erase(held_.begin() + long(i));
    else ++i;
  }
}

// ---------------------------------------------------------------------------
// SimtCore
// ---------------------------------------------------------------------------

// Build an SM. Instruction memory, global memory and the reservation set are
// owned by the GPU and shared by all SMs; the register file and the shared
// memory belong to this SM alone.
SimtCore::SimtCore(const CoreConfig& cfg, InstrMemory& imem, DataMemory& global,
                   ReservationSet& resv)
  : cfg_(cfg)
  , imem_(imem)
  , global_(global)
  , resv_(resv)
  , rf_(cfg.num_warps, cfg.num_threads)
  , warps_(cfg.num_warps) {
  if (cfg.num_threads == 0 || cfg.num_threads > 32)
    throw std::invalid_argument("SimtCore: num_threads must be 1..32");
  if (cfg.num_warps == 0)
    throw std::invalid_argument("SimtCore: num_warps must be at least 1");
  if (cfg.shared_size)
    shared_.map("shared", cfg.shared_base, cfg.shared_size);
  for (uint32_t i = 0; i < cfg.num_warps; ++i)
    warps_[i].id = i;
}

// A thread mask with one bit per lane, all set (0xFFFFFFFF for 32 lanes).
uint32_t SimtCore::full_mask() const {
  return cfg_.num_threads == 32 ? 0xFFFFFFFFu : ((1u << cfg_.num_threads) - 1);
}

// The shared window has the same address on every SM but separate storage,
// so a kernel uses one pointer and each SM sees only its own data (D20).
bool SimtCore::in_shared(uint32_t addr) const {
  return cfg_.shared_size && addr >= cfg_.shared_base &&
         uint64_t(addr) < uint64_t(cfg_.shared_base) + cfg_.shared_size;
}

// Which memory an address lives in: this SM's shared memory, or global.
DataMemory& SimtCore::mem_for(uint32_t addr) {
  return in_shared(addr) ? shared_ : global_;
}

// A number naming the memory space, so the checker does not confuse the same
// address in two different SMs' shared memories: 0 = global, 1 + SM ID =
// that SM's shared memory.
uint32_t SimtCore::space_of(uint32_t addr) const {
  return in_shared(addr) ? 1 + cfg_.core_id : 0;
}

// How many warps are currently waiting at a barrier.
uint32_t SimtCore::warps_at_barrier() const {
  uint32_t n = 0;
  for (auto& w : warps_) n += w.at_barrier;
  return n;
}

// nx.bar (D25). The barrier's identity is its PC: every warp of the SM must
// arrive at the same nx.bar. Mismatches and impossible waits are reported the
// moment they become certain, instead of letting the kernel hang.
void SimtCore::arrive_at_barrier(Warp& w) {
  // Rule 1 (partial warp): all lanes must arrive together. This cannot happen
  // today, because lane divergence already stops the kernel; it is a safeguard
  // for when split/join is added.
  if (w.tmask != full_mask()) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), ": nx.bar reached with only some lanes active (mask 0x%08x)",
                  w.tmask);
    throw BarrierError(where(w) + buf, BarrierError::Rule::PARTIAL_WARP, cfg_.core_id, w.id, w.pc);
  }
  // Rules 2 and 3, checked against every other warp of this SM:
  //  - divergence: another warp waits at a DIFFERENT nx.bar (different PC);
  //  - deadlock:   another warp has already exited, so it will never arrive.
  for (auto& v : warps_) {
    if (&v == &w) continue;
    if (v.at_barrier && v.pc != w.pc)
      throw BarrierError(where(w) + ": barrier divergence: arrived at nx.bar " + hex(w.pc) +
                         " while warp " + std::to_string(v.id) + " waits at nx.bar " + hex(v.pc) +
                         src(v.pc),
                         BarrierError::Rule::DIVERGENCE, cfg_.core_id, w.id, w.pc);
    if (!v.active)
      throw BarrierError(where(w) + ": barrier deadlock: warp " + std::to_string(v.id) +
                         " has already exited and can never reach this nx.bar",
                         BarrierError::Rule::DEADLOCK, cfg_.core_id, w.id, w.pc);
  }
  // This warp now waits. If anyone has not arrived yet, we are done for now:
  // the scheduler will not pick a waiting warp.
  w.at_barrier = true;
  for (auto& v : warps_)
    if (!v.at_barrier) return;            // still waiting for someone
  // Everyone has arrived: this is a barrier *release*. Tell the checker (all
  // accesses before the barrier are now ordered before all accesses after it),
  // then let every warp continue with the instruction after the nx.bar.
  if (checker_) checker_->on_barrier_release(cfg_.core_id, w.pc);
  for (auto& v : warps_) {                // everyone is here: release them all
    v.at_barrier = false;
    v.pc += 4;
  }
  ++stats_.barriers;
}

// A warp that exits while others wait at a barrier leaves them stuck forever.
void SimtCore::check_exit(const Warp& w) {
  for (auto& v : warps_) {
    if (v.at_barrier)
      throw BarrierError(where(w) + ": barrier deadlock: exited while warp " + std::to_string(v.id) +
                         " waits at nx.bar " + hex(v.pc) + src(v.pc),
                         BarrierError::Rule::DEADLOCK, cfg_.core_id, w.id, w.pc);
  }
}

// Start a kernel on this SM: every warp begins at `entry` with all lanes
// active. Each lane gets three registers set up, like a function call:
//   ra (x1)    = EXIT_PC (0): when the kernel function returns, it jumps to
//                address 0, which the SM recognises as "this warp is done".
//   sp (x2)    = top of this thread's private stack. Stacks are 8 KB each,
//                stacked downward from stack_top by global thread ID, so no
//                two threads share stack memory.
//   a0..a7     = the kernel's arguments (buffer addresses, sizes), the same
//                for every thread, as in the RISC-V calling convention.
void SimtCore::launch(uint32_t entry, const std::vector<uint32_t>& args) {
  if (args.size() > 8)
    throw std::invalid_argument("SimtCore: at most 8 kernel arguments (a0..a7)");
  rf_.reset();
  stats_ = Stats();
  for (auto& w : warps_) {
    w.pc = entry;
    w.tmask = full_mask();
    w.active = true;
    w.at_barrier = false;
    w.instrs = 0;
    for (uint32_t t = 0; t < cfg_.num_threads; ++t) {
      uint32_t gtid = global_thread_id(cfg_, w.id, t);
      rf_.write(w.id, t, 1, EXIT_PC);                                // ra
      rf_.write(w.id, t, 2, cfg_.stack_top - gtid * cfg_.stack_size); // sp
      for (size_t a = 0; a < args.size(); ++a)
        rf_.write(w.id, t, 10 + uint32_t(a), args[a]);               // a0..a7
    }
  }
}

// True while at least one warp of this SM has not exited.
bool SimtCore::any_active() const {
  for (auto& w : warps_)
    if (w.active) return true;
  return false;
}

// "sm 0 warp 1 pc 0x80000078 (file.c:9: line)" - the start of every error message.
std::string SimtCore::where(const Warp& w) const {
  return "sm " + std::to_string(cfg_.core_id) + " warp " + std::to_string(w.id) +
         " pc " + hex(w.pc) + src(w.pc);
}

// Stop the kernel with an error at warp `w`'s current instruction.
void SimtCore::fail(const Warp& w, const std::string& msg, SimtError::Kind kind) const {
  throw SimtError(where(w) + ": " + msg, cfg_.core_id, w.id, w.pc, kind);
}

// Called once per lane per memory access. Passes the access to the tracer
// (for the viewer) and to the checker. A read (or atomic) of bytes that nothing
// has written yet is reported as an uninitialized read first (D27).
void SimtCore::observe(const Warp& w, uint32_t lane, uint32_t pc, MemAccess::Kind kind,
                       uint32_t addr, uint32_t size, uint32_t value) {
  MemAccess a{kind, cfg_.core_id, w.id, lane, pc, space_of(addr), addr, value};
  if (tracer_) tracer_->on_access(a);                       // D33
  if (!checker_ || !checker_->enabled()) return;
  if (kind != MemAccess::Kind::WRITE && !mem_for(addr).initialized(addr, size))
    checker_->on_uninit_read(a);
  checker_->on_access(a);
}

// What a lane reads from a CSR: its identity in the GPU (D7). These numbers
// are what threadIdx, blockIdx, etc. in nexus_kernel.h are built from.
uint32_t SimtCore::csr_read(const Warp& w, uint32_t lane, uint16_t addr) const {
  switch (addr) {
  case csr::THREAD_ID:   return lane;
  case csr::WARP_ID:     return w.id;
  case csr::CORE_ID:     return cfg_.core_id;
  case csr::NUM_THREADS: return cfg_.num_threads;
  case csr::NUM_WARPS:   return cfg_.num_warps;
  case csr::NUM_CORES:   return cfg_.num_cores;
  case csr::MHARTID:     return global_thread_id(cfg_, w.id, lane);
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "unsupported CSR 0x%03x", addr);
  fail(w, buf);
}

// Execute ONE instruction for ONE warp (all of its active lanes). See the
// numbered phases in the comment at the top of this file.
void SimtCore::step(uint32_t warp_idx) {
  Warp& w = warps_.at(warp_idx);
  if (!w.active)
    fail(w, "scheduler picked a warp that has already finished");
  if (w.at_barrier)
    fail(w, "scheduler picked a warp that is waiting at a barrier");

  // Phases 1 + 2: fetch and decode, once for the whole warp.
  uint32_t raw;
  try {
    raw = imem_.fetch(w.pc);
  } catch (const MemFault& e) {
    fail(w, e.what(), SimtError::Kind::MEMORY_FAULT);
  }
  Instr in = decode(raw);
  if (in.op == Op::ILLEGAL)
    fail(w, "illegal instruction " + hex(raw), SimtError::Kind::ILLEGAL_INSTRUCTION);

  // n = lanes per warp; mask = which lanes execute (always all of them today,
  // since divergence stops the kernel). `pc` is saved because some cases below
  // (nx.bar) move w.pc while executing.
  const uint32_t n = cfg_.num_threads;
  const uint32_t mask = w.tmask;
  const uint32_t pc = w.pc;               // nx.bar may move w.pc during execute
  auto active = [&](uint32_t t) { return (mask >> t) & 1u; };

  // Phase 3. a[t] = lane t's rs1, b[t] = lane t's rs2. res[t] will hold lane
  // t's result; writes_rd says whether this instruction writes a register;
  // next_pc is where the warp goes next (the following instruction by default).
  // Warp-wide operand read: one vector register read per source, all lanes at once.
  std::vector<uint32_t> a = rf_.read_warp(w.id, in.rs1);
  std::vector<uint32_t> b = rf_.read_warp(w.id, in.rs2);
  std::vector<uint32_t> res(n, 0);
  bool writes_rd = false;
  uint32_t next_pc = w.pc + 4;

  // Statistics: one warp instruction, plus one thread instruction per active lane.
  ++stats_.warp_instrs;
  stats_.thread_instrs += uint32_t(__builtin_popcount(mask));
  ++w.instrs;

  // Phase 4: execute. Each case loops over the lanes; inactive lanes are skipped.
  switch (in.op) {
  case Op::LUI:
    for (uint32_t t = 0; t < n; ++t) res[t] = uint32_t(in.imm);
    writes_rd = true;
    break;
  case Op::AUIPC:
    for (uint32_t t = 0; t < n; ++t) res[t] = w.pc + uint32_t(in.imm);
    writes_rd = true;
    break;

  case Op::JAL:
    for (uint32_t t = 0; t < n; ++t) res[t] = w.pc + 4;
    writes_rd = true;
    next_pc = w.pc + uint32_t(in.imm);
    break;

  // Indirect jump (function return, function pointers). Every lane computes its
  // own target; they must all agree, because the warp has only one PC.
  case Op::JALR: {
    bool first = true;
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t target = (a[t] + uint32_t(in.imm)) & ~1u;
      if (first) { next_pc = target; first = false; }
      else if (target != next_pc)
        throw DivergenceError(where(w) + ": divergent jalr targets (lane " +
                              std::to_string(t) + ")", cfg_.core_id, w.id, w.pc, 0);
      res[t] = w.pc + 4;
    }
    writes_rd = true;
    break;
  }

  // Conditional branch. `taken` collects one bit per lane that takes it. The
  // warp can follow the branch only if ALL active lanes agree (taken == mask)
  // or NONE do (taken == 0); anything else is lane divergence (D9).
  case Op::BEQ: case Op::BNE: case Op::BLT: case Op::BGE: case Op::BLTU: case Op::BGEU: {
    ++stats_.branches;
    uint32_t taken = 0;
    for (uint32_t t = 0; t < n; ++t)
      if (active(t) && branch_taken(in.op, a[t], b[t])) taken |= 1u << t;
    if (taken != 0 && taken != mask) {
      char buf[192];
      std::snprintf(buf, sizeof(buf),
                    "%s: divergent branch '%s' (taken mask 0x%08x, active mask 0x%08x)",
                    where(w).c_str(), disasm(in).c_str(), taken, mask);
      throw DivergenceError(buf, cfg_.core_id, w.id, w.pc, taken);
    }
    if (taken) next_pc = w.pc + uint32_t(in.imm);
    break;
  }

  // Loads: each lane reads from its own address (rs1 + imm). A bad address
  // stops the kernel and names the lane. Every access goes to observe().
  case Op::LB: case Op::LH: case Op::LW: case Op::LBU: case Op::LHU: {
    ++stats_.loads;
    uint32_t size = (in.op == Op::LW) ? 4 : (in.op == Op::LH || in.op == Op::LHU) ? 2 : 1;
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t addr = a[t] + uint32_t(in.imm);
      uint32_t v;
      try {
        v = mem_for(addr).load(addr, size);
      } catch (const MemFault& e) {
        fail(w, "lane " + std::to_string(t) + ": " + e.what(), SimtError::Kind::MEMORY_FAULT);
      }
      observe(w, t, pc, MemAccess::Kind::READ, addr, size, v);
      if (in.op == Op::LB) v = uint32_t(int32_t(int8_t(v)));
      if (in.op == Op::LH) v = uint32_t(int32_t(int16_t(v)));
      res[t] = v;
    }
    writes_rd = true;
    break;
  }

  // Lanes store in ascending order, so when several lanes hit the same address
  // in one instruction the highest lane's value is the one that remains.
  case Op::SB: case Op::SH: case Op::SW: {
    ++stats_.stores;
    uint32_t size = (in.op == Op::SW) ? 4 : (in.op == Op::SH) ? 2 : 1;
    // Before storing, group the lanes by the word they write. Two or more lanes
    // of ONE instruction writing the same word is an intra-warp write conflict
    // (e.g. `total += x` executed by all 32 lanes at once).
    if (checker_ && checker_->enabled()) {
      // Several lanes storing to one word in one instruction (D10, D26).
      std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> by_word;
      for (uint32_t t = 0; t < n; ++t)
        if (active(t)) {
          uint32_t addr = a[t] + uint32_t(in.imm);
          by_word[{space_of(addr), addr & ~3u}].push_back(t);
        }
      for (auto& [key, lanes] : by_word) {
        if (lanes.size() < 2) continue;
        bool same = true;
        for (uint32_t l : lanes) same &= (b[l] == b[lanes[0]]);
        checker_->on_intra_warp_write(cfg_.core_id, w.id, pc, key.first, key.second,
                                      lanes, same);
      }
    }
    // Then store, lane by lane. A store also breaks any lr.w reservation on
    // that word (D24).
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t addr = a[t] + uint32_t(in.imm);
      try {
        mem_for(addr).store(addr, b[t], size);
      } catch (const MemFault& e) {
        fail(w, "lane " + std::to_string(t) + ": " + e.what(), SimtError::Kind::MEMORY_FAULT);
      }
      observe(w, t, pc, MemAccess::Kind::WRITE, addr, size, b[t]);
      resv_.invalidate(space_of(addr), addr);
    }
    break;
  }

  // Atomics (D23, D24). Each lane's operation is indivisible, and lanes
  // perform theirs one after another in ascending order, so 32 lanes hitting
  // one address behave like 32 threads served in lane order. No other warp
  // can run in between: a warp instruction completes before the next is
  // scheduled.
  // lr.w (load-reserved): load the word and reserve it for this thread.
  case Op::LR_W: {
    ++stats_.atomics;
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t addr = a[t];
      try {
        res[t] = mem_for(addr).load(addr, 4);
      } catch (const MemFault& e) {
        fail(w, "lane " + std::to_string(t) + ": " + e.what(), SimtError::Kind::MEMORY_FAULT);
      }
      observe(w, t, pc, MemAccess::Kind::ATOMIC, addr, 4, res[t]);
      resv_.reserve(global_thread_id(cfg_, w.id, t), space_of(addr), addr);
    }
    writes_rd = true;
    break;
  }
  // sc.w (store-conditional): store only if this thread's reservation is still
  // intact. rd = 0 on success, 1 on failure (RISC-V convention).
  case Op::SC_W: {
    ++stats_.atomics;
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t addr = a[t];
      if (addr % 4 != 0)
        fail(w, "lane " + std::to_string(t) + ": misaligned sc.w at " + hex(addr),
             SimtError::Kind::MEMORY_FAULT);
      bool ok = resv_.take(global_thread_id(cfg_, w.id, t), space_of(addr), addr);
      if (ok) {
        try {
          mem_for(addr).store(addr, b[t], 4);
        } catch (const MemFault& e) {
          fail(w, "lane " + std::to_string(t) + ": " + e.what(), SimtError::Kind::MEMORY_FAULT);
        }
        observe(w, t, pc, MemAccess::Kind::ATOMIC, addr, 4, b[t]);
        resv_.invalidate(space_of(addr), addr);
      }
      res[t] = ok ? 0 : 1;                // RISC-V: 0 = success
    }
    writes_rd = true;
    break;
  }
  // Atomic read-modify-write (amoadd.w etc.): for each lane in turn, read the
  // old value, store the combined value, and return the OLD value in rd.
  // This is what atomicAdd() in nexus_kernel.h compiles to.
  case Op::AMOSWAP_W: case Op::AMOADD_W: case Op::AMOXOR_W: case Op::AMOAND_W:
  case Op::AMOOR_W: case Op::AMOMIN_W: case Op::AMOMAX_W: case Op::AMOMINU_W:
  case Op::AMOMAXU_W: {
    ++stats_.atomics;
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t addr = a[t];
      try {
        DataMemory& m = mem_for(addr);
        uint32_t old = m.load(addr, 4);
        observe(w, t, pc, MemAccess::Kind::ATOMIC, addr, 4, b[t]);
        m.store(addr, amo(in.op, old, b[t]), 4);
        res[t] = old;
      } catch (const MemFault& e) {
        fail(w, "lane " + std::to_string(t) + ": " + e.what(), SimtError::Kind::MEMORY_FAULT);
      }
      resv_.invalidate(space_of(addr), addr);
    }
    writes_rd = true;
    break;
  }

  // Checked barrier (D25). The warp waits with its PC on the nx.bar; the
  // release in arrive_at_barrier() moves every waiting warp past it.
  case Op::NX_BAR:
    arrive_at_barrier(w);
    next_pc = w.pc;                       // unchanged while waiting, +4 once released
    break;

  // Arithmetic with an immediate: res = rs1 <op> imm, in every active lane.
  case Op::ADDI: case Op::SLTI: case Op::SLTIU: case Op::XORI: case Op::ORI: case Op::ANDI:
  case Op::SLLI: case Op::SRLI: case Op::SRAI:
    for (uint32_t t = 0; t < n; ++t)
      if (active(t)) res[t] = alu(in.op, a[t], uint32_t(in.imm));
    writes_rd = true;
    break;

  // Register-register arithmetic: res = rs1 <op> rs2, in every active lane.
  case Op::ADD: case Op::SUB: case Op::SLL: case Op::SLT: case Op::SLTU: case Op::XOR:
  case Op::SRL: case Op::SRA: case Op::OR: case Op::AND:
  case Op::MUL: case Op::MULH: case Op::MULHSU: case Op::MULHU:
  case Op::DIV: case Op::DIVU: case Op::REM: case Op::REMU:
    for (uint32_t t = 0; t < n; ++t)
      if (active(t)) res[t] = alu(in.op, a[t], b[t]);
    writes_rd = true;
    break;

  // Every instruction completes before the next is scheduled, so the model is
  // already sequentially consistent across warps and SMs.
  case Op::FENCE:
    break;

  // ecall ends the warp (an alternative to returning to EXIT_PC).
  case Op::ECALL:
    check_exit(w);
    w.active = false;
    break;

  case Op::EBREAK:
    fail(w, "ebreak");

  // All exposed CSRs are read-only IDs, so only the pure-read forms
  // (csrrs/csrrc with x0, csrrsi/csrrci with 0) are accepted.
  case Op::CSRRS: case Op::CSRRC: case Op::CSRRSI: case Op::CSRRCI:
    if (in.rs1 != 0)
      fail(w, "write to read-only CSR: " + disasm(in));
    for (uint32_t t = 0; t < n; ++t)
      if (active(t)) res[t] = csr_read(w, t, in.csr);
    writes_rd = true;
    break;
  case Op::CSRRW: case Op::CSRRWI:
    fail(w, "write to read-only CSR: " + disasm(in));

  case Op::ILLEGAL:
    break;
  }

  // Phase 5: write the results back, only for active lanes.
  if (writes_rd)
    rf_.write_warp(w.id, in.rd, res, mask);

  // Optional console trace of every instruction (`nexus -t`).
  if (trace_) {
    std::printf("[s%u w%u] %s: %-28s tmask=0x%08x", cfg_.core_id, w.id, hex(pc).c_str(),
                disasm(in).c_str(), mask);
    if (in.op == Op::NX_BAR)
      std::printf("  %s", w.at_barrier ? "waiting" : "all warps arrived, released");
    if (writes_rd && in.rd != 0)
      std::printf("  x%u = {%u, %u, ..., %u}", in.rd, res[0], n > 1 ? res[1] : 0, res[n - 1]);
    std::printf("\n");
  }

  // Phase 6: advance the warp's single PC. Jumping to EXIT_PC (the return
  // address set up by launch) means the kernel function returned: the warp is
  // finished. A warp may not finish while others wait at a barrier for it.
  w.pc = next_pc;
  if (w.active && w.pc == EXIT_PC) {
    check_exit(w);
    w.active = false;
  }
}

} // namespace nexus

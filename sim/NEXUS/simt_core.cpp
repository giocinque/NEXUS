// NEXUS GPU simulator - SIMT functional core
#include "simt_core.h"

#include <climits>
#include <cstdio>

namespace nexus {

namespace {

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

std::string hex(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", v);
  return buf;
}

} // namespace

SimtCore::SimtCore(const CoreConfig& cfg, InstrMemory& imem, DataMemory& dmem)
  : cfg_(cfg)
  , imem_(imem)
  , dmem_(dmem)
  , rf_(cfg.num_warps, cfg.num_threads)
  , warps_(cfg.num_warps) {
  if (cfg.num_threads == 0 || cfg.num_threads > 32)
    throw std::invalid_argument("SimtCore: num_threads must be 1..32");
  uint32_t total = cfg.num_warps * cfg.num_threads * cfg.stack_size;
  dmem_.map("stack", cfg.stack_top - total, total);
  for (uint32_t i = 0; i < cfg.num_warps; ++i)
    warps_[i].id = i;
}

uint32_t SimtCore::full_mask() const {
  return cfg_.num_threads == 32 ? 0xFFFFFFFFu : ((1u << cfg_.num_threads) - 1);
}

void SimtCore::launch(uint32_t entry, const std::vector<uint32_t>& args) {
  if (args.size() > 8)
    throw std::invalid_argument("SimtCore: at most 8 kernel arguments (a0..a7)");
  rf_.reset();
  stats_ = Stats();
  for (auto& w : warps_) {
    w.pc = entry;
    w.tmask = full_mask();
    w.active = true;
    w.instrs = 0;
    for (uint32_t t = 0; t < cfg_.num_threads; ++t) {
      uint32_t gtid = w.id * cfg_.num_threads + t;
      rf_.write(w.id, t, 1, EXIT_PC);                                // ra
      rf_.write(w.id, t, 2, cfg_.stack_top - gtid * cfg_.stack_size); // sp
      for (size_t a = 0; a < args.size(); ++a)
        rf_.write(w.id, t, 10 + uint32_t(a), args[a]);               // a0..a7
    }
  }
}

bool SimtCore::any_active() const {
  for (auto& w : warps_)
    if (w.active) return true;
  return false;
}

void SimtCore::fail(const Warp& w, const std::string& msg) const {
  throw SimtError("warp " + std::to_string(w.id) + " pc " + hex(w.pc) + ": " + msg, w.id, w.pc);
}

uint32_t SimtCore::csr_read(const Warp& w, uint32_t lane, uint16_t addr) const {
  switch (addr) {
  case csr::THREAD_ID:   return lane;
  case csr::WARP_ID:     return w.id;
  case csr::CORE_ID:     return cfg_.core_id;
  case csr::NUM_THREADS: return cfg_.num_threads;
  case csr::NUM_WARPS:   return cfg_.num_warps;
  case csr::NUM_CORES:   return 1;
  case csr::MHARTID:     return w.id * cfg_.num_threads + lane;
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "unsupported CSR 0x%03x", addr);
  fail(w, buf);
}

void SimtCore::step(Warp& w) {
  uint32_t raw;
  try {
    raw = imem_.fetch(w.pc);
  } catch (const MemFault& e) {
    fail(w, e.what());
  }
  Instr in = decode(raw);
  if (in.op == Op::ILLEGAL)
    fail(w, "illegal instruction " + hex(raw));

  const uint32_t n = cfg_.num_threads;
  const uint32_t mask = w.tmask;
  auto active = [&](uint32_t t) { return (mask >> t) & 1u; };

  // Warp-wide operand read: one vector register read per source, all lanes at once.
  std::vector<uint32_t> a = rf_.read_warp(w.id, in.rs1);
  std::vector<uint32_t> b = rf_.read_warp(w.id, in.rs2);
  std::vector<uint32_t> res(n, 0);
  bool writes_rd = false;
  uint32_t next_pc = w.pc + 4;

  ++stats_.warp_instrs;
  stats_.thread_instrs += uint32_t(__builtin_popcount(mask));
  ++w.instrs;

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

  case Op::JALR: {
    bool first = true;
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t target = (a[t] + uint32_t(in.imm)) & ~1u;
      if (first) { next_pc = target; first = false; }
      else if (target != next_pc)
        throw DivergenceError("warp " + std::to_string(w.id) + " pc " + hex(w.pc) +
                              ": divergent jalr targets (lane " + std::to_string(t) + ")",
                              w.id, w.pc, 0);
      res[t] = w.pc + 4;
    }
    writes_rd = true;
    break;
  }

  case Op::BEQ: case Op::BNE: case Op::BLT: case Op::BGE: case Op::BLTU: case Op::BGEU: {
    ++stats_.branches;
    uint32_t taken = 0;
    for (uint32_t t = 0; t < n; ++t)
      if (active(t) && branch_taken(in.op, a[t], b[t])) taken |= 1u << t;
    if (taken != 0 && taken != mask) {
      char buf[160];
      std::snprintf(buf, sizeof(buf),
                    "warp %u pc %s: divergent branch '%s' (taken mask 0x%08x, active mask 0x%08x)",
                    w.id, hex(w.pc).c_str(), disasm(in).c_str(), taken, mask);
      throw DivergenceError(buf, w.id, w.pc, taken);
    }
    if (taken) next_pc = w.pc + uint32_t(in.imm);
    break;
  }

  case Op::LB: case Op::LH: case Op::LW: case Op::LBU: case Op::LHU: {
    ++stats_.loads;
    uint32_t size = (in.op == Op::LW) ? 4 : (in.op == Op::LH || in.op == Op::LHU) ? 2 : 1;
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t addr = a[t] + uint32_t(in.imm);
      uint32_t v;
      try {
        v = dmem_.load(addr, size);
      } catch (const MemFault& e) {
        fail(w, "lane " + std::to_string(t) + ": " + e.what());
      }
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
    for (uint32_t t = 0; t < n; ++t) {
      if (!active(t)) continue;
      uint32_t addr = a[t] + uint32_t(in.imm);
      try {
        dmem_.store(addr, b[t], size);
      } catch (const MemFault& e) {
        fail(w, "lane " + std::to_string(t) + ": " + e.what());
      }
    }
    break;
  }

  case Op::ADDI: case Op::SLTI: case Op::SLTIU: case Op::XORI: case Op::ORI: case Op::ANDI:
  case Op::SLLI: case Op::SRLI: case Op::SRAI:
    for (uint32_t t = 0; t < n; ++t)
      if (active(t)) res[t] = alu(in.op, a[t], uint32_t(in.imm));
    writes_rd = true;
    break;

  case Op::ADD: case Op::SUB: case Op::SLL: case Op::SLT: case Op::SLTU: case Op::XOR:
  case Op::SRL: case Op::SRA: case Op::OR: case Op::AND:
  case Op::MUL: case Op::MULH: case Op::MULHSU: case Op::MULHU:
  case Op::DIV: case Op::DIVU: case Op::REM: case Op::REMU:
    for (uint32_t t = 0; t < n; ++t)
      if (active(t)) res[t] = alu(in.op, a[t], b[t]);
    writes_rd = true;
    break;

  // A single functional memory with in-order lanes is already sequentially consistent.
  case Op::FENCE:
    break;

  case Op::ECALL:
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

  if (writes_rd)
    rf_.write_warp(w.id, in.rd, res, mask);

  if (trace_) {
    std::printf("[w%u] %s: %-28s tmask=0x%08x", w.id, hex(w.pc).c_str(), disasm(in).c_str(), mask);
    if (writes_rd && in.rd != 0)
      std::printf("  x%u = {%u, %u, ..., %u}", in.rd, res[0], n > 1 ? res[1] : 0, res[n - 1]);
    std::printf("\n");
  }

  w.pc = next_pc;
  if (w.active && w.pc == EXIT_PC)
    w.active = false;
}

void SimtCore::run(uint64_t max_instrs) {
  while (any_active()) {
    for (auto& w : warps_) {
      if (!w.active) continue;
      if (stats_.warp_instrs >= max_instrs)
        fail(w, "instruction limit (" + std::to_string(max_instrs) + ") exceeded");
      step(w);
    }
  }
}

void SimtCore::print_stats() const {
  double util = stats_.warp_instrs
      ? 100.0 * double(stats_.thread_instrs) / double(stats_.warp_instrs * cfg_.num_threads) : 0.0;
  std::printf("SIMT stats: warp_instrs=%llu thread_instrs=%llu lane_utilization=%.1f%% "
              "branches=%llu loads=%llu stores=%llu lane_loads=%llu lane_stores=%llu\n",
              (unsigned long long)stats_.warp_instrs, (unsigned long long)stats_.thread_instrs, util,
              (unsigned long long)stats_.branches, (unsigned long long)stats_.loads,
              (unsigned long long)stats_.stores, (unsigned long long)dmem_.stats().loads,
              (unsigned long long)dmem_.stats().stores);
}

} // namespace nexus

// NEXUS GPU simulator - minimal RV32IMA + NEXUS assembler for hand-written test kernels
//
// The self-tests (nexus.cpp) are written in RISC-V assembly, but there is no
// assembler program in the loop: each method here builds the 32-bit word of
// one instruction by shifting its fields into place (the reverse of decode.cpp)
// and appends it to the program. Example: s.add(t2, t0, t1) emits
//     funct7=0 | rs2=t1 | rs1=t0 | funct3=0 | rd=t2 | opcode=0x33.
// Branch and jump targets are given as label names; their offsets are filled
// in by finish() once every label's address is known. Encodings were checked
// bit-for-bit against llvm-mc.
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace nexus::rv {

// ABI register names.
enum Reg : uint32_t {
  zero, ra, sp, gp, tp, t0, t1, t2, s0, s1,
  a0, a1, a2, a3, a4, a5, a6, a7,
  s2, s3, s4, s5, s6, s7, s8, s9, s10, s11,
  t3, t4, t5, t6,
};

// Emits machine code with forward/backward label resolution, so test kernels
// read like assembly and branch offsets are never hand-computed.
class Asm {
public:
  explicit Asm(uint32_t base) : base_(base) {}

  void label(const std::string& name) {
    if (labels_.count(name)) throw std::invalid_argument("duplicate label " + name);
    labels_[name] = pc();
  }
  uint32_t pc() const { return base_ + uint32_t(code_.size() * 4); }

  // U / J
  void lui(Reg rd, uint32_t imm20)   { emit(imm20 << 12 | rd << 7 | 0x37); }
  void auipc(Reg rd, uint32_t imm20) { emit(imm20 << 12 | rd << 7 | 0x17); }
  void jal(Reg rd, const std::string& l) { fix(l, J); emit(rd << 7 | 0x6F); }
  void jalr(Reg rd, Reg rs1, int32_t imm) { i_type(0x67, 0, rd, rs1, imm); }

  // Branches
  void beq(Reg a, Reg b, const std::string& l)  { branch(0, a, b, l); }
  void bne(Reg a, Reg b, const std::string& l)  { branch(1, a, b, l); }
  void blt(Reg a, Reg b, const std::string& l)  { branch(4, a, b, l); }
  void bge(Reg a, Reg b, const std::string& l)  { branch(5, a, b, l); }
  void bltu(Reg a, Reg b, const std::string& l) { branch(6, a, b, l); }
  void bgeu(Reg a, Reg b, const std::string& l) { branch(7, a, b, l); }

  // Loads / stores
  void lb(Reg rd, int32_t off, Reg rs1)  { i_type(0x03, 0, rd, rs1, off); }
  void lh(Reg rd, int32_t off, Reg rs1)  { i_type(0x03, 1, rd, rs1, off); }
  void lw(Reg rd, int32_t off, Reg rs1)  { i_type(0x03, 2, rd, rs1, off); }
  void lbu(Reg rd, int32_t off, Reg rs1) { i_type(0x03, 4, rd, rs1, off); }
  void lhu(Reg rd, int32_t off, Reg rs1) { i_type(0x03, 5, rd, rs1, off); }
  void sb(Reg rs2, int32_t off, Reg rs1) { s_type(0, rs1, rs2, off); }
  void sh(Reg rs2, int32_t off, Reg rs1) { s_type(1, rs1, rs2, off); }
  void sw(Reg rs2, int32_t off, Reg rs1) { s_type(2, rs1, rs2, off); }

  // Immediate ALU
  void addi(Reg rd, Reg rs1, int32_t imm)  { i_type(0x13, 0, rd, rs1, imm); }
  void slti(Reg rd, Reg rs1, int32_t imm)  { i_type(0x13, 2, rd, rs1, imm); }
  void sltiu(Reg rd, Reg rs1, int32_t imm) { i_type(0x13, 3, rd, rs1, imm); }
  void xori(Reg rd, Reg rs1, int32_t imm)  { i_type(0x13, 4, rd, rs1, imm); }
  void ori(Reg rd, Reg rs1, int32_t imm)   { i_type(0x13, 6, rd, rs1, imm); }
  void andi(Reg rd, Reg rs1, int32_t imm)  { i_type(0x13, 7, rd, rs1, imm); }
  void slli(Reg rd, Reg rs1, uint32_t sh)  { r_type(0x13, 1, 0x00, rd, rs1, Reg(sh & 31)); }
  void srli(Reg rd, Reg rs1, uint32_t sh)  { r_type(0x13, 5, 0x00, rd, rs1, Reg(sh & 31)); }
  void srai(Reg rd, Reg rs1, uint32_t sh)  { r_type(0x13, 5, 0x20, rd, rs1, Reg(sh & 31)); }

  // Register ALU (RV32I + M)
  void add(Reg rd, Reg a, Reg b)  { r_type(0x33, 0, 0x00, rd, a, b); }
  void sub(Reg rd, Reg a, Reg b)  { r_type(0x33, 0, 0x20, rd, a, b); }
  void sll(Reg rd, Reg a, Reg b)  { r_type(0x33, 1, 0x00, rd, a, b); }
  void slt(Reg rd, Reg a, Reg b)  { r_type(0x33, 2, 0x00, rd, a, b); }
  void sltu(Reg rd, Reg a, Reg b) { r_type(0x33, 3, 0x00, rd, a, b); }
  void xor_(Reg rd, Reg a, Reg b) { r_type(0x33, 4, 0x00, rd, a, b); }
  void srl(Reg rd, Reg a, Reg b)  { r_type(0x33, 5, 0x00, rd, a, b); }
  void sra(Reg rd, Reg a, Reg b)  { r_type(0x33, 5, 0x20, rd, a, b); }
  void or_(Reg rd, Reg a, Reg b)  { r_type(0x33, 6, 0x00, rd, a, b); }
  void and_(Reg rd, Reg a, Reg b) { r_type(0x33, 7, 0x00, rd, a, b); }
  void mul(Reg rd, Reg a, Reg b)  { r_type(0x33, 0, 0x01, rd, a, b); }
  void mulh(Reg rd, Reg a, Reg b) { r_type(0x33, 1, 0x01, rd, a, b); }
  void div(Reg rd, Reg a, Reg b)  { r_type(0x33, 4, 0x01, rd, a, b); }
  void divu(Reg rd, Reg a, Reg b) { r_type(0x33, 5, 0x01, rd, a, b); }
  void rem(Reg rd, Reg a, Reg b)  { r_type(0x33, 6, 0x01, rd, a, b); }
  void remu(Reg rd, Reg a, Reg b) { r_type(0x33, 7, 0x01, rd, a, b); }

  // RV32A, word size. Operand order follows the assembler: amoadd.w rd, rs2, (rs1)
  void lr_w(Reg rd, Reg addr)               { amo(0x02, rd, addr, zero); }
  void sc_w(Reg rd, Reg val, Reg addr)      { amo(0x03, rd, addr, val); }
  void amoswap_w(Reg rd, Reg val, Reg addr) { amo(0x01, rd, addr, val); }
  void amoadd_w(Reg rd, Reg val, Reg addr)  { amo(0x00, rd, addr, val); }
  void amoxor_w(Reg rd, Reg val, Reg addr)  { amo(0x04, rd, addr, val); }
  void amoand_w(Reg rd, Reg val, Reg addr)  { amo(0x0C, rd, addr, val); }
  void amoor_w(Reg rd, Reg val, Reg addr)   { amo(0x08, rd, addr, val); }
  void amomin_w(Reg rd, Reg val, Reg addr)  { amo(0x10, rd, addr, val); }
  void amomax_w(Reg rd, Reg val, Reg addr)  { amo(0x14, rd, addr, val); }
  void amominu_w(Reg rd, Reg val, Reg addr) { amo(0x18, rd, addr, val); }
  void amomaxu_w(Reg rd, Reg val, Reg addr) { amo(0x1C, rd, addr, val); }

  // NEXUS extension (custom-3, opcode 0x7B). Same bits as the toolchain's
  // `.insn r 0x7B, 0, 0, x0, x0, x0`.
  void nx_bar() { r_type(0x7B, 0, 0x00, zero, zero, zero); }

  // Any raw instruction word (for testing illegal encodings).
  void word(uint32_t w) { emit(w); }

  // System
  void csrr(Reg rd, uint32_t csr) { emit(csr << 20 | 0 << 15 | 2 << 12 | rd << 7 | 0x73); }
  void ecall()  { emit(0x00000073); }
  void ebreak() { emit(0x00100073); }
  void fence()  { emit(0x0FF0000F); }

  // Pseudo-instructions
  void nop()                 { addi(zero, zero, 0); }
  void mv(Reg rd, Reg rs)    { addi(rd, rs, 0); }
  void ret()                 { jalr(zero, ra, 0); }
  void j(const std::string& l)    { jal(zero, l); }
  void call(const std::string& l) { jal(ra, l); }
  // li (load immediate): a 32-bit constant needs lui (upper 20 bits) plus
  // addi (lower 12). addi sign-extends, so the upper part is adjusted to
  // compensate when the low 12 bits look negative.
  void li(Reg rd, uint32_t v) {
    int32_t lo = int32_t(v << 20) >> 20;           // sign-extended low 12 bits
    uint32_t hi = (v - uint32_t(lo)) >> 12;
    if (hi == 0) { addi(rd, zero, lo); return; }
    lui(rd, hi & 0xFFFFF);
    if (lo != 0) addi(rd, rd, lo);
  }

  // Resolve labels: for every branch/jump recorded in fixups_, compute the
  // offset from the instruction to its label and scatter its bits into the
  // B- or J-type immediate fields. Returns the finished program.
  std::vector<uint32_t> finish() {
    for (auto& f : fixups_) {
      auto it = labels_.find(f.label);
      if (it == labels_.end()) throw std::invalid_argument("undefined label " + f.label);
      uint32_t off = it->second - (base_ + uint32_t(f.idx * 4));
      uint32_t& w = code_[f.idx];
      if (f.kind == B) {
        w |= ((off >> 12) & 1) << 31 | ((off >> 5) & 0x3F) << 25 |
             ((off >> 1) & 0xF) << 8 | ((off >> 11) & 1) << 7;
      } else {
        w |= ((off >> 20) & 1) << 31 | ((off >> 1) & 0x3FF) << 21 |
             ((off >> 11) & 1) << 20 | ((off >> 12) & 0xFF) << 12;
      }
    }
    fixups_.clear();
    return code_;
  }

private:
  enum Kind { B, J };
  struct Fixup { size_t idx; std::string label; Kind kind; };

  void emit(uint32_t w) { code_.push_back(w); }
  void fix(const std::string& l, Kind k) { fixups_.push_back({code_.size(), l, k}); }

  void i_type(uint32_t opc, uint32_t f3, Reg rd, Reg rs1, int32_t imm) {
    check_imm12(imm);
    emit(uint32_t(imm & 0xFFF) << 20 | rs1 << 15 | f3 << 12 | rd << 7 | opc);
  }
  void s_type(uint32_t f3, Reg rs1, Reg rs2, int32_t imm) {
    check_imm12(imm);
    uint32_t u = uint32_t(imm);
    emit(((u >> 5) & 0x7F) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | (u & 0x1F) << 7 | 0x23);
  }
  void r_type(uint32_t opc, uint32_t f3, uint32_t f7, Reg rd, Reg rs1, Reg rs2) {
    emit(f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | opc);
  }
  void amo(uint32_t f5, Reg rd, Reg rs1, Reg rs2) {
    emit(f5 << 27 | rs2 << 20 | rs1 << 15 | 2 << 12 | rd << 7 | 0x2F);   // aq = rl = 0
  }
  void branch(uint32_t f3, Reg a, Reg b, const std::string& l) {
    fix(l, B);
    emit(b << 20 | a << 15 | f3 << 12 | 0x63);
  }
  static void check_imm12(int32_t imm) {
    if (imm < -2048 || imm > 2047) throw std::invalid_argument("immediate out of 12-bit range");
  }

  uint32_t base_;
  std::vector<uint32_t> code_;
  std::map<std::string, uint32_t> labels_;
  std::vector<Fixup> fixups_;
};

} // namespace nexus::rv

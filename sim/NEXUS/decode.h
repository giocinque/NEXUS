// NEXUS GPU simulator - RV32IM instruction decoder
#pragma once

#include <cstdint>
#include <string>

namespace nexus {

enum class Op : uint8_t {
  ILLEGAL,
  // RV32I
  LUI, AUIPC, JAL, JALR,
  BEQ, BNE, BLT, BGE, BLTU, BGEU,
  LB, LH, LW, LBU, LHU,
  SB, SH, SW,
  ADDI, SLTI, SLTIU, XORI, ORI, ANDI, SLLI, SRLI, SRAI,
  ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND,
  FENCE, ECALL, EBREAK,
  // Zicsr
  CSRRW, CSRRS, CSRRC, CSRRWI, CSRRSI, CSRRCI,
  // RV32M
  MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU,
};

// Decoded once per warp instruction and shared by every lane.
struct Instr {
  Op       op  = Op::ILLEGAL;
  uint8_t  rd  = 0;
  uint8_t  rs1 = 0;      // also the 5-bit zimm for CSRR*I
  uint8_t  rs2 = 0;
  int32_t  imm = 0;      // sign-extended immediate for the instruction's format
  uint16_t csr = 0;      // CSR address for Zicsr ops
  uint32_t raw = 0;
};

Instr decode(uint32_t raw);
std::string disasm(const Instr& in);
const char* op_name(Op op);

} // namespace nexus

// NEXUS GPU simulator - RV32IM instruction decoder
#include "decode.h"

#include <cstdio>

namespace nexus {

namespace {

constexpr uint32_t OPC_LOAD   = 0x03;
constexpr uint32_t OPC_FENCE  = 0x0F;
constexpr uint32_t OPC_OPIMM  = 0x13;
constexpr uint32_t OPC_AUIPC  = 0x17;
constexpr uint32_t OPC_STORE  = 0x23;
constexpr uint32_t OPC_OP     = 0x33;
constexpr uint32_t OPC_LUI    = 0x37;
constexpr uint32_t OPC_BRANCH = 0x63;
constexpr uint32_t OPC_JALR   = 0x67;
constexpr uint32_t OPC_JAL    = 0x6F;
constexpr uint32_t OPC_SYSTEM = 0x73;

int32_t imm_i(uint32_t r) { return int32_t(r) >> 20; }
int32_t imm_s(uint32_t r) { return (int32_t(r & 0xFE000000) >> 20) | int32_t((r >> 7) & 0x1F); }
int32_t imm_b(uint32_t r) {
  return (int32_t(r & 0x80000000) >> 19) | int32_t((r & 0x80) << 4) |
         int32_t((r >> 20) & 0x7E0) | int32_t((r >> 7) & 0x1E);
}
int32_t imm_u(uint32_t r) { return int32_t(r & 0xFFFFF000); }
int32_t imm_j(uint32_t r) {
  return (int32_t(r & 0x80000000) >> 11) | int32_t(r & 0xFF000) |
         int32_t((r >> 9) & 0x800) | int32_t((r >> 20) & 0x7FE);
}

} // namespace

Instr decode(uint32_t raw) {
  Instr in;
  in.raw = raw;
  in.rd  = (raw >> 7) & 0x1F;
  in.rs1 = (raw >> 15) & 0x1F;
  in.rs2 = (raw >> 20) & 0x1F;
  uint32_t opcode = raw & 0x7F;
  uint32_t f3 = (raw >> 12) & 0x7;
  uint32_t f7 = raw >> 25;

  switch (opcode) {
  case OPC_LUI:   in.op = Op::LUI;   in.imm = imm_u(raw); break;
  case OPC_AUIPC: in.op = Op::AUIPC; in.imm = imm_u(raw); break;
  case OPC_JAL:   in.op = Op::JAL;   in.imm = imm_j(raw); break;
  case OPC_JALR:
    if (f3 == 0) { in.op = Op::JALR; in.imm = imm_i(raw); }
    break;
  case OPC_BRANCH: {
    static const Op ops[8] = {Op::BEQ, Op::BNE, Op::ILLEGAL, Op::ILLEGAL,
                              Op::BLT, Op::BGE, Op::BLTU, Op::BGEU};
    in.op = ops[f3];
    in.imm = imm_b(raw);
    break;
  }
  case OPC_LOAD: {
    static const Op ops[8] = {Op::LB, Op::LH, Op::LW, Op::ILLEGAL,
                              Op::LBU, Op::LHU, Op::ILLEGAL, Op::ILLEGAL};
    in.op = ops[f3];
    in.imm = imm_i(raw);
    break;
  }
  case OPC_STORE: {
    static const Op ops[8] = {Op::SB, Op::SH, Op::SW, Op::ILLEGAL,
                              Op::ILLEGAL, Op::ILLEGAL, Op::ILLEGAL, Op::ILLEGAL};
    in.op = ops[f3];
    in.imm = imm_s(raw);
    break;
  }
  case OPC_OPIMM:
    in.imm = imm_i(raw);
    switch (f3) {
    case 0: in.op = Op::ADDI;  break;
    case 2: in.op = Op::SLTI;  break;
    case 3: in.op = Op::SLTIU; break;
    case 4: in.op = Op::XORI;  break;
    case 6: in.op = Op::ORI;   break;
    case 7: in.op = Op::ANDI;  break;
    case 1:
      if (f7 == 0x00) { in.op = Op::SLLI; in.imm = in.rs2; }
      break;
    case 5:
      if (f7 == 0x00)      { in.op = Op::SRLI; in.imm = in.rs2; }
      else if (f7 == 0x20) { in.op = Op::SRAI; in.imm = in.rs2; }
      break;
    }
    break;
  case OPC_OP:
    if (f7 == 0x00) {
      static const Op ops[8] = {Op::ADD, Op::SLL, Op::SLT, Op::SLTU,
                                Op::XOR, Op::SRL, Op::OR, Op::AND};
      in.op = ops[f3];
    } else if (f7 == 0x20) {
      if (f3 == 0) in.op = Op::SUB;
      if (f3 == 5) in.op = Op::SRA;
    } else if (f7 == 0x01) {
      static const Op ops[8] = {Op::MUL, Op::MULH, Op::MULHSU, Op::MULHU,
                                Op::DIV, Op::DIVU, Op::REM, Op::REMU};
      in.op = ops[f3];
    }
    break;
  case OPC_FENCE:
    in.op = Op::FENCE;
    break;
  case OPC_SYSTEM:
    in.csr = uint16_t(raw >> 20);
    switch (f3) {
    case 0:
      if (raw == 0x00000073) in.op = Op::ECALL;
      else if (raw == 0x00100073) in.op = Op::EBREAK;
      break;
    case 1: in.op = Op::CSRRW;  break;
    case 2: in.op = Op::CSRRS;  break;
    case 3: in.op = Op::CSRRC;  break;
    case 5: in.op = Op::CSRRWI; break;
    case 6: in.op = Op::CSRRSI; break;
    case 7: in.op = Op::CSRRCI; break;
    }
    break;
  }
  return in;
}

const char* op_name(Op op) {
  switch (op) {
  case Op::ILLEGAL: return "illegal";
  case Op::LUI: return "lui";     case Op::AUIPC: return "auipc";
  case Op::JAL: return "jal";     case Op::JALR: return "jalr";
  case Op::BEQ: return "beq";     case Op::BNE: return "bne";
  case Op::BLT: return "blt";     case Op::BGE: return "bge";
  case Op::BLTU: return "bltu";   case Op::BGEU: return "bgeu";
  case Op::LB: return "lb";       case Op::LH: return "lh";
  case Op::LW: return "lw";       case Op::LBU: return "lbu";
  case Op::LHU: return "lhu";     case Op::SB: return "sb";
  case Op::SH: return "sh";       case Op::SW: return "sw";
  case Op::ADDI: return "addi";   case Op::SLTI: return "slti";
  case Op::SLTIU: return "sltiu"; case Op::XORI: return "xori";
  case Op::ORI: return "ori";     case Op::ANDI: return "andi";
  case Op::SLLI: return "slli";   case Op::SRLI: return "srli";
  case Op::SRAI: return "srai";   case Op::ADD: return "add";
  case Op::SUB: return "sub";     case Op::SLL: return "sll";
  case Op::SLT: return "slt";     case Op::SLTU: return "sltu";
  case Op::XOR: return "xor";     case Op::SRL: return "srl";
  case Op::SRA: return "sra";     case Op::OR: return "or";
  case Op::AND: return "and";     case Op::FENCE: return "fence";
  case Op::ECALL: return "ecall"; case Op::EBREAK: return "ebreak";
  case Op::CSRRW: return "csrrw"; case Op::CSRRS: return "csrrs";
  case Op::CSRRC: return "csrrc"; case Op::CSRRWI: return "csrrwi";
  case Op::CSRRSI: return "csrrsi"; case Op::CSRRCI: return "csrrci";
  case Op::MUL: return "mul";     case Op::MULH: return "mulh";
  case Op::MULHSU: return "mulhsu"; case Op::MULHU: return "mulhu";
  case Op::DIV: return "div";     case Op::DIVU: return "divu";
  case Op::REM: return "rem";     case Op::REMU: return "remu";
  }
  return "?";
}

std::string disasm(const Instr& in) {
  char buf[64];
  const char* n = op_name(in.op);
  switch (in.op) {
  case Op::LUI: case Op::AUIPC:
    std::snprintf(buf, sizeof(buf), "%s x%u, 0x%x", n, in.rd, uint32_t(in.imm) >> 12); break;
  case Op::JAL:
    std::snprintf(buf, sizeof(buf), "%s x%u, %d", n, in.rd, in.imm); break;
  case Op::JALR:
  case Op::LB: case Op::LH: case Op::LW: case Op::LBU: case Op::LHU:
    std::snprintf(buf, sizeof(buf), "%s x%u, %d(x%u)", n, in.rd, in.imm, in.rs1); break;
  case Op::SB: case Op::SH: case Op::SW:
    std::snprintf(buf, sizeof(buf), "%s x%u, %d(x%u)", n, in.rs2, in.imm, in.rs1); break;
  case Op::BEQ: case Op::BNE: case Op::BLT: case Op::BGE: case Op::BLTU: case Op::BGEU:
    std::snprintf(buf, sizeof(buf), "%s x%u, x%u, %d", n, in.rs1, in.rs2, in.imm); break;
  case Op::ADDI: case Op::SLTI: case Op::SLTIU: case Op::XORI: case Op::ORI: case Op::ANDI:
  case Op::SLLI: case Op::SRLI: case Op::SRAI:
    std::snprintf(buf, sizeof(buf), "%s x%u, x%u, %d", n, in.rd, in.rs1, in.imm); break;
  case Op::CSRRW: case Op::CSRRS: case Op::CSRRC:
    std::snprintf(buf, sizeof(buf), "%s x%u, 0x%03x, x%u", n, in.rd, in.csr, in.rs1); break;
  case Op::CSRRWI: case Op::CSRRSI: case Op::CSRRCI:
    std::snprintf(buf, sizeof(buf), "%s x%u, 0x%03x, %u", n, in.rd, in.csr, in.rs1); break;
  case Op::FENCE: case Op::ECALL: case Op::EBREAK: case Op::ILLEGAL:
    std::snprintf(buf, sizeof(buf), "%s", n); break;
  default:
    std::snprintf(buf, sizeof(buf), "%s x%u, x%u, x%u", n, in.rd, in.rs1, in.rs2); break;
  }
  return buf;
}

} // namespace nexus

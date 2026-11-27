// NEXUS GPU simulator - RV32IMA + NEXUS-extension instruction decoder
//
// What this file does
// --------------------
// Every RISC-V instruction is one 32-bit word. Decoding means cutting that word
// into its fields and deciding which operation it is. The result is an `Instr`
// (decode.h): the operation (`op`), the register numbers (`rd`, `rs1`, `rs2`),
// and the immediate constant (`imm`), already sign-extended.
//
// Where the fields sit (bit 31 on the left, bit 0 on the right):
//
//   31      25 24  20 19  15 14  12 11   7 6      0
//   [ funct7  ][ rs2 ][ rs1 ][funct3][ rd  ][opcode]   R-type (register-register)
//   [    imm[11:0]   ][ rs1 ][funct3][ rd  ][opcode]   I-type (loads, addi, jalr, csr)
//   [imm[11:5]][ rs2 ][ rs1 ][funct3][imm4:0][opcode]  S-type (stores)
//   B-type (branches), U-type (lui/auipc), J-type (jal): immediates scattered,
//   see the imm_* helpers below.
//
// The 7-bit opcode picks the family (load, store, branch, ...); funct3 and
// funct7 pick the exact operation inside the family. Any combination this
// machine does not implement stays Op::ILLEGAL, and the SM reports it as an
// illegal-instruction error instead of guessing (D13).
//
// The decoder is pure: same 32 bits in, same Instr out, no state. The SM
// calls it once per warp instruction, not once per lane (D5).
#include "decode.h"

#include <cstdio>

namespace nexus {

namespace {

// Opcode values (bits 6..0) of each instruction family, from the RISC-V spec.
// OPC_NEXUS (0x7B, the 'custom-3' space reserved for extensions) is defined in
// decode.h because the assembler and tests use it too (D22).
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
constexpr uint32_t OPC_AMO    = 0x2F;

// Immediate extraction. RISC-V scatters the bits of an immediate across the
// word so that the register fields always stay in the same place; these
// helpers put the pieces back together.
//
// Sign extension trick: `int32_t(r) >> n` is an *arithmetic* shift, so the
// sign bit (bit 31) is copied into the upper bits. That is how a 12-bit field
// like 0xFFF becomes -1 instead of 4095.
//
// I-type: imm[11:0] = bits 31..20.
int32_t imm_i(uint32_t r) { return int32_t(r) >> 20; }
// S-type: imm[11:5] = bits 31..25, imm[4:0] = bits 11..7 (where rd would be).
int32_t imm_s(uint32_t r) { return (int32_t(r & 0xFE000000) >> 20) | int32_t((r >> 7) & 0x1F); }
// B-type (branch offset, always even, so bit 0 is not stored):
//   imm[12] = bit 31, imm[11] = bit 7, imm[10:5] = bits 30..25, imm[4:1] = bits 11..8.
int32_t imm_b(uint32_t r) {
  return (int32_t(r & 0x80000000) >> 19) | int32_t((r & 0x80) << 4) |
         int32_t((r >> 20) & 0x7E0) | int32_t((r >> 7) & 0x1E);
}
// U-type: the upper 20 bits as they are; the low 12 bits are zero (lui, auipc).
int32_t imm_u(uint32_t r) { return int32_t(r & 0xFFFFF000); }
// J-type (jal offset, always even):
//   imm[20] = bit 31, imm[19:12] = bits 19..12, imm[11] = bit 20, imm[10:1] = bits 30..21.
int32_t imm_j(uint32_t r) {
  return (int32_t(r & 0x80000000) >> 11) | int32_t(r & 0xFF000) |
         int32_t((r >> 9) & 0x800) | int32_t((r >> 20) & 0x7FE);
}

} // namespace

// Decode one instruction word. The register fields are taken from the same
// bit positions for every format; an operation that does not use one simply
// ignores it.
Instr decode(uint32_t raw) {
  Instr in;
  in.raw = raw;
  in.rd  = (raw >> 7) & 0x1F;
  in.rs1 = (raw >> 15) & 0x1F;
  in.rs2 = (raw >> 20) & 0x1F;
  uint32_t opcode = raw & 0x7F;
  uint32_t f3 = (raw >> 12) & 0x7;
  uint32_t f7 = raw >> 25;

  // One case per family. Tables indexed by funct3 map the 8 possible values
  // to operations; holes in a table are Op::ILLEGAL (no such instruction).
  switch (opcode) {
  case OPC_LUI:   in.op = Op::LUI;   in.imm = imm_u(raw); break;
  case OPC_AUIPC: in.op = Op::AUIPC; in.imm = imm_u(raw); break;
  case OPC_JAL:   in.op = Op::JAL;   in.imm = imm_j(raw); break;
  // lui: rd = imm (upper 20 bits). auipc: rd = pc + imm. jal: rd = pc + 4, jump
  // to pc + imm. jalr: rd = pc + 4, jump to rs1 + imm (used for function return).
  case OPC_JALR:
    if (f3 == 0) { in.op = Op::JALR; in.imm = imm_i(raw); }
    break;
  // Conditional branches compare rs1 with rs2; funct3 says how. A branch is
  // where SIMT divergence can happen: the SM checks that all lanes agree (D9).
  case OPC_BRANCH: {
    static const Op ops[8] = {Op::BEQ, Op::BNE, Op::ILLEGAL, Op::ILLEGAL,
                              Op::BLT, Op::BGE, Op::BLTU, Op::BGEU};
    in.op = ops[f3];
    in.imm = imm_b(raw);
    break;
  }
  // Loads: rd = memory[rs1 + imm]. lb/lh sign-extend the byte/halfword,
  // lbu/lhu zero-extend it, lw reads a full 32-bit word.
  case OPC_LOAD: {
    static const Op ops[8] = {Op::LB, Op::LH, Op::LW, Op::ILLEGAL,
                              Op::LBU, Op::LHU, Op::ILLEGAL, Op::ILLEGAL};
    in.op = ops[f3];
    in.imm = imm_i(raw);
    break;
  }
  // Stores: memory[rs1 + imm] = rs2 (low byte, halfword or whole word).
  case OPC_STORE: {
    static const Op ops[8] = {Op::SB, Op::SH, Op::SW, Op::ILLEGAL,
                              Op::ILLEGAL, Op::ILLEGAL, Op::ILLEGAL, Op::ILLEGAL};
    in.op = ops[f3];
    in.imm = imm_s(raw);
    break;
  }
  // Arithmetic with an immediate: rd = rs1 <op> imm. For the shifts the
  // amount is the 5-bit field where rs2 would be, and funct7 tells a logical
  // right shift (srli, zeros in) from an arithmetic one (srai, sign in).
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
  // Register-register arithmetic: rd = rs1 <op> rs2. funct7 = 0x00 base
  // operations, 0x20 sub/sra, 0x01 the M extension (multiply/divide).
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
  // fence orders memory accesses on real hardware. NEXUS executes every
  // access immediately and in order (sequentially consistent, D11), so it is
  // decoded but does nothing.
  case OPC_FENCE:
    in.op = Op::FENCE;
    break;
  // System instructions. The CSR number is the top 12 bits. Kernels only read
  // CSRs, to learn their lane / warp / SM IDs (D7); ecall/ebreak are decoded
  // so the SM can reject them with a clear message.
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

  // RV32A: only word size (funct3 = 2). funct5 selects the operation; the
  // aq/rl ordering bits (25, 26) are accepted and need no action because the
  // model is sequentially consistent (D11, D23).
  case OPC_AMO:
    if (f3 == 2) {
      switch (raw >> 27) {
      case 0x02: if (in.rs2 == 0) in.op = Op::LR_W; break;
      case 0x03: in.op = Op::SC_W;      break;
      case 0x01: in.op = Op::AMOSWAP_W; break;
      case 0x00: in.op = Op::AMOADD_W;  break;
      case 0x04: in.op = Op::AMOXOR_W;  break;
      case 0x0C: in.op = Op::AMOAND_W;  break;
      case 0x08: in.op = Op::AMOOR_W;   break;
      case 0x10: in.op = Op::AMOMIN_W;  break;
      case 0x14: in.op = Op::AMOMAX_W;  break;
      case 0x18: in.op = Op::AMOMINU_W; break;
      case 0x1C: in.op = Op::AMOMAXU_W; break;
      }
    }
    break;

  // NEXUS extension (custom-3). funct3 selects the operation. Fields an
  // operation does not use must be zero, so they stay free for later
  // versions and a mistyped encoding is illegal rather than reinterpreted.
  case OPC_NEXUS:
    if (f3 == 0 && f7 == 0 && in.rd == 0 && in.rs1 == 0 && in.rs2 == 0)
      in.op = Op::NX_BAR;
    break;
  }
  return in;
}

// Mnemonic of an operation, for error messages, disassembly and traces.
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
  case Op::LR_W: return "lr.w";   case Op::SC_W: return "sc.w";
  case Op::AMOSWAP_W: return "amoswap.w"; case Op::AMOADD_W: return "amoadd.w";
  case Op::AMOXOR_W: return "amoxor.w";   case Op::AMOAND_W: return "amoand.w";
  case Op::AMOOR_W: return "amoor.w";     case Op::AMOMIN_W: return "amomin.w";
  case Op::AMOMAX_W: return "amomax.w";   case Op::AMOMINU_W: return "amominu.w";
  case Op::AMOMAXU_W: return "amomaxu.w";
  case Op::NX_BAR: return "nx.bar";
  }
  return "?";
}

// One instruction as text in the usual assembly syntax, e.g. "lw x15, 8(x10)".
// Used in error messages and in the trace viewer's "instruction" row.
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
  case Op::LR_W:
    std::snprintf(buf, sizeof(buf), "%s x%u, (x%u)", n, in.rd, in.rs1); break;
  case Op::SC_W: case Op::AMOSWAP_W: case Op::AMOADD_W: case Op::AMOXOR_W: case Op::AMOAND_W:
  case Op::AMOOR_W: case Op::AMOMIN_W: case Op::AMOMAX_W: case Op::AMOMINU_W: case Op::AMOMAXU_W:
    std::snprintf(buf, sizeof(buf), "%s x%u, x%u, (x%u)", n, in.rd, in.rs2, in.rs1); break;
  case Op::FENCE: case Op::ECALL: case Op::EBREAK: case Op::ILLEGAL: case Op::NX_BAR:
    std::snprintf(buf, sizeof(buf), "%s", n); break;
  default:
    std::snprintf(buf, sizeof(buf), "%s x%u, x%u, x%u", n, in.rd, in.rs1, in.rs2); break;
  }
  return buf;
}

} // namespace nexus

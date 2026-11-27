// NEXUS GPU simulator - execution trace for the viewer (D33)
//
// The tracer records one run while it happens, then writes it as JSON for the
// viewer (viewer/nexus_viewer.html). It only observes: nothing it does feeds
// back into the simulation. The GPU calls begin_step()/end_step() around each
// warp instruction; the SM calls on_access() for each lane's memory access.
// The layout of the JSON is described above write_json().
#include "trace.h"

#include <cstdio>
#include <set>

#include "decode.h"
#include "gpu.h"

namespace nexus {

namespace {

// A C++ string as a JSON string literal (quotes added, special characters escaped).
std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
    case '"':  o += "\\\""; break;
    case '\\': o += "\\\\"; break;
    case '\n': o += "\\n";  break;
    case '\t': o += "\\t";  break;
    default:
      if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
      else o += char(c);
    }
  }
  return o + "\"";
}

// R = read, W = write, A = atomic, as stored in the trace.
const char* kind_name(int k) {
  switch (k) {
  case int(MemAccess::Kind::READ):   return "R";
  case int(MemAccess::Kind::WRITE):  return "W";
  case int(MemAccess::Kind::ATOMIC): return "A";
  }
  return "?";
}

// Upper limit on how many host-written words the trace stores.
constexpr size_t MAX_INIT_WORDS = 1u << 16;

} // namespace

// Before the first step: remember every word the host had written (the
// kernel's inputs), so the viewer can show starting values and tell "input"
// from "never written". Stacks are skipped: no other thread can see them.
void Tracer::snapshot() {
  snapped_ = true;
  auto take = [&](DataMemory& mem, uint32_t space) {
    for (auto& r : mem.regions()) {
      if (r.name == "stack") continue;        // private, per thread: never shared
      for (uint32_t a = r.base; a + 4 <= r.base + r.size; a += 4) {
        if (init_.size() >= MAX_INIT_WORDS) return;
        if (mem.initialized(a, 4)) init_.push_back({space, a, mem.read_words(a, 1)[0]});
      }
    }
  };
  take(gpu_.global(), 0);
  for (uint32_t i = 0; i < gpu_.config().num_sms; ++i) take(gpu_.sm(i).shared(), 1 + i);
}

// A warp is about to issue: start a new step record (which warp, where).
void Tracer::begin_step(uint64_t step, uint32_t sm, uint32_t warp, uint32_t pc, uint32_t mask) {
  if (!snapped_) snapshot();
  if (step >= max_steps_) { truncated_ = true; return; }
  steps_.push_back(Step{sm, warp, pc, mask, -1, 0, 0, {}});
}

// After it issued: did it start waiting at a barrier, release a barrier
// (it was the last to arrive), or exit?
void Tracer::end_step(bool at_barrier, bool released, bool exited) {
  if (truncated_ || steps_.empty()) return;
  Step& s = steps_.back();
  s.bar = exited ? 3 : at_barrier ? 1 : released ? 2 : 0;
}

// One lane's memory access during the current step.
void Tracer::on_access(const MemAccess& a) {
  if (truncated_ || steps_.empty()) return;
  Step& s = steps_.back();
  s.kind = int(a.kind);
  s.space = a.space;
  s.acc.push_back({a.lane, a.addr, a.value});
}

// Layout (all numbers decimal; the viewer formats addresses):
//   steps[i] = [sm, warp, pc, mask, bar]                                  no memory access
//            | [sm, warp, pc, mask, bar, kind, space, lanes, addrs, values]
//   lanes  = null when they are exactly the set bits of mask, in order
//   addrs  = {"b": base, "s": stride} when addr = base + stride * k for the k-th lane
void Tracer::write_json(std::ostream& os, const Outcome& out) const {
  const GpuConfig& cfg = gpu_.config();
  os << "{\n\"format\": \"nexus-trace-1\",\n"
     << "\"kernel\": " << json_str(out.kernel) << ",\n"
     << "\"label\": " << json_str(out.label) << ",\n"
     << "\"scheduler\": " << json_str(out.scheduler) << ",\n"
     << "\"config\": {\"sms\": " << cfg.num_sms << ", \"warps\": " << cfg.warps_per_sm
     << ", \"lanes\": " << cfg.threads_per_warp << ", \"shared_base\": " << cfg.shared_base << "},\n"
     << "\"outcome\": {\"finished\": " << (out.finished ? "true" : "false")
     << ", \"output\": " << json_str(out.output) << ", \"error\": " << json_str(out.error)
     << ", \"error_kind\": " << json_str(out.error_kind) << ", \"out_addr\": " << out.out_addr
     << ",\n  \"expected\": [";
  for (size_t i = 0; i < out.expected.size(); ++i) os << (i ? "," : "") << out.expected[i];
  os << "],\n  \"got\": [";
  for (size_t i = 0; i < out.got.size(); ++i) os << (i ? "," : "") << out.got[i];
  os << "]},\n\"truncated\": " << (truncated_ ? "true" : "false") << ",\n";

  // Program: every PC that issued, with its disassembly and line of C.
  std::set<uint32_t> pcs;
  for (auto& s : steps_) pcs.insert(s.pc);
  for (auto& f : gpu_.checker().findings()) { pcs.insert(f.pc_a); if (f.pc_b) pcs.insert(f.pc_b); }
  os << "\"program\": [\n";
  bool first = true;
  for (uint32_t pc : pcs) {
    if (pc < cfg.imem_base || pc >= cfg.imem_base + cfg.imem_size) continue;
    os << (first ? "" : ",\n") << "  [" << pc << ", "
       << json_str(disasm(decode(gpu_.imem().fetch(pc)))) << ", "
       << json_str(gpu_.source().loc(pc)) << ", " << json_str(gpu_.source().text(pc)) << "]";
    first = false;
  }
  os << "\n],\n";

  // Memory regions the kernel can share (stacks are private and left out).
  os << "\"regions\": [";
  first = true;
  auto regions = [&](const DataMemory& mem, uint32_t space, const std::string& suffix) {
    for (auto& r : mem.regions()) {
      if (r.name == "stack") continue;
      os << (first ? "\n  " : ",\n  ") << "{\"name\": " << json_str(r.name + suffix)
         << ", \"space\": " << space << ", \"base\": " << r.base << ", \"size\": " << r.size << "}";
      first = false;
    }
  };
  regions(gpu_.global(), 0, "");
  for (uint32_t i = 0; i < cfg.num_sms; ++i)
    regions(gpu_.sm(i).shared(), 1 + i, " (sm " + std::to_string(i) + ")");
  os << "\n],\n";

  // Memory as the host left it before the kernel started: [space, addr, value].
  os << "\"init\": [";
  for (size_t i = 0; i < init_.size(); ++i)
    os << (i ? "," : "") << (i % 8 ? "" : "\n  ") << "[" << init_[i].space << ","
       << init_[i].addr << "," << init_[i].value << "]";
  os << "\n],\n";

  // Steps.
  os << "\"steps\": [";
  for (size_t i = 0; i < steps_.size(); ++i) {
    const Step& s = steps_[i];
    os << (i ? ",\n  " : "\n  ") << "[" << s.sm << "," << s.warp << "," << s.pc << "," << s.mask
       << "," << int(s.bar);
    if (s.kind >= 0) {
      os << ",\"" << kind_name(s.kind) << "\"," << s.space << ",";
      bool lanes_implicit = true;
      uint32_t k = 0;
      for (uint32_t l = 0; l < 32 && lanes_implicit; ++l)
        if (s.mask >> l & 1) {
          if (k >= s.acc.size() || s.acc[k].lane != l) lanes_implicit = false;
          ++k;
        }
      lanes_implicit &= k == s.acc.size();
      if (lanes_implicit) os << "null";
      else {
        os << "[";
        for (size_t j = 0; j < s.acc.size(); ++j) os << (j ? "," : "") << s.acc[j].lane;
        os << "]";
      }
      bool affine = s.acc.size() >= 2;
      int64_t stride = affine ? int64_t(s.acc[1].addr) - int64_t(s.acc[0].addr) : 0;
      for (size_t j = 1; j < s.acc.size() && affine; ++j)
        affine = int64_t(s.acc[j].addr) - int64_t(s.acc[j - 1].addr) == stride;
      if (affine) os << ",{\"b\":" << s.acc[0].addr << ",\"s\":" << stride << "}";
      else {
        os << ",[";
        for (size_t j = 0; j < s.acc.size(); ++j) os << (j ? "," : "") << s.acc[j].addr;
        os << "]";
      }
      os << ",[";
      for (size_t j = 0; j < s.acc.size(); ++j) os << (j ? "," : "") << s.acc[j].value;
      os << "]";
    }
    os << "]";
  }
  os << "\n],\n";

  // Findings and every occurrence of each.
  const auto& fs = gpu_.checker().findings();
  os << "\"findings\": [";
  for (size_t i = 0; i < fs.size(); ++i)
    os << (i ? ",\n  " : "\n  ") << "{\"kind\": " << json_str(finding_name(fs[i].kind))
       << ", \"pc_a\": " << fs[i].pc_a << ", \"pc_b\": " << fs[i].pc_b << ", \"count\": "
       << fs[i].count << ", \"text\": " << json_str(fs[i].text) << "}";
  os << "\n],\n";
  // hits[i] = [finding, step, other_step, space, addr, sm, warp, lane, other_sm, other_warp, other_lane]
  const auto& hs = gpu_.checker().hits();
  os << "\"hits\": [";
  for (size_t i = 0; i < hs.size(); ++i) {
    const Hit& h = hs[i];
    os << (i ? "," : "") << (i % 4 ? "" : "\n  ") << "[" << h.finding << "," << h.step << ","
       << h.other_step << "," << h.space << "," << h.addr << "," << h.sm << "," << h.warp << ","
       << h.lane << "," << h.other_sm << "," << h.other_warp << "," << h.other_lane << "]";
  }
  os << "\n]\n}\n";
}

} // namespace nexus

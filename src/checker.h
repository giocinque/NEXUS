// NEXUS GPU simulator - concurrency and memory checker (Simulee-style, D26-D27)
#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "source_map.h"

namespace nexus {

// A problem the checker found. Unlike SimtError, findings do not stop the
// kernel: a race is reported and execution continues, so one run can surface
// several bugs and still produce an output to compare against the golden one.
struct Finding {
  enum class Kind {
    RACE,               // conflicting accesses from different warps, unordered (D26)
    INTRA_WARP_WRITE,   // several lanes of one store write the same word (D26)
    UNINIT_READ,        // load from memory nothing has written (D27)
    REDUNDANT_BARRIER,  // nx.bar that never ordered a conflicting pair (D26)
  };
  Kind        kind;
  std::string text;     // first occurrence, with SM/warp/lane/PC/step
  uint32_t    pc_a = 0, pc_b = 0;
  uint64_t    count = 1;  // dynamic occurrences of this (kind, pc_a, pc_b)
};

const char* finding_name(Finding::Kind k);

// One dynamic occurrence of a finding: where and when it happened. A Finding
// keeps only the first occurrence's text; hits keep every one (up to a cap) so
// the trace viewer can mark each racing word at the step it raced (D33).
struct Hit {
  size_t   finding = 0;            // index into Checker::findings()
  uint64_t step = 0;               // step of the access that completed the pair
  uint64_t other_step = 0;         // step of the earlier access (races only)
  uint32_t space = 0, addr = 0;    // word involved
  uint32_t sm = 0, warp = 0, lane = 0;
  int32_t  other_sm = -1, other_warp = -1, other_lane = -1;   // -1 = none
};

// One lane's memory access, as the SM reports it.
struct MemAccess {
  enum class Kind { READ, WRITE, ATOMIC };
  Kind     kind;
  uint32_t sm, warp, lane, pc;
  uint32_t space;   // 0 = global, 1 + SM = that SM's shared memory
  uint32_t addr;    // byte address; tracked per aligned word
  uint32_t value;   // value written (WRITE), for messages only
};

// Happens-before race detection at warp granularity.
//
// Each warp has a vector clock. Two things create order between warps:
//  - an nx.bar release joins the clocks of every warp of that SM;
//  - an atomic on a word acquires the word's clock and releases into it,
//    so a flag set with an atomic orders the setter's earlier writes before
//    the reader's later reads (message passing).
// Every word keeps its last write and its last read per warp. An access races
// with a remembered one if they come from different warps, at least one is a
// plain write (two atomics never race), and the remembered access is not
// ordered before the current one by the vector clocks.
class Checker {
public:
  void configure(uint32_t num_sms, uint32_t warps_per_sm);
  void reset();
  void set_step(uint64_t step) { step_ = step; }
  bool enabled() const { return enabled_; }
  void set_source(const SourceMap* src) { src_ = src; }
  void set_enabled(bool on) { enabled_ = on; }

  void on_access(const MemAccess& a);
  void on_uninit_read(const MemAccess& a);
  // Lanes `lanes` of one store instruction all wrote the word at addr.
  void on_intra_warp_write(uint32_t sm, uint32_t warp, uint32_t pc, uint32_t space, uint32_t addr,
                           const std::vector<uint32_t>& lanes, bool same_value);
  // All warps of `sm` were released from the nx.bar at `pc`.
  void on_barrier_release(uint32_t sm, uint32_t pc);

  // Counterfactual redundancy check (D26): re-analyses the logged events once
  // per barrier PC, as if that barrier ordered nothing. A barrier whose
  // removal introduces no new race is reported redundant. Call after a run.
  void finish();

  const std::vector<Finding>& findings() const { return findings_; }
  const std::vector<Hit>& hits() const { return hits_; }
  uint64_t count(Finding::Kind k) const;

private:
  struct Rec {                    // one remembered access
    int32_t  gw = -1;             // global warp index; -1 = none
    uint32_t clock = 0, sm = 0, lane = 0, pc = 0;
    uint64_t step = 0;
    bool     atomic = false;
  };
  struct Shadow {
    Rec write;
    std::vector<Rec> reads;       // indexed by global warp
  };
  using VC = std::vector<uint32_t>;

  uint32_t gw(uint32_t sm, uint32_t warp) const { return sm * warps_ + warp; }
  struct Event {                  // the checker's input, logged for finish()
    bool     release;             // true: barrier release (sm, pc); false: access a
    MemAccess a;
    uint64_t step;
  };
  bool ordered(const Rec& prev, uint32_t cur_gw) const;
  void check_pair(const Rec& prev, const MemAccess& cur, uint32_t cur_gw, bool prev_is_write,
                  bool cur_is_write);
  void analyze(const MemAccess& a);
  void apply_release(uint32_t sm);
  std::set<std::pair<uint32_t, uint32_t>> race_pairs() const;
  size_t report(Finding::Kind k, uint32_t pc_a, uint32_t pc_b, const std::string& text);
  void hit(const Hit& h) { if (hits_.size() < MAX_HITS) hits_.push_back(h); }
  static constexpr size_t MAX_HITS = 20000;
  std::string where(uint32_t sm, uint32_t warp, uint32_t lane, uint32_t pc, uint64_t step) const;

  bool enabled_ = true;
  const SourceMap* src_ = nullptr;
  uint32_t sms_ = 1, warps_ = 1;
  uint64_t step_ = 0;
  std::vector<VC> vc_;                                  // per global warp
  std::unordered_map<uint64_t, Shadow> shadow_;         // (space, word) -> history
  std::unordered_map<uint64_t, VC> sync_;               // atomic sync clocks per word
  std::map<uint32_t, uint64_t> bar_released_;           // barrier pc -> releases
  std::vector<Event> log_;                              // every access and release, in order
  std::vector<Finding> findings_;
  std::vector<Hit> hits_;
  std::map<std::tuple<int, uint32_t, uint32_t>, size_t> index_;   // dedupe
};

} // namespace nexus

// NEXUS GPU simulator - concurrency and memory checker (Simulee-style, D26-D27)
//
// What this file does
// --------------------
// The checker watches every memory access the SMs make and reports bugs
// WITHOUT stopping the kernel (stopping errors are the SM's job):
//
//   race              two warps touch the same word, at least one writes, and
//                     nothing (barrier or atomic) forces one to happen first
//   intra-warp write  lanes of ONE store instruction write the same word
//   uninitialized     a read of bytes nothing has written
//   redundant barrier a barrier that could be removed without creating a race
//
// How races are found: vector clocks, explained with an example
// -------------------------------------------------------------
// Question: when warp 0 reads s[5] at step 280, and warp 1 wrote s[5] at step
// 239, is that write guaranteed to come first? "It happened earlier in THIS
// run" is not enough: another schedule could run warp 0 first. The write is
// guaranteed first only if something ORDERS the two warps: a barrier both
// passed in between, or an atomic hand-off.
//
// Each warp keeps a vector clock: one counter per warp in the GPU. Warp g's
// own entry vc[g][g] counts its "epochs"; vc[g][h] says "warp g is guaranteed
// to come after the first vc[g][h] epochs of warp h".
//   * Every access is stamped with the warp's current epoch (Rec.clock).
//   * A barrier release makes all warps of the SM wait for each other, so each
//     one's clock becomes the max of all of them (apply_release), and each
//     starts a new epoch.
//   * An atomic on a word passes knowledge through that word: it first takes
//     everything earlier atomics put into the word's clock (acquire), then
//     puts its own clock in (release). That is how a flag set with an atomic
//     orders the data written before it (message passing, D26).
// An earlier access by warp h with epoch c is ordered before the current
// access by warp g exactly when c <= vc[g][h] (see ordered()). If not: race.
//
// For each word, the checker remembers only the last write and the last read
// of each warp (the Shadow), which is enough to catch every race between a
// new access and earlier ones.
#include "checker.h"

#include <algorithm>
#include <cstdio>

namespace nexus {

namespace {

// Address formatting for messages.
std::string hex(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", v);
  return buf;
}

// "global" or "shared(sm N)" for messages.
std::string space_name(uint32_t space) {
  return space == 0 ? "global" : "shared(sm " + std::to_string(space - 1) + ")";
}

} // namespace

const char* finding_name(Finding::Kind k) {
  switch (k) {
  case Finding::Kind::RACE:              return "race";
  case Finding::Kind::INTRA_WARP_WRITE:  return "intra-warp write";
  case Finding::Kind::UNINIT_READ:       return "uninitialized read";
  case Finding::Kind::REDUNDANT_BARRIER: return "redundant barrier";
  }
  return "?";
}

// Set the GPU shape: one vector clock per warp in the whole GPU.
void Checker::configure(uint32_t num_sms, uint32_t warps_per_sm) {
  sms_ = num_sms;
  warps_ = warps_per_sm;
  reset();
}

// Forget everything (called at every launch). Each warp starts in epoch 1 of
// its own clock and knows nothing about the others (all other entries 0).
void Checker::reset() {
  const uint32_t n = sms_ * warps_;
  vc_.assign(n, VC(n, 0));
  for (uint32_t g = 0; g < n; ++g) vc_[g][g] = 1;
  shadow_.clear();
  sync_.clear();
  bar_released_.clear();
  log_.clear();
  findings_.clear();
  hits_.clear();
  index_.clear();
  step_ = 0;
}

// "sm 0 warp 1 lane 0 pc 0x... (step 239)   file.c:9  line" for messages.
std::string Checker::where(uint32_t sm, uint32_t warp, uint32_t lane, uint32_t pc,
                           uint64_t step) const {
  std::string w = "sm " + std::to_string(sm) + " warp " + std::to_string(warp) + " lane " +
                  std::to_string(lane) + " pc " + hex(pc) + " (step " + std::to_string(step) + ")";
  if (src_ && !src_->at(pc).empty()) w += "   " + src_->at(pc);
  return w;
}

// Record a finding. The same bug fires many times (once per lane, per loop
// iteration); findings with the same kind and the same instruction(s) are
// merged into one entry whose `count` goes up. Only the first occurrence's
// message is kept. Returns the finding's index.
size_t Checker::report(Finding::Kind k, uint32_t pc_a, uint32_t pc_b, const std::string& text) {
  auto key = std::make_tuple(int(k), pc_a, pc_b);
  auto it = index_.find(key);
  if (it != index_.end()) {
    ++findings_[it->second].count;
    return it->second;
  }
  index_[key] = findings_.size();
  findings_.push_back({k, text, pc_a, pc_b, 1});
  return findings_.size() - 1;
}

// Number of distinct findings of one kind.
uint64_t Checker::count(Finding::Kind k) const {
  uint64_t n = 0;
  for (auto& f : findings_)
    if (f.kind == k) ++n;
  return n;
}

// Is the earlier access `prev` guaranteed to happen before anything warp
// `cur_gw` does now? Yes if the current warp's clock has caught up with the
// epoch in which `prev` happened.
bool Checker::ordered(const Rec& prev, uint32_t cur_gw) const {
  return prev.clock <= vc_[cur_gw][uint32_t(prev.gw)];
}

// Compare one remembered access with the current one, and report a race if
// they conflict. The early returns are the cases that are NOT races:
//   same warp (a warp's own instructions run in order), two reads, two
//   atomics (each atomic is indivisible), or ordered by a barrier/atomic.
void Checker::check_pair(const Rec& prev, const MemAccess& cur, uint32_t cur_gw,
                         bool prev_is_write, bool cur_is_write) {
  if (prev.gw < 0 || uint32_t(prev.gw) == cur_gw) return;   // same warp: program order
  if (!prev_is_write && !cur_is_write) return;              // two reads never conflict
  const bool cur_atomic = cur.kind == MemAccess::Kind::ATOMIC;
  if (prev.atomic && cur_atomic) return;                    // two atomics never race
  if (ordered(prev, cur_gw)) return;
  const char* what = prev_is_write ? (cur_is_write ? "write-write" : "write-read")
                                   : "read-write";
  uint32_t pw = uint32_t(prev.gw) % warps_;
  size_t f = report(Finding::Kind::RACE, prev.pc, cur.pc,
         std::string("race (") + what + ") on " + space_name(cur.space) + " " +
         hex(cur.addr & ~3u) + ", not ordered by a barrier or an atomic:\n" +
         "    first: " + where(prev.sm, pw, prev.lane, prev.pc, prev.step) +
         (prev.atomic ? "  [atomic]" : "") + "\n" +
         "    then:  " + where(cur.sm, cur.warp, cur.lane, cur.pc, step_) +
         (cur_atomic ? "  [atomic]" : ""));
  hit({f, step_, prev.step, cur.space, cur.addr & ~3u, cur.sm, cur.warp, cur.lane,
       int32_t(prev.sm), int32_t(pw), int32_t(prev.lane)});
}

// Entry point for every lane's access. The event is also logged, so finish()
// can replay the whole run through a fresh checker later.
void Checker::on_access(const MemAccess& a) {
  if (!enabled_) return;
  log_.push_back({false, a, step_});
  analyze(a);
}

// The race check for one access `a` by global warp g on one word (`key`
// combines the memory space and the word address).
void Checker::analyze(const MemAccess& a) {
  const uint32_t g = gw(a.sm, a.warp);
  const uint64_t key = (uint64_t(a.space) << 32) | (a.addr & ~3u);
  const bool is_write = a.kind != MemAccess::Kind::READ;
  const bool is_atomic = a.kind == MemAccess::Kind::ATOMIC;

  // Acquire: an atomic sees everything released into this word before it.
  if (is_atomic) {
    auto it = sync_.find(key);
    if (it != sync_.end())
      for (size_t i = 0; i < it->second.size(); ++i)
        vc_[g][i] = std::max(vc_[g][i], it->second[i]);
  }

  // Check against the word's history: every access conflicts with the last
  // write; a write also conflicts with the last read of every warp.
  Shadow& sh = shadow_[key];
  if (sh.reads.empty()) sh.reads.resize(vc_.size());

  check_pair(sh.write, a, g, true, is_write);
  if (is_write)
    for (auto& r : sh.reads) check_pair(r, a, g, false, true);

  // Remember this access. A write replaces the history (later accesses only
  // need to be checked against it); a read is kept per warp.
  Rec cur;
  cur.gw = int32_t(g);
  cur.clock = vc_[g][g];
  cur.sm = a.sm;
  cur.lane = a.lane;
  cur.pc = a.pc;
  cur.step = step_;
  cur.atomic = is_atomic;
  if (is_write) {
    sh.write = cur;
    for (auto& r : sh.reads) r.gw = -1;   // later accesses are checked against this write
  } else {
    sh.reads[g] = cur;
  }

  // Release: later acquirers of this word are ordered after this warp's past.
  if (is_atomic) {
    VC& s = sync_[key];
    if (s.empty()) s.assign(vc_.size(), 0);
    for (size_t i = 0; i < s.size(); ++i) s[i] = std::max(s[i], vc_[g][i]);
    ++vc_[g][g];
  }
}

// The SM saw a read of bytes that were never written (D27).
void Checker::on_uninit_read(const MemAccess& a) {
  if (!enabled_) return;
  size_t f = report(Finding::Kind::UNINIT_READ, a.pc, 0,
         "uninitialized read of " + space_name(a.space) + " " + hex(a.addr) +
         " (nothing has written it):\n    " + where(a.sm, a.warp, a.lane, a.pc, step_));
  hit({f, step_, step_, a.space, a.addr & ~3u, a.sm, a.warp, a.lane, -1, -1, -1});
}

// The SM saw two or more lanes of one store instruction write the same word.
// Different values = only the highest lane's value survives (D10): almost
// always a bug (e.g. `total += x` in every lane). Same value = harmless but
// wasteful; still reported so the programmer knows.
void Checker::on_intra_warp_write(uint32_t sm, uint32_t warp, uint32_t pc, uint32_t space,
                                  uint32_t addr,
                                  const std::vector<uint32_t>& lanes, bool same_value) {
  if (!enabled_) return;
  std::string ls;
  for (size_t i = 0; i < lanes.size() && i < 4; ++i)
    ls += (i ? ", " : "") + std::to_string(lanes[i]);
  if (lanes.size() > 4) ls += ", ... (" + std::to_string(lanes.size()) + " lanes)";
  size_t f = report(Finding::Kind::INTRA_WARP_WRITE, pc, 0,
         "intra-warp write conflict at " + hex(addr & ~3u) + ": lanes " + ls +
         " store to the same word in one instruction" +
         (same_value ? " (same value)" : " (different values; highest lane wins, D10)") +
         ":\n    " + where(sm, warp, lanes[0], pc, step_));
  hit({f, step_, step_, space, addr & ~3u, sm, warp, lanes[0], int32_t(sm), int32_t(warp),
       int32_t(lanes.size() > 1 ? lanes[1] : lanes[0])});
}

// All warps of `sm` passed the barrier at `pc`. Log it (for finish()), order
// the warps (apply_release), and count releases per barrier.
void Checker::on_barrier_release(uint32_t sm, uint32_t pc) {
  if (!enabled_) return;
  MemAccess r{};
  r.sm = sm;
  r.pc = pc;
  log_.push_back({true, r, step_});
  apply_release(sm);
  ++bar_released_[pc];
}

// A barrier release: every warp of the SM now knows everything any of them
// knew (element-wise max of their clocks), then each starts a new epoch so
// that its next accesses count as "after the barrier".
void Checker::apply_release(uint32_t sm) {
  VC joined(vc_.size(), 0);
  for (uint32_t w = 0; w < warps_; ++w)
    for (size_t i = 0; i < joined.size(); ++i)
      joined[i] = std::max(joined[i], vc_[gw(sm, w)][i]);
  for (uint32_t w = 0; w < warps_; ++w) {
    vc_[gw(sm, w)] = joined;
    ++vc_[gw(sm, w)][gw(sm, w)];
  }
}

// The set of racing instruction pairs (pc_a, pc_b) found so far.
std::set<std::pair<uint32_t, uint32_t>> Checker::race_pairs() const {
  std::set<std::pair<uint32_t, uint32_t>> p;
  for (auto& f : findings_)
    if (f.kind == Finding::Kind::RACE) p.insert({f.pc_a, f.pc_b});
  return p;
}

// Redundant barriers (D26), checked after the run. For each barrier: replay
// the logged events through a fresh checker that IGNORES that barrier's
// releases. If no new racing pair appears, the barrier ordered nothing that
// needed ordering in this execution, so it is reported as redundant. (The
// corpus runner only trusts the verdict if it holds in every run, since
// another schedule might need the barrier.)
void Checker::finish() {
  if (!enabled_) return;
  const auto baseline = race_pairs();
  // Redundancy is only meaningful for an execution that is otherwise race-free:
  // in a racy one, removing a barrier cannot be judged against a clean baseline.
  if (!baseline.empty()) return;
  for (auto& [pc, n] : bar_released_) {
    // Same execution, same accesses, but this barrier orders nothing.
    Checker cf;
    cf.configure(sms_, warps_);
    for (auto& e : log_) {
      cf.step_ = e.step;
      if (e.release) { if (e.a.pc != pc) cf.apply_release(e.a.sm); }
      else cf.analyze(e.a);
    }
    bool needed = false;
    for (auto& p : cf.race_pairs()) needed |= !baseline.count(p);
    if (needed) continue;
    report(Finding::Kind::REDUNDANT_BARRIER, pc, 0,
           "redundant barrier: nx.bar at " + hex(pc) + (src_ ? src_->suffix(pc) : "") +
           " (released " + std::to_string(n) +
           " time(s)) can be removed without creating any race in this execution");
  }
}

} // namespace nexus

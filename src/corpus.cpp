// NEXUS GPU simulator - kernel corpus runner (D31)
//
// Every corpus kernel is a C program compiled by stock clang (kernels/), run
// here under many schedules. For each kernel this file holds the host side:
// the inputs, the expected bug label, and a CPU golden reference that computes
// the correct output sequentially. Each run gets two independent verdicts:
//   1. output vs. golden: did this particular interleaving compute the right thing?
//   2. NEXUS detectors: errors (faults, divergence, barrier misuse) and checker
//      findings (races, uninitialized reads, redundant barriers).
//
// How a check works (what `./nexus <kernel>` does):
//   for each kernel, for each GPU shape (e.g. 1 SM x 4 warps):
//     run it under ~25 schedules: round-robin, 20 random seeds, and one
//       delay schedule per warp                         (schedulers())
//     each run: fresh GPU, inputs, launch, run, collect errors, findings and
//       the output check                                (run_once())
//     replay the first interesting run from its recorded schedule, to show
//       the result is reproducible
//     write traces of a failing (and, if any, a passing) run for the viewer
//   then write the results table, the report and the viewer page.
//
// To add a kernel: write a setup function below (inputs + golden answer) and
// add one line to corpus().
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "source_map.h"

#include "gpu.h"

namespace nexus {

namespace {

// A kernel still running after this many warp instructions is reported as a
// hang (category "hang").
constexpr uint64_t MAX_STEPS = 2000000;

// What a setup function tells the runner about the output: where it is, and
// what it should contain.
struct Ctx {
  uint32_t out = 0;                  // address of the output buffer
  std::vector<uint32_t> golden;      // expected output words (empty = no output check)
};

// A setup function: allocates and fills the kernel's buffers on the GPU, fills
// in Ctx, and returns the kernel's arguments (they go into a0, a1, ...).
using Setup = std::function<std::vector<uint32_t>(Gpu&, Ctx&)>;

// One corpus entry: folder, kernel name, the bug it contains, the GPU shapes
// to try, and its setup function.
struct Case {
  std::string pattern, name, label;  // label: "none" for correct kernels
  std::vector<std::pair<uint32_t, uint32_t>> shapes;   // (SMs, warps per SM)
  Setup setup;
};

// Deterministic input data (no std::rand, so inputs are identical everywhere).
std::vector<uint32_t> lcg(uint32_t n, uint32_t seed, uint32_t mod) {
  std::vector<uint32_t> v(n);
  uint32_t x = seed;
  for (auto& e : v) { x = x * 1664525u + 1013904223u; e = (x >> 8) % mod; }
  return v;
}

// Total threads in the GPU, and threads per block (= per SM).
uint32_t threads(const Gpu& g) {
  return g.config().num_sms * g.config().warps_per_sm * g.config().threads_per_warp;
}
uint32_t block(const Gpu& g) { return g.config().warps_per_sm * g.config().threads_per_warp; }

// Allocate a buffer and copy `v` into it (host -> GPU). Returns its address.
uint32_t put(Gpu& g, const char* name, const std::vector<uint32_t>& v) {
  uint32_t a = g.alloc(name, uint32_t(v.size() * 4));
  g.global().write_words(a, v);
  return a;
}

// ---------------------------------------------------------------------------
// Host setup + CPU golden reference per pattern
// ---------------------------------------------------------------------------

// Each setup below: inputs from lcg(), the kernel's arguments, and the
// correct answer computed sequentially on the CPU.

// vecadd: C[i] = A[i] + B[i] for 4 elements per thread.
std::vector<uint32_t> setup_vecadd(Gpu& g, Ctx& c) {
  uint32_t n = 4 * threads(g);
  auto a = lcg(n, 1, 1000), b = lcg(n, 2, 1000);
  uint32_t A = put(g, "A", a), B = put(g, "B", b);
  c.out = g.alloc("C", n * 4);
  c.golden.resize(n);
  for (uint32_t i = 0; i < n; ++i) c.golden[i] = a[i] + b[i];
  return {A, B, c.out, n};
}

// reduce: the sum of all inputs, into out[0].
std::vector<uint32_t> setup_reduce(Gpu& g, Ctx& c) {
  uint32_t n = 8 * threads(g);
  auto in = lcg(n, 3, 100);
  uint32_t IN = put(g, "in", in);
  c.out = put(g, "out", {0});
  uint32_t sum = 0;
  for (uint32_t v : in) sum += v;
  c.golden = {sum};
  return {IN, c.out, n};
}

// hist: count how many inputs fall in each of 16 bins (value & 15).
std::vector<uint32_t> setup_hist(Gpu& g, Ctx& c) {
  uint32_t n = 8 * threads(g);
  auto data = lcg(n, 4, 1u << 20);
  uint32_t D = put(g, "data", data);
  c.out = put(g, "hist", std::vector<uint32_t>(16, 0));
  c.golden.assign(16, 0);
  for (uint32_t v : data) ++c.golden[v & 15];
  return {D, c.out, n};
}

// accum: one total per warp (sum of its 32 lanes' inputs), acc[global warp].
std::vector<uint32_t> setup_accum(Gpu& g, Ctx& c) {
  const uint32_t n = threads(g), lanes = g.config().threads_per_warp, slots = n / lanes;
  auto in = lcg(n, 9, 1000);
  uint32_t IN = put(g, "in", in);
  c.out = put(g, "acc", std::vector<uint32_t>(slots, 0));
  c.golden.assign(slots, 0);
  for (uint32_t t = 0; t < n; ++t) c.golden[t / lanes] += in[t];   // slot = global warp
  return {IN, c.out};
}

// stencil: 4 rounds of v[t] = left + self + right, within each block
// (wrapping around at the block's edges).
std::vector<uint32_t> setup_stencil(Gpu& g, Ctx& c) {
  const uint32_t rounds = 4, n = threads(g), B = block(g);
  auto in = lcg(n, 5, 50);
  uint32_t IN = put(g, "in", in);
  c.out = g.alloc("out", n * 4);
  c.golden.assign(n, 0);
  for (uint32_t b0 = 0; b0 < n; b0 += B) {
    std::vector<uint32_t> s(in.begin() + b0, in.begin() + b0 + B), v(B);
    for (uint32_t r = 0; r < rounds; ++r) {
      for (uint32_t t = 0; t < B; ++t) v[t] = s[(t + B - 1) % B] + s[t] + s[(t + 1) % B];
      s = v;
    }
    std::copy(s.begin(), s.end(), c.golden.begin() + b0);
  }
  return {IN, c.out, rounds};
}

// matmul: C = A x B for 16 x 16 matrices.
std::vector<uint32_t> setup_matmul(Gpu& g, Ctx& c) {
  const uint32_t N = 16;
  auto a = lcg(N * N, 6, 10), b = lcg(N * N, 7, 10);
  uint32_t A = put(g, "A", a), B = put(g, "B", b);
  c.out = g.alloc("C", N * N * 4);
  c.golden.assign(N * N, 0);
  for (uint32_t i = 0; i < N; ++i)
    for (uint32_t j = 0; j < N; ++j)
      for (uint32_t k = 0; k < N; ++k) c.golden[i * N + j] += a[i * N + k] * b[k * N + j];
  return {A, B, c.out, N};
}

// exchange: every warp writes its values to shared memory, then reads the
// NEXT warp's values (needs a barrier in between). No inputs.
std::vector<uint32_t> setup_exchange(Gpu& g, Ctx& c) {
  const auto& k = g.config();
  uint32_t n = threads(g);
  c.out = g.alloc("out", n * 4);
  for (uint32_t sm = 0; sm < k.num_sms; ++sm)
    for (uint32_t w = 0; w < k.warps_per_sm; ++w)
      for (uint32_t t = 0; t < k.threads_per_warp; ++t)
        c.golden.push_back((sm * k.warps_per_sm + (w + 1) % k.warps_per_sm) * k.threads_per_warp +
                           t + 1000);
  return {c.out};
}

// msgpass: SM 0 writes data then sets a flag; SM 1 waits for the flag and
// copies the data. Correct only if the flag is set after the data.
std::vector<uint32_t> setup_msgpass(Gpu& g, Ctx& c) {
  uint32_t B = block(g);
  uint32_t DATA = g.alloc("data", B * 4);
  uint32_t FLAG = put(g, "flag", {0});
  c.out = g.alloc("out", B * 4);
  for (uint32_t t = 0; t < B; ++t) c.golden.push_back(t * 3 + 1);
  return {DATA, FLAG, c.out};
}

// The two simt kernels stop with a divergence error, so there is no golden.
std::vector<uint32_t> setup_lanebranch(Gpu& g, Ctx&) {
  return {put(g, "out", std::vector<uint32_t>(threads(g), 0))};
}

std::vector<uint32_t> setup_spinlock(Gpu& g, Ctx&) {
  return {put(g, "lock", {0}), put(g, "counter", {0})};
}

// The corpus: one line per kernel. Columns: folder, kernel (file name without
// .c), planted bug ("none" = correct), GPU shapes as {SMs, warps per SM},
// setup function.
std::vector<Case> corpus() {
  const std::vector<std::pair<uint32_t, uint32_t>> std2 = {{1, 4}, {2, 2}};
  return {
    {"map",      "vecadd-no",              "none",               std2, setup_vecadd},
    {"map",      "vecadd-oob-yes",         "oob",                std2, setup_vecadd},
    {"reduce",   "sum-no",                 "none",               std2, setup_reduce},
    {"reduce",   "sum-nobar-yes",          "race",               std2, setup_reduce},
    {"reduce",   "sum-extrabar-yes",       "redundant_barrier",  std2, setup_reduce},
    {"hist",     "hist-atomic-no",         "none",               std2, setup_hist},
    {"hist",     "hist-rmw-yes",           "race",               std2, setup_hist},
    {"accum",    "accum-no",               "none",               {{1, 1}, {1, 4}, {2, 2}}, setup_accum},
    {"accum",    "accum-yes",              "intra_warp_write",   {{1, 1}, {1, 4}, {2, 2}}, setup_accum},
    {"stencil",  "stencil-no",             "none",               std2, setup_stencil},
    {"stencil",  "stencil-nobar2-yes",     "race",               std2, setup_stencil},
    {"matmul",   "matmul-no",              "none",               std2, setup_matmul},
    {"matmul",   "matmul-noloadbar-yes",   "race",               std2, setup_matmul},
    {"exchange", "exchange-no",            "none",               std2, setup_exchange},
    {"exchange", "exchange-divbar-yes",    "barrier_divergence", std2, setup_exchange},
    {"exchange", "exchange-exit-yes",      "barrier_deadlock",   std2, setup_exchange},
    {"exchange", "exchange-uninit-yes",    "uninit_read",        std2, setup_exchange},
    {"msgpass",  "msgpass-no",             "none",               {{2, 2}, {2, 4}}, setup_msgpass},
    {"msgpass",  "msgpass-flagfirst-yes",  "race",               {{2, 2}, {2, 4}}, setup_msgpass},
    {"simt",     "lanebranch-yes",         "divergence",         {{1, 1}, {1, 4}}, setup_lanebranch},
    {"simt",     "spinlock-yes",           "divergence",         {{1, 1}, {1, 4}}, setup_spinlock},
  };
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

// The result of one run of one kernel under one schedule.
struct Run {
  std::string sched;
  std::set<std::string> cats;        // detector categories observed
  int out_ok = -1;                   // 1 correct, 0 wrong, -1 not checked (error / no golden)
  std::string first_msg;             // first error or finding text
  Schedule schedule;
  std::set<uint32_t> redundant;      // barrier PCs reported redundant in this run
};

// Short category names, used in the results table and as bug labels.
std::string error_category(const SimtError& e) {
  switch (e.kind()) {
  case SimtError::Kind::MEMORY_FAULT: return "oob";
  case SimtError::Kind::DIVERGENCE:   return "divergence";
  case SimtError::Kind::LIMIT:        return "hang";
  case SimtError::Kind::ILLEGAL_INSTRUCTION: return "illegal";
  case SimtError::Kind::BARRIER: {
    auto rule = static_cast<const BarrierError&>(e).rule();
    return rule == BarrierError::Rule::DIVERGENCE ? "barrier_divergence"
         : rule == BarrierError::Rule::DEADLOCK   ? "barrier_deadlock" : "barrier_partial";
  }
  default: return "error";
  }
}

std::string finding_category(Finding::Kind k) {
  switch (k) {
  case Finding::Kind::RACE:              return "race";
  case Finding::Kind::INTRA_WARP_WRITE:  return "intra_warp_write";
  case Finding::Kind::UNINIT_READ:       return "uninit_read";
  case Finding::Kind::REDUNDANT_BARRIER: return "redundant_barrier";
  }
  return "?";
}

// One run: a fresh GPU of the given shape, the kernel's binary and line table,
// its inputs, the given scheduler; run to the end; then collect
//   - the error that stopped it, if any (SimtError / ScheduleError),
//   - every checker finding,
//   - whether the output matched the CPU golden answer,
//   - the schedule that was actually issued (so it can be replayed).
// When trace_path is set the run is recorded and written there for the viewer (D33).
Run run_once(const Case& k, const std::string& bin, uint32_t sms, uint32_t warps,
             std::unique_ptr<Scheduler> sched, const std::string& trace_path = "",
             const std::string& trace_label = "", const std::string& sched_name = "") {
  GpuConfig cfg;
  cfg.num_sms = sms;
  cfg.warps_per_sm = warps;
  Gpu g(cfg);
  g.imem().load_binary(bin);
  g.load_source(bin.substr(0, bin.size() - 4) + ".lines");   // pc -> line of C (D32)
  Ctx c;
  auto args = k.setup(g, c);
  Run r;
  r.sched = sched->name();
  g.set_scheduler(std::move(sched));
  if (!trace_path.empty()) g.start_trace();
  g.launch(cfg.imem_base, args);
  bool errored = false;
  Tracer::Outcome out;
  try {
    g.run(MAX_STEPS);
  } catch (const SimtError& e) {
    r.cats.insert(error_category(e));
    r.first_msg = e.what();
    errored = true;
    out.error_kind = error_category(e);
  } catch (const ScheduleError& e) {
    r.cats.insert("schedule_error");
    r.first_msg = e.what();
    errored = true;
    out.error_kind = "schedule_error";
  }
  for (auto& f : g.checker().findings()) {
    if (f.kind == Finding::Kind::REDUNDANT_BARRIER) { r.redundant.insert(f.pc_a); continue; }
    r.cats.insert(finding_category(f.kind));
    if (r.first_msg.empty()) r.first_msg = f.text;
  }
  if (!errored && !c.golden.empty())
    r.out_ok = g.global().read_words(c.out, uint32_t(c.golden.size())) == c.golden ? 1 : 0;
  r.schedule = g.schedule();
  if (!trace_path.empty()) {
    out.kernel = k.pattern + "/" + k.name;
    out.label = trace_label;
    out.scheduler = sched_name.empty() ? r.sched : sched_name;
    out.finished = !errored;
    if (errored) out.error = r.first_msg;
    out.output = r.out_ok == 1 ? "correct" : r.out_ok == 0 ? "wrong" : "unchecked";
    out.out_addr = c.out;
    out.expected = c.golden;
    if (!errored && !c.golden.empty())
      out.got = g.global().read_words(c.out, uint32_t(c.golden.size()));
    std::ofstream f(trace_path);
    g.tracer()->write_json(f, out);
  }
  return r;
}

// The schedules every kernel is tried under: round-robin, `seeds` random
// seeds, and for each warp a delay schedule that holds it back for the first
// 300 steps (D28).
std::vector<std::unique_ptr<Scheduler>> schedulers(uint32_t sms, uint32_t warps, uint32_t seeds) {
  std::vector<std::unique_ptr<Scheduler>> v;
  v.push_back(std::make_unique<RoundRobinScheduler>());
  for (uint32_t s = 1; s <= seeds; ++s) v.push_back(std::make_unique<RandomScheduler>(s));
  for (uint32_t sm = 0; sm < sms; ++sm)
    for (uint32_t w = 0; w < warps; ++w)
      v.push_back(std::make_unique<DelayScheduler>(WarpSlot{sm, w}, 0, 300));
  return v;
}

// Text helpers for the markdown report.
std::string indent(const std::string& s) {
  std::string out;
  for (char ch : s) { out += ch; if (ch == '\n') out += "    "; }
  return out;
}

std::string md_escape(std::string s) {
  for (auto& ch : s) if (ch == '|') ch = '/';
  return s;
}

} // namespace

// only: empty = every kernel; else a pattern ("matmul") or a kernel ("matmul-no").
// viewer: the viewer page; when found, out_dir/viewer.html is written with every
// trace of this run embedded (D34).
int run_corpus(const std::string& bin_dir, const std::string& out_dir, uint32_t seeds,
               const std::string& only, const std::string& viewer) {
  auto selected = [&](const Case& k) { return only.empty() || k.pattern == only || k.name == only; };
  {
    bool any = false;
    for (const Case& k : corpus()) any |= selected(k);
    if (!any) {
      std::printf("no kernel or folder called \"%s\". Kernels:\n", only.c_str());
      std::string pat;
      for (const Case& k : corpus()) {
        if (k.pattern != pat) {
          std::printf("%s  %-9s", pat.empty() ? "" : "\n", k.pattern.c_str());
          pat = k.pattern;
        } else {
          std::printf(" ");
        }
        std::printf("%s", k.name.c_str());
      }
      std::printf("\n");
      return 2;
    }
  }
  // Output folders and the header of the results table.
  std::filesystem::create_directories(out_dir + "/schedules");
  std::filesystem::create_directories(out_dir + "/golden");
  std::filesystem::create_directories(out_dir + "/traces");
  struct TraceEntry { std::string kernel, label, config, role, sched, file; };
  std::vector<TraceEntry> trace_index;
  int trace_mismatch = 0;

  std::ostringstream md, csv, detail;
  md << "# NEXUS kernel corpus results\n\n"
     << "Each kernel runs on every configuration under round-robin, " << seeds
     << " seeded random schedules, and one delay schedule per warp (that warp held back for "
        "the first 300 steps). **Detected** = runs in which a NEXUS detector reported the "
        "kernel's labelled bug. **Wrong output** = runs that finished but disagreed with the "
        "CPU golden reference. **Replay** = the first detecting (or wrong-output) run, replayed "
        "from its recorded schedule, gives the same verdicts.\n\n"
     << "| Kernel | Label | Config | Runs | Detected | Wrong output | Other categories | Replay |\n"
     << "|---|---|---|---|---|---|---|---|\n";
  csv << "pattern,kernel,label,config,runs,detected,wrong_output,other_categories,replay,first_detection\n";

  int buggy = 0, buggy_caught = 0, clean = 0, clean_alarms = 0, rows = 0, rows_ok = 0;
  for (const Case& k : corpus()) {
    if (!selected(k)) continue;
    std::string kernel_msg;              // first finding of this kernel, shown when checking a few
    const std::string bin = bin_dir + "/" + k.pattern + "/" + k.name + ".bin";
    bool caught_any = false, alarm_any = false;
    bool golden_written = false;
    // For each GPU shape: run every schedule, then summarise.
    for (auto [sms, warps] : k.shapes) {
      std::vector<Run> runs;
      for (auto& s : schedulers(sms, warps, seeds))
        runs.push_back(run_once(k, bin, sms, warps, std::move(s)));

      // A barrier is redundant only if it was unnecessary in every run: one run
      // in which removing it creates a race proves it is needed (D26).
      std::set<uint32_t> always_redundant = runs.front().redundant;
      for (auto& r : runs) {
        std::set<uint32_t> keep;
        for (uint32_t pc : always_redundant) if (r.redundant.count(pc)) keep.insert(pc);
        always_redundant = keep;
      }
      if (!always_redundant.empty())
        for (auto& r : runs) {
          r.cats.insert("redundant_barrier");
          if (r.first_msg.empty()) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "redundant barrier: nx.bar at 0x%08x can be removed "
                          "without creating a race in any of the %zu runs", *always_redundant.begin(),
                          runs.size());
            SourceMap src;                        // name the line of C too (D32)
            src.load(bin.substr(0, bin.size() - 4) + ".lines");
            r.first_msg = buf + src.suffix(*always_redundant.begin());
          }
        }

      // Count, over all runs: how often the planted bug was reported
      // (detected), how often the output was wrong, what else was reported,
      // and remember the first run that showed the bug.
      uint32_t detected = 0, wrong = 0, checked = 0;
      std::set<std::string> other;
      const Run* first = nullptr;
      for (auto& r : runs) {
        bool hit = k.label != "none" && r.cats.count(k.label);
        detected += hit;
        if (r.out_ok >= 0) { ++checked; wrong += r.out_ok == 0; }
        for (auto& c : r.cats) if (c != k.label) other.insert(c);
        if (!first && (hit || r.out_ok == 0)) first = &r;
      }

      // Replay the first interesting run from its recorded schedule.
      std::string replay = "-";
      if (first) {
        char fname[256];
        std::snprintf(fname, sizeof(fname), "%s/schedules/%s_%s_%ux%u.txt", out_dir.c_str(),
                      k.pattern.c_str(), k.name.c_str(), sms, warps);
        std::ofstream(fname) << "# " << first->sched << "\n" << schedule_to_string(first->schedule) << "\n";
        Run again = run_once(k, bin, sms, warps, std::make_unique<ReplayScheduler>(first->schedule));
        auto per_run = first->cats;
        if (!always_redundant.empty()) {
          per_run.erase("redundant_barrier");
          bool same_red = again.redundant == first->redundant;
          replay = (again.cats == per_run && again.out_ok == first->out_ok && same_red) ? "yes" : "NO";
        } else {
          replay = (again.cats == per_run && again.out_ok == first->out_ok) ? "yes" : "NO";
        }
        detail << "### " << k.name << " (" << sms << "x" << warps << ")\n\n"
               << "First found by `" << first->sched << "` (schedule saved as `"
               << std::string(fname).substr(out_dir.size() + 1) << "`):\n\n"
               << "    " << indent(first->first_msg.empty() ? "wrong output only" : first->first_msg)
               << "\n\n";
      }

      // Traces for the viewer (D33), replayed from recorded schedules. For a
      // buggy kernel: one failing run (wrong output or error; otherwise the
      // first detecting run) and, when one exists, a run whose output was
      // correct - the side-by-side that shows a bug the output did not.
      {
        const Run* fail = nullptr;
        const Run* pass = nullptr;
        for (auto& r : runs) if (!fail && (r.out_ok == 0 || (r.out_ok < 0 && !r.cats.empty()))) fail = &r;
        const bool truly_failed = fail != nullptr;
        if (!fail) fail = first;
        if (truly_failed)
          for (auto& r : runs) if (!pass && r.out_ok == 1) pass = &r;
        char base[256];
        std::snprintf(base, sizeof(base), "%s/traces/%s_%s_%ux%u", out_dir.c_str(),
                      k.pattern.c_str(), k.name.c_str(), sms, warps);
        auto trace = [&](const Run* r, const char* label) {
          Run t = run_once(k, bin, sms, warps, std::make_unique<ReplayScheduler>(r->schedule),
                           std::string(base) + "_" + label + ".json", label, r->sched);
          // A traced replay must reach the same verdicts as the run it records (D33).
          // (redundant_barrier is added across runs afterwards, so compare it separately.)
          auto want = r->cats;
          want.erase("redundant_barrier");
          if (t.cats != want || t.out_ok != r->out_ok || t.schedule != r->schedule ||
              t.redundant != r->redundant)
            ++trace_mismatch;
          trace_index.push_back({k.pattern + "/" + k.name, k.label, std::to_string(sms) + "x" +
                                 std::to_string(warps), label, r->sched,
                                 std::string(base).substr(out_dir.size() + 8) + "_" + label + ".json"});
        };
        if (k.label == "none") trace(&runs.front(), "run");
        else {
          if (fail) trace(fail, truly_failed ? "fail" : "detected");
          if (pass) trace(pass, "pass");
        }
      }

      // (Also: save the golden answer once per kernel, for reference.)
      // Golden output for inspection.
      if (!golden_written) {
        GpuConfig cfg; cfg.num_sms = sms; cfg.warps_per_sm = warps;
        Gpu g(cfg); Ctx c; k.setup(g, c);
        std::ofstream gf(out_dir + "/golden/" + k.pattern + "_" + k.name + ".txt");
        gf << "# CPU golden reference, config " << sms << "x" << warps << ", " << c.golden.size()
           << " words\n";
        for (size_t i = 0; i < c.golden.size(); ++i) gf << c.golden[i] << (i % 8 == 7 ? "\n" : " ");
        gf << "\n";
        golden_written = true;
      }

      std::string other_s;
      for (auto& o : other) other_s += (other_s.empty() ? "" : ", ") + o;
      const bool is_clean = k.label == "none";
      if (is_clean && !other.empty()) alarm_any = true;
      if (!is_clean && detected) caught_any = true;
      const bool row_ok = is_clean ? (other.empty() && wrong == 0) : detected > 0;
      ++rows; rows_ok += row_ok;

      char cfgs[16];
      std::snprintf(cfgs, sizeof(cfgs), "%ux%u", sms, warps);
      md << "| `" << k.pattern << "/" << k.name << "` | " << k.label << " | " << cfgs << " | "
         << runs.size() << " | " << (is_clean ? std::string("-") : std::to_string(detected) + "/" +
                                     std::to_string(runs.size()))
         << " | " << (checked ? std::to_string(wrong) + "/" + std::to_string(checked) : "-")
         << " | " << (other_s.empty() ? "-" : md_escape(other_s)) << " | " << replay << " |\n";
      csv << k.pattern << "," << k.name << "," << k.label << "," << cfgs << "," << runs.size()
          << "," << detected << "," << wrong << ",\"" << other_s << "\"," << replay << ",\""
          << (first ? first->sched : "") << "\"\n";
      char line[256];
      if (is_clean)
        std::snprintf(line, sizeof(line), "clean: %s", row_ok ? "no findings, right output in every run"
                                                              : "PROBLEMS REPORTED (see the report)");
      else
        std::snprintf(line, sizeof(line), checked ? "%s caught in %u/%zu runs, wrong output in %u/%u"
                                                  : "%s caught in %u/%zu runs (the kernel stops)",
                      k.label.c_str(), detected, runs.size(), wrong, checked);
      std::printf("  %-24s %-4s  %s%s\n", k.name.c_str(), cfgs, line, row_ok ? "" : "   <-- UNEXPECTED");
      if (kernel_msg.empty() && first && !first->first_msg.empty()) kernel_msg = first->first_msg;
    }
    if (!only.empty() && !kernel_msg.empty())
      std::printf("      %s\n", indent(indent(kernel_msg)).c_str());
    if (k.label == "none") { ++clean; clean_alarms += alarm_any; }
    else { ++buggy; buggy_caught += caught_any; }
  }

  md << "\n**Summary.** Buggy kernels detected: " << buggy_caught << "/" << buggy
     << ". Clean kernels with any false alarm: " << clean_alarms << "/" << clean << ".\n\n"
     << "## First detection per kernel\n\n" << detail.str();
  std::ofstream(out_dir + "/corpus_results.md") << md.str();
  std::ofstream(out_dir + "/corpus_results.csv") << csv.str();
  {  // index of traces, for the viewer's kernel picker (D33)
    std::ofstream ix(out_dir + "/traces/index.json");
    auto q = [](const std::string& s) { return "\"" + s + "\""; };
    ix << "[\n";
    for (size_t i = 0; i < trace_index.size(); ++i) {
      const auto& t = trace_index[i];
      ix << "  {\"kernel\": " << q(t.kernel) << ", \"bug\": " << q(t.label) << ", \"config\": "
         << q(t.config) << ", \"role\": " << q(t.role) << ", \"scheduler\": " << q(t.sched)
         << ", \"file\": " << q(t.file) << "}" << (i + 1 < trace_index.size() ? ",\n" : "\n");
    }
    ix << "]\n";
  }
  // The viewer page with this run's traces embedded: failing runs first, so it
  // opens on a bug next to its passing partner (D34).
  std::string page;
  if (std::ifstream vf{viewer}) { std::ostringstream ss; ss << vf.rdbuf(); page = ss.str(); }
  const std::string slot = "<script id=\"embedded-traces\" type=\"application/json\">[]</script>";
  const size_t at = page.find(slot);
  if (at != std::string::npos) {
    std::string blob = "[";
    int n = 0;
    for (const char* role : {"fail", "detected", "pass", "run"})
      for (auto& t : trace_index) {
        if (t.role != role) continue;
        std::ifstream tf(out_dir + "/traces/" + t.file);
        std::ostringstream ts; ts << tf.rdbuf();
        std::string js = ts.str();
        for (size_t p = 0; (p = js.find("</", p)) != std::string::npos; p += 3) js.replace(p, 2, "<\\/");
        blob += (n++ ? "," : "") + js;
      }
    blob += "]";
    page.replace(at, slot.size(), "<script id=\"embedded-traces\" type=\"application/json\">" + blob + "</script>");
    std::ofstream(out_dir + "/viewer.html") << page;
  }

  std::printf("\n%s:", only.empty() ? "corpus" : only.c_str());
  if (buggy) std::printf(" %d/%d planted bugs caught%s", buggy_caught, buggy, clean ? "," : "");
  if (clean) std::printf(" %d/%d clean kernels with false alarms", clean_alarms, clean);
  if (trace_mismatch) std::printf("   (%d traced replays DIFFER from their run)", trace_mismatch);
  std::printf("\nreport: %s/corpus_results.md\n", out_dir.c_str());
  if (at != std::string::npos) std::printf("viewer: %s/viewer.html\n", out_dir.c_str());
  return (buggy_caught == buggy && clean_alarms == 0 && trace_mismatch == 0) ? 0 : 1;
}

} // namespace nexus

// NEXUS GPU simulator - register file demo (run with: nexus --regfile)
// Demo stimulus for the register file (RegFile).
#include <cstdio>
#include <vector>
#include "reg_file.h"

using nexus::RegFile;

static void print_vec(const char* label, const std::vector<uint32_t>& v) {
  std::printf("%s [", label);
  for (size_t i = 0; i < v.size(); ++i)
    std::printf("%s%u", i ? ", " : "", v[i]);
  std::printf("]\n");
}

int run_regfile_demo() {

  const uint32_t NUM_WARPS = 4, NUM_THREADS = 4;
  RegFile rf(NUM_WARPS, NUM_THREADS);   // 2 read ports, 1 write port

  // ------------------------------------------------------------------
  // Part 1: functional access (no ports, no cycles)
  // ------------------------------------------------------------------
  std::printf("=== Part 1: functional access ===\n");

  // x1 = warp*10 + thread_id, x2 = 100, for every thread of every warp
  for (uint32_t w = 0; w < NUM_WARPS; ++w) {
    for (uint32_t t = 0; t < NUM_THREADS; ++t) {
      rf.write(w, t, 1, w * 10 + t);
      rf.write(w, t, 2, 100);
    }
  }
  print_vec("warp 2, x1:", rf.read_warp(2, 1));

  // x0 is hardwired to zero
  rf.write(0, 0, 0, 0xDEADBEEF);
  std::printf("write 0xDEADBEEF to x0 -> reads back %u\n", rf.read(0, 0, 0));

  // masked warp write: only threads 0 and 2 (mask 0b0101) are active
  rf.write_warp(1, 7, {11, 22, 33, 44}, 0b0101);
  print_vec("warp 1, x7 after masked write (mask 0b0101):", rf.read_warp(1, 7));

  // ------------------------------------------------------------------
  // Part 2: timed access with port limits
  // All 4 warps want to run "add x3, x1, x2" at the same time.
  // Each add needs 2 reads + 1 write, so the 2R/1W register file can only
  // serve one warp per cycle; the others stall and retry.
  // ------------------------------------------------------------------
  std::printf("\n=== Part 2: 4 warps issue add x3, x1, x2 (2 read / 1 write ports) ===\n");

  struct WarpOp {
    uint32_t step = 0;                   // 0: read rs1, 1: read rs2, 2: write rd, 3: done
    std::vector<uint32_t> a, b;
  };
  std::vector<WarpOp> ops(NUM_WARPS);

  auto all_done = [&] {
    for (auto& op : ops) if (op.step < 3) return false;
    return true;
  };

  uint32_t cycle = 0;
  while (!all_done()) {
    std::printf("cycle %u:", cycle);
    for (uint32_t w = 0; w < NUM_WARPS; ++w) {
      WarpOp& op = ops[w];
      if (op.step == 0 && rf.port_read(w, 1, op.a)) op.step = 1;
      if (op.step == 1 && rf.port_read(w, 2, op.b)) op.step = 2;
      if (op.step == 2) {
        std::vector<uint32_t> sum(NUM_THREADS);
        for (uint32_t t = 0; t < NUM_THREADS; ++t) sum[t] = op.a[t] + op.b[t];
        if (rf.port_write(w, 3, sum, 0xF)) {
          op.step = 3;
          std::printf(" warp%u done", w);
        }
      }
      if (op.step < 3) std::printf(" warp%u stalled", w);
    }
    std::printf("\n");
    rf.tick();
    ++cycle;
  }

  std::printf("\nresults (x3 = x1 + x2):\n");
  for (uint32_t w = 0; w < NUM_WARPS; ++w) {
    char label[32];
    std::snprintf(label, sizeof(label), "  warp %u, x3:", w);
    print_vec(label, rf.read_warp(w, 3));
  }

  std::printf("\n");
  rf.print_stats();
  std::printf("\n");
  rf.dump(2);
  return 0;
}

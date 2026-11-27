// Compiled by stock clang for RV32IMA; nx.bar is emitted with .insn (D22).
#define NX_BAR() __asm__ volatile(".insn r 0x7B, 0, 0, x0, x0, x0" ::: "memory")
#define CSR(n) ({ unsigned v_; __asm__ volatile("csrr %0, " #n : "=r"(v_)); v_; })

void kernel(void) {
  volatile unsigned *counter = (unsigned *)0x10000000;   // global
  unsigned *out    = (unsigned *)0x10000100;             // global, one word per thread
  unsigned *shared = (unsigned *)0x20000000;             // this SM's shared memory
  unsigned lane = CSR(0xCC0), warp = CSR(0xCC1), sm = CSR(0xCC2);
  unsigned lanes = CSR(0xFC0), warps = CSR(0xFC1);
  unsigned gid = (sm * warps + warp) * lanes + lane;

  __atomic_fetch_add(counter, 1, __ATOMIC_RELAXED);      // -> amoadd.w
  shared[warp * lanes + lane] = gid;
  NX_BAR();                                              // every warp of this SM has written
  out[gid] = shared[((warp + 1) % warps) * lanes + lane];
}

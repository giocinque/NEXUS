/* NEXUS kernels: code only, at the instruction-memory base (D4, D8). */
ENTRY(kernel)
SECTIONS {
  . = 0x80000000;
  .text : { *(.text.entry) *(.text .text.*) }
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) }
}

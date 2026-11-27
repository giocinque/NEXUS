#!/bin/sh
# Builds every corpus kernel with stock clang/LLVM for RV32IMA (D13, D30).
# Output: build/<pattern>/<name>.bin (raw code at 0x80000000), .dis listings, and
# .lines tables (pc, file:line, source text) that NEXUS uses to point every
# report at a line of C (D32). Debug info (-g) does not change the generated code.
# Kernels may not use static data: NEXUS loads code only into instruction
# memory (D4), so any non-.text section is reported as an error.
set -e
cd "$(dirname "$0")"
CFLAGS="--target=riscv32 -march=rv32ima -mabi=ilp32 -O2 -ffreestanding -nostdlib \
        -fno-builtin -fno-jump-tables -Iinclude -Wall -g"
status=0
for src in corpus/*/*.c; do
  name=$(basename "$src" .c); pat=$(basename "$(dirname "$src")")
  out=build/$pat; mkdir -p "$out"
  clang $CFLAGS -c "$src" -o "$out/$name.o"
  ld.lld -T kernel.ld "$out/$name.o" -o "$out/$name.elf"
  # sections that occupy memory (flag A) other than .text
  extra=$(llvm-readelf -S -W "$out/$name.elf" | awk '/^ *\[ *[0-9]+\]/ { sub(/^ *\[ *[0-9]+\] */, ""); if ($7 ~ /A/ && $1 != ".text" && $5 != "000000") print $1 }')
  if [ -n "$extra" ]; then echo "ERROR $src: uses static data ($extra)"; status=1; continue; fi
  llvm-objcopy -O binary "$out/$name.elf" "$out/$name.bin"
  llvm-objdump -d --mattr=+m,+a "$out/$name.elf" > "$out/$name.dis"
  # pc -> file:line -> source text, one line per instruction
  grep -oE '^ *8[0-9a-f]+:' "$out/$name.dis" | tr -d ' :' | sed 's/^/0x/' |
    llvm-addr2line -e "$out/$name.elf" -a | paste - - |
    awk '
      # addr2line prints "<pc>\t<path>:<line>"; keep only rows with a real line and
      # attach the trimmed text of that line, read from whichever file it names.
      function text_of(path, ln,   l, i) {
        if (!(path in loaded)) { loaded[path] = 1; i = 0
          while ((getline l < path) > 0) { i++; gsub(/^[ \t]+|[ \t]+$/, "", l); T[path, i] = l } }
        return ((path, ln) in T) ? T[path, ln] : ""
      }
      { n = split($2, loc, ":"); ln = loc[n] + 0; path = substr($2, 1, length($2) - length(loc[n]) - 1)
        if (ln == 0 || path == "??") next
        m = split(path, parts, "/")
        printf "%s\t%s:%d\t%s\n", $1, parts[m], ln, text_of(path, ln) }' > "$out/$name.lines"
  rm -f "$out/$name.o" "$out/$name.elf"
  echo "built $pat/$name ($(wc -c < "$out/$name.bin") bytes)"
done
exit $status

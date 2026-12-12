#!/usr/bin/env bash
# Count guest instructions for the production MEAN kernel on four 512-byte
# rows. Pass the repo whose kernel to measure (e.g. a baseline worktree).
set -eu
root=$(realpath "${1:-.}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/entry.S" <<'ASM'
.section .text.start
.globl _start
_start:
    la a0, input
    la a1, dims
    la a2, output
    call mean
    li a7, 93
    ecall
.section .data
.balign 4
dims: .word 4, 512
input: .fill 512,4,0x80007f01
output: .space 4
ASM
cat > "$tmp/mean.cc" <<'CPP'
#include "tensorflow/lite/micro/kernels/aaml_ew.h"
extern "C" int mean(const int8_t* input, const int* dims, int8_t* output) {
  int axis = -1;
  if (!aaml_ew::TryMeanLastAxis(input, dims, 2, &axis, 1, output,
                                0, 1.0f, 5, 0.5f)) return 1;
  for (int i = 0; i < 4; ++i) if (output[i] != 5) return 2;
  return 0;
}
CPP
src="$root/Platform/build/sw/src"
# The stock firmware build prepares the course-toolchain-compatible math headers.
[ -f "$src/tensorflow/lite/kernels/internal/cppmath.h" ]
"${CXX:-riscv64-unknown-elf-g++}" -march=rv32im -mabi=ilp32 -mcmodel=medany \
    -std=c++11 -O3 -fno-builtin -fno-exceptions -fno-rtti \
    -nostartfiles -Wl,--no-relax -Wl,-e,_start -msmall-data-limit=0 \
    -I"$root/Platform/sw/tflm_patches" -I"$src" -I"$src/third_party/gemmlowp" \
    -I"$src/third_party/ruy" "$tmp/entry.S" "$tmp/mean.cc" -lm -lc -lgcc -o "$tmp/mean"
"${QEMU:-qemu-riscv32}" -one-insn-per-tb -d exec,nochain -D "$tmp/trace" "$tmp/mean"
awk '/^Trace / {n++} END {if (!n) exit 1; print n, "guest instructions for four rows"}' "$tmp/trace"

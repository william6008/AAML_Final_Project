#!/usr/bin/env bash
# Simulate the firmware's RV32 block matrix preparation on three memory ranges.
# Pass a baseline or candidate checkout. Requires the course compiler and QEMU 10.
set -eu
root=$(realpath "${1:-.}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/entry.S" <<'ASM'
.section .text.start
.globl _start
_start:
    lw t0, 0(sp)
    li t1, 2
    la a0, weights
    blt t0,t1,1f
    la a0, mutable_weights
    beq t0,t1,1f
    la a0, _srodata
1:  li a1,512
    li a2,512
    call clean
    li a0,0
    li a7,93
    ecall
.section .rodata
.balign 32
.space 4
.globl _srodata, _erodata
_srodata: .space 28
weights: .space 262144
_erodata:
.section .bss
.balign 32
mutable_weights: .space 262144
ASM
cat > "$tmp/clean.cc" <<'CPP'
#include "gemm.h"
extern "C" void clean(const int8_t* data, int rows, int depth) {
  aaml_gemm::BlockPrepareMatrix(data, rows, depth);
}
CPP
"${CXX:-riscv64-unknown-elf-g++}" -march=rv32im -mabi=ilp32 -mcmodel=medany \
    -std=c++11 -O3 -fno-builtin -fno-exceptions -fno-rtti \
    -nostdlib -Wl,--no-relax -Wl,-e,_start -I"$root/gemm" \
    -I"$root/Platform/sw/app" -I"$root/Platform/sw/tflm_patches" \
    "$tmp/entry.S" "$tmp/clean.cc" -o "$tmp/clean"
pc=$("${OBJDUMP:-riscv64-unknown-elf-objdump}" -d "$tmp/clean" | awk '/:.*0015200f/ {sub(":", "", $1);print $1}')
[ "$(wc -w <<<"$pc")" -eq 1 ]
for case in weights mutable edge; do
    args=()
    if [[ $case == mutable ]]; then args=(m); fi
    if [[ $case == edge ]]; then args=(m e); fi
    "${QEMU:-qemu-riscv32}" -cpu rv32,zicbom=true -one-insn-per-tb -d exec,nochain \
        -D "$tmp/trace" "$tmp/clean" "${args[@]}"
    awk -v pc="$pc" -v name="$case" '/^Trace / {n++; if ($0 ~ ("/0*" pc "/")) hits++}
        END {if (!n) exit 1; print name, n, "guest instructions,", hits+0, "CBO cleans"}' "$tmp/trace"
done

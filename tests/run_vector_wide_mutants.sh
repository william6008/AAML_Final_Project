#!/usr/bin/env bash
# Vector-wide mutants: each must make tests/bert_vector_tb.sv FAIL.
# Usage (repo root): tests/run_vector_wide_mutants.sh
set -u
OUT=${OUT:-/tmp/vector_wide_mut}
mkdir -p "$OUT"
rtl=Platform/hw/srcs
OTHERS=("$rtl/bert_binary_lane.v" "$rtl/bert_row_sum.v" "$rtl/bert_softmax.v")
iverilog -g2012 -s bert_vector_tb -o "$OUT/base.vvp" tests/bert_vector_tb.sv "$rtl/bert_vector.v" "${OTHERS[@]}" || exit 2
base=$(vvp "$OUT/base.vvp" | grep -E "PASS|FATAL|fatal" | tail -1)
echo "base: $base"
case "$base" in PASS*) ;; *) exit 1 ;; esac
cat > "$OUT/mutants.tsv" <<'MUT'
V1 lane A byte ignored	lane_x_r[li] <= a_increment ? a_word[8*li +: 8] : a_value;	lane_x_r[li] <= a_value;
V2 lane B broadcast ignored	lane_y_r[li] <= b_increment ? b_word[8*li +: 8] : b_value;	lane_y_r[li] <= b_word[8*li +: 8];
V3 one byte per wide step	wire [10:0] lane_step = wide ? 11'd4 : 11'd1;	wire [10:0] lane_step = wide ? 11'd1 : 11'd1;
V4 misaligned tiles 1024	c_tile[1:0] != 0) ? TILE_BYTES - 16'd4 : TILE_BYTES;	c_tile[1:0] != 0) ? TILE_BYTES : TILE_BYTES;
V5 wide ignores C alignment	(!b_increment || b_tile[1:0] == 0) && c_tile[1:0] == 0;	(!b_increment || b_tile[1:0] == 0);
V6 wide ignores A alignment	wire wide = mode == BINARY && (!a_increment || a_tile[1:0] == 0) &&	wire wide = mode == BINARY &&
V7 lane 3 result dropped	c_buffer3[c_byte[9:2]] <= wide_value[3];	c_buffer3[c_byte[9:2]] <= value;
V8 wide end test exact	if (output_byte + lane_step >= byte_count) state <= WRITE_ADDR;	if (output_byte + lane_step == byte_count) state <= WRITE_ADDR;
V9 tile over 256 beats	localparam [15:0] TILE_BYTES = 16'd1024;	localparam [15:0] TILE_BYTES = 16'd1028;
V10 write mask end 8 bits	wire [10:0] w_end = {9'd0,c_tile[1:0]} + byte_count;	wire [10:0] w_end = {3'd0,c_tile[1:0] + byte_count[7:0]};
MUT
total=0; killed=0
while IFS=$'\t' read -r name old new; do
  total=$((total+1))
  OLD="$old" NEW="$new" python3 - "$rtl/bert_vector.v" "$OUT/mut.v" <<'PY' || { echo "$name: pattern not found"; exit 2; }
import os, sys
s = open(sys.argv[1]).read(); o = os.environ["OLD"]; n = os.environ["NEW"]
if s.count(o) != 1: sys.exit(1)
open(sys.argv[2], "w").write(s.replace(o, n))
PY
  iverilog -g2012 -s bert_vector_tb -o "$OUT/mut.vvp" tests/bert_vector_tb.sv "$OUT/mut.v" "${OTHERS[@]}" || { echo "$name: COMPILE ERROR"; exit 2; }
  r=$(timeout 600 vvp "$OUT/mut.vvp" 2>&1 | grep -E "PASS|FATAL|fatal|watchdog" | tail -1)
  case "$r" in PASS*) echo "$name: SURVIVED";; *) echo "$name: KILLED (${r:0:70})"; killed=$((killed+1));; esac
done < "$OUT/mutants.tsv"
echo "mutants killed $killed/$total"
[ $killed -eq $total ]

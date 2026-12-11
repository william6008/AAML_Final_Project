#!/usr/bin/env bash
# rtl-loop P2 for O2-A: run tests/npu_block_tb.sv on several seeds / read
# latencies, the old single-row TB, then RTL mutants that must FAIL.
# Usage (repo root): tests/run_npu_block.sh
set -u
OUT=${OUT:-/tmp/npu_block_tb}
mkdir -p "$OUT"
RTL=Platform/hw/srcs/NPU.v
iverilog -g2012 -o "$OUT/blk.vvp" tests/npu_block_tb.sv "$RTL" || exit 2
iverilog -g2012 -o "$OUT/old.vvp" tests/npu_gemm_tb.sv "$RTL" || exit 2
ok=1
vvp "$OUT/old.vvp" | grep -iE "PASS|FAIL|fatal" || ok=0
for s in 1 2 3; do
  for lat in 0 12 40; do
    r=$(vvp "$OUT/blk.vvp" +seed=$s +lat=$lat +quiet | grep -iE "PASS|FAIL|fatal|Error" | tail -1)
    echo "seed=$s lat=$lat: $r"
    case "$r" in PASS*) ;; *) ok=0 ;; esac
  done
done
# Each mutant: name, exact RTL text, replacement. Applied one at a time.
MUTS_FILE="$OUT/mutants.tsv"
cat > "$MUTS_FILE" <<'MUT'
R1 no accumulator clear between rows	(state_r == WRITE_RESP && M_AXI_BVALID && blk_mode_r)	1'b0
R2 output row stride 4	(blk_mode_r ? 32'd64 : 32'd4)	32'd4
R3 AWLEN off by one	{3'd0, blk_m_r - 5'd1} : 8'd0	{3'd0, blk_m_r} : 8'd0
R4 wrong A bank	la_row_r == gm)	la_row_r == (gm ^ 1))
R5 A lanes zero-extended	ba = $signed({{2{blk_a_word_r[bm][8*bl+7]}},	ba = $signed({2'b00,
R6 A stride ignored	la_row_addr_r <= la_row_addr_r +	la_row_addr_r <= a_base_r +
R7 K limit not checked	k_r > 16'd2048 || n_r == 0) begin	n_r == 0) begin
R8 WLAST early	M_AXI_WLAST = (wb_idx_r == blk_m_r - 5'd1);	M_AXI_WLAST = (wb_idx_r == blk_m_r - 5'd2);
R10 write data index moves early	M_AXI_WDATA = blk_acc_r[wb_idx_r[3:0]];	M_AXI_WDATA = blk_acc_r[wb_idx_r[3:0] + {3'd0, M_AXI_WVALID & ~M_AXI_WREADY}];
R9 status ignores AXI errors	NPU_out <= (axi_error_r || M_AXI_BRESP != 2'b00) ?	NPU_out <= 1'b0 ?
MUT
total=$(wc -l < "$MUTS_FILE")
killed=0
while IFS=$'\t' read -r name old new; do
  OLD="$old" NEW="$new" python3 - "$RTL" "$OUT/mut.v" <<'PY' || { echo "$name: pattern not found"; exit 2; }
import os, sys
s = open(sys.argv[1]).read(); o = os.environ["OLD"]; n = os.environ["NEW"]
if s.count(o) != 1: sys.exit(1)
open(sys.argv[2], "w").write(s.replace(o, n))
PY
  # A mutant that does not compile is a script error, not a kill.
  iverilog -g2012 -o "$OUT/mut.vvp" tests/npu_block_tb.sv "$OUT/mut.v" || { echo "$name: COMPILE ERROR"; exit 2; }
  r=$(timeout 600 vvp "$OUT/mut.vvp" +seed=1 +lat=12 +quiet 2>&1 | grep -iE "PASS|FAIL|fatal|timeout" | tail -1)
  case "$r" in PASS*) echo "$name: SURVIVED";; *) echo "$name: KILLED ($r)"; killed=$((killed+1));; esac
done < "$MUTS_FILE"
echo "mutants killed $killed/$total"
[ $ok -eq 1 ] && [ $killed -eq $total ]

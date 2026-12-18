#!/usr/bin/env bash
# rtl-loop P2 for O2-A: run tests/npu_block_tb.sv on several seeds / read
# latencies, the old single-row TB, then RTL mutants that must FAIL.
# Usage (repo root): tests/run_npu_block.sh
set -u
OUT=${OUT:-/tmp/npu_block_tb}
mkdir -p "$OUT"
RTL=Platform/hw/srcs/NPU.v
VECTOR_RTL=(Platform/hw/srcs/bert_vector.v Platform/hw/srcs/bert_binary_lane.v Platform/hw/srcs/bert_row_sum.v Platform/hw/srcs/bert_scalar.v Platform/hw/srcs/bert_softmax.v)
iverilog -g2012 -o "$OUT/blk.vvp" tests/npu_block_tb.sv "$RTL" "${VECTOR_RTL[@]}" || exit 2
iverilog -g2012 -o "$OUT/old.vvp" tests/npu_gemm_tb.sv "$RTL" "${VECTOR_RTL[@]}" || exit 2
ok=1
vvp "$OUT/old.vvp" | grep -iE "PASS|FAIL|fatal" || ok=0
for s in ${SEEDS:-1 2 3}; do
  for lat in 0 12 40; do
    r=$(vvp "$OUT/blk.vvp" +seed=$s +lat=$lat +quiet | grep -iE "PASS|FAIL|fatal|Error" | tail -1)
    echo "seed=$s lat=$lat: $r"
    case "$r" in PASS*) ;; *) ok=0 ;; esac
  done
done
# Each mutant: name, exact RTL text, replacement (all occurrences).
# Applied one at a time.
MUTS_FILE="$OUT/mutants.tsv"
cat > "$MUTS_FILE" <<'MUT'
R1 no accumulator clear between rows	(state_r == WRITE_RESP && M_AXI_BVALID && blk_mode_r)	1'b0
R2 output row stride 4	(blk_mode_r ? 32'd64 : 32'd4)	32'd4
R3 AWLEN off by one	{2'd0, blk_m_r - 6'd1} : 8'd0	{2'd0, blk_m_r} : 8'd0
R4 wrong A bank	la_row_r == gm)	la_row_r == (gm ^ 1))
R5 A lanes zero-extended	ba = $signed({{2{blk_a_word_r[bm][8*bl+7]}},	ba = $signed({2'b00,
R6 A stride ignored	la_row_addr_r <= la_row_addr_r +	la_row_addr_r <= a_base_r +
R7 K limit not checked	k_r > 16'd2048 || n_r == 0) begin	n_r == 0) begin
R8 WLAST early	gemm_M_AXI_WLAST = ({1'b0, wb_idx_r} == blk_m_r - 6'd1);	gemm_M_AXI_WLAST = ({1'b0, wb_idx_r} == blk_m_r - 6'd2);
R10 write data index moves early	gemm_M_AXI_WDATA = blk_acc_r[wb_idx_r[3:0]];	gemm_M_AXI_WDATA = blk_acc_r[wb_idx_r[3:0] + {3'd0, gemm_M_AXI_WVALID & ~M_AXI_WREADY}];
R9 status ignores AXI errors	gemm_NPU_out <= (axi_error_r || M_AXI_BRESP != 2'b00) ?	gemm_NPU_out <= 1'b0 ?
R11 requant nudge 2^29	(rq_p3 + 64'sd1073741824)	(rq_p3 + 64'sd536870912)
R12 rounding ignores sign	+ {31'd0, rq_h4[31]};	+ 32'd0;
R13 out zero point dropped	$signed(rq_q5) + $signed(rq_zp_r);	$signed(rq_q5) + 33'sd0;
R14 act_min clamp dropped	(rq_sum5 < $signed(rq_min_r)) ? rq_min_r :	1'b0 ? rq_min_r :
R15 bias of the next column	a_words[rq_mode_r ? row_r[10:0] : word_index_r[10:0]]	a_words[rq_mode_r ? row_r[10:0] + 11'd1 : word_index_r[10:0]]
R16 output row stride N+4	ob_addr_r <= ob_row_base_r + {16'd0, n_r};	ob_addr_r <= ob_row_base_r + {16'd0, n_r} + 32'd4;
R17 output burst crosses 4 KiB	({1'b0, ob_burst_a} > ob_words_to_page) ? ob_words_to_page[9:0] :	1'b0 ? ob_words_to_page[9:0] :
R18 snapshot while requant busy	word_index_r == word_count_r && !rq_busy;	word_index_r == word_count_r;
R19 write-out before requant drains	OB_WAIT: if (!rq_busy) begin	OB_WAIT: if (1'b1) begin
R20 multiply unsigned	rq_p1 <= rq_x0 * $signed(rq_mult_r);	rq_p1 <= $unsigned(rq_x0) * rq_mult_r;
R21 requant row index 4 bits	rq_acc_r[rq_i_r[4:0]]	rq_acc_r[rq_i_r[3:0]]
R22 write-out bank index 4 bits	ob_dout_r[ob_row_r[4:0]]	ob_dout_r[ob_row_r[3:0]]
R23 INT32 mode accepts 32 rows	blk_m_r > BLK_M_INT32 ||	blk_m_r > BLK_M ||
R24 requant mode limited to 16 rows	blk_m_r == 0 || blk_m_r > BLK_M ||	blk_m_r == 0 || blk_m_r > BLK_M_INT32 ||
R25 row count 5 bits	blk_m_r <= rs1_i[5:0];	blk_m_r <= {1'b0, rs1_i[4:0]};
MUT
total=$(wc -l < "$MUTS_FILE")
killed=0
while IFS=$'\t' read -r name old new; do
  OLD="$old" NEW="$new" python3 - "$RTL" "$OUT/mut.v" <<'PY' || { echo "$name: pattern not found"; exit 2; }
import os, sys
s = open(sys.argv[1]).read(); o = os.environ["OLD"]; n = os.environ["NEW"]
if s.count(o) == 0: sys.exit(1)  # every occurrence is mutated
open(sys.argv[2], "w").write(s.replace(o, n))
PY
  # A mutant that does not compile is a script error, not a kill.
  iverilog -g2012 -o "$OUT/mut.vvp" tests/npu_block_tb.sv "$OUT/mut.v" "${VECTOR_RTL[@]}" || { echo "$name: COMPILE ERROR"; exit 2; }
  r=$(timeout 600 vvp "$OUT/mut.vvp" +seed=1 +lat=12 +quiet 2>&1 | grep -iE "PASS|FAIL|fatal|timeout" | tail -1)
  case "$r" in PASS*) echo "$name: SURVIVED";; *) echo "$name: KILLED ($r)"; killed=$((killed+1));; esac
done < "$MUTS_FILE"
echo "mutants killed $killed/$total"
[ $ok -eq 1 ] && [ $killed -eq $total ]

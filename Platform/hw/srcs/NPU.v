`timescale 1ns / 1ps

// One INT8 GEMM datapath shared by FullyConnected and BatchMatMul.
// A command computes C[n] = dot(A[0:K], B[n][0:K]), for N rows of B.
// Software invokes this row-oriented primitive repeatedly to form GEMM.
// A is loaded once into inferred block RAM. Each B row is streamed through
// the same four-lane MAC pipeline. All DDR reads use AXI INCR bursts.
// The AXI interface, clock, memory map, and existing scalar command are kept.
//
// Block mode (O2-A): funct7=4 sets M (1..16 activation rows) and the byte
// stride between them; funct7=5 runs C[n][m] = dot(A[m][0:K], B[n][0:K]) for
// all m < M. The M rows of A are loaded once into 16 BRAM banks (K <= 2048
// bytes), every streamed B word feeds M x 4 MAC lanes, and after each B row
// the M accumulators are written as one AXI burst of M words to
// C + 64 * n (a fixed 64-byte output row, so a burst never crosses 4 KiB).
//
// Block + requant mode (O2-B): funct7=6 sets the per-tensor requant
// (rs1 = multiplier in [0, 2^31); rs2 = {act_max[31:24], act_min[23:16],
// out_zp[15:8], right_shift[4:0]}), funct7=7 sets the INT32 bias base (rs1)
// and the INT8 output base (rs2), funct7=8 runs. The N bias words are loaded
// once into a_words. After each B row the M accumulators are snapshotted and
// a pipelined requant unit computes, per output,
//   h = (int64)(acc + bias[n]) * mult + 2^30 >> 31     (= SRDHM)
//   q = (h >> r) + ((h & (2^r - 1)) > ((2^r - 1) >> 1) + (h < 0))
//   y = clamp(q + out_zp, act_min, act_max)
// (TFLM double-rounding MultiplyByQuantizedMultiplier for shift <= 0) while
// the next B row streams. INT8 results collect in 16 output BRAMs and are
// written at the end as INCR bursts to out + m * N + n (row stride N bytes).
// Block + requant accepts M up to 32 rows (BLK_M), so a 125-row FC needs
// four weight passes instead of eight; the INT32 block command (funct7=5)
// keeps M <= 16 and its 64-byte output rows.
// funct7 is decoded on bits [3:0]; codes 0..5 are unchanged.
module NPU (
    input clk,
    input rst_n,
    input [31:0] rs1_i,
    input [31:0] rs2_i,
    output [31:0] NPU_out,
    input NPU_start,
    output NPU_done,
    input [3:0] funct3_i,
    input [31:0] funct7_i,
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,
    output [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output M_AXI_ARVALID,
    input M_AXI_ARREADY,
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // Backend_top holds funct3 and the operands until the instruction completes.
    // Both engines share the unchanged external AXI master.
    wire vector_selected = funct3_i == 4'd4;
    wire scalar_selected = funct3_i == 4'd6;
    wire gemm_start = NPU_start && !vector_selected && !scalar_selected;
    wire scalar_done;
    wire [31:0] scalar_result;
    reg [31:0] gemm_NPU_out;
    wire [31:0] vector_status;
    assign NPU_out = scalar_selected ? scalar_result :
                     vector_selected ? vector_status : gemm_NPU_out;
    reg gemm_NPU_done;
    wire vector_done;
    assign NPU_done = scalar_selected ? scalar_done :
                      vector_selected ? vector_done : gemm_NPU_done;
    reg [31:0] gemm_M_AXI_ARADDR;
    wire [31:0] vector_araddr;
    assign M_AXI_ARADDR = vector_selected ? vector_araddr : gemm_M_AXI_ARADDR;
    wire [7:0] gemm_M_AXI_ARLEN;
    wire [7:0] vector_arlen;
    assign M_AXI_ARLEN = vector_selected ? vector_arlen : gemm_M_AXI_ARLEN;
    reg gemm_M_AXI_ARVALID;
    wire vector_arvalid;
    assign M_AXI_ARVALID = vector_selected ? vector_arvalid : gemm_M_AXI_ARVALID;
    wire gemm_M_AXI_RREADY;
    wire vector_rready;
    assign M_AXI_RREADY = vector_selected ? vector_rready : gemm_M_AXI_RREADY;
    reg [31:0] gemm_M_AXI_AWADDR;
    wire [31:0] vector_awaddr;
    assign M_AXI_AWADDR = vector_selected ? vector_awaddr : gemm_M_AXI_AWADDR;
    wire [7:0] gemm_M_AXI_AWLEN;
    wire [7:0] vector_awlen;
    assign M_AXI_AWLEN = vector_selected ? vector_awlen : gemm_M_AXI_AWLEN;
    reg gemm_M_AXI_AWVALID;
    wire vector_awvalid;
    assign M_AXI_AWVALID = vector_selected ? vector_awvalid : gemm_M_AXI_AWVALID;
    reg [31:0] gemm_M_AXI_WDATA;
    wire [31:0] vector_wdata;
    assign M_AXI_WDATA = vector_selected ? vector_wdata : gemm_M_AXI_WDATA;
    wire [3:0] gemm_M_AXI_WSTRB;
    wire [3:0] vector_wstrb;
    assign M_AXI_WSTRB = vector_selected ? vector_wstrb : gemm_M_AXI_WSTRB;
    reg gemm_M_AXI_WVALID;
    wire vector_wvalid;
    assign M_AXI_WVALID = vector_selected ? vector_wvalid : gemm_M_AXI_WVALID;
    reg gemm_M_AXI_WLAST;
    wire vector_wlast;
    assign M_AXI_WLAST = vector_selected ? vector_wlast : gemm_M_AXI_WLAST;
    wire gemm_M_AXI_BREADY;
    wire vector_bready;
    assign M_AXI_BREADY = vector_selected ? vector_bready : gemm_M_AXI_BREADY;

    bert_scalar scalar_engine (
        .clk(clk), .rst_n(rst_n), .start(NPU_start && scalar_selected),
        .command(funct7_i[6:0]), .rs1(rs1_i), .rs2(rs2_i),
        .done(scalar_done), .result(scalar_result)
    );

    bert_vector vector_engine (
        .clk(clk), .rst_n(rst_n), .start(NPU_start && vector_selected),
        .command(funct7_i[6:0]), .rs1(rs1_i), .rs2(rs2_i),
        .done(vector_done), .status(vector_status),
        .araddr(vector_araddr), .arlen(vector_arlen), .arvalid(vector_arvalid),
        .arready(M_AXI_ARREADY), .rdata(M_AXI_RDATA), .rresp(M_AXI_RRESP),
        .rvalid(M_AXI_RVALID), .rlast(M_AXI_RLAST), .rready(vector_rready),
        .awaddr(vector_awaddr), .awlen(vector_awlen), .awvalid(vector_awvalid),
        .awready(M_AXI_AWREADY), .wdata(vector_wdata), .wstrb(vector_wstrb),
        .wvalid(vector_wvalid), .wlast(vector_wlast), .wready(M_AXI_WREADY),
        .bresp(M_AXI_BRESP), .bvalid(M_AXI_BVALID), .bready(vector_bready)
    );

    localparam IDLE = 5'd0;
    localparam SCALAR = 5'd1;
    localparam A_ADDR = 5'd2;
    localparam A_DATA = 5'd3;
    localparam B_ADDR = 5'd4;
    localparam B_DATA = 5'd5;
    localparam B_FLUSH = 5'd6;
    localparam WRITE_SEND = 5'd7;
    localparam WRITE_RESP = 5'd8;
    localparam DONE = 5'd9;
    localparam LA_ADDR = 5'd10;
    localparam LA_DATA = 5'd11;
    localparam WB_SEND = 5'd12;
    localparam BI_ADDR = 5'd13;   // bias load
    localparam BI_DATA = 5'd14;
    localparam OB_WAIT = 5'd15;   // wait for the requant unit, start write-out
    localparam OB_AW = 5'd16;     // output write-out: address
    localparam OB_RD = 5'd17;     //   read the output BRAM
    localparam OB_W = 5'd18;      //   one W beat
    localparam OB_RESP = 5'd19;   //   B response
    localparam BLK_M = 32;      // rows per weight pass (requant mode)
    localparam BLK_M_INT32 = 16; // rows per weight pass (INT32 mode)

    reg [4:0] state_r;
    reg [31:0] scalar_a_r, scalar_b_r, scalar_funct7_r;
    reg [31:0] a_base_r, b_base_r, c_base_r;
    reg [31:0] b_row_addr_r, c_addr_r;
    reg [15:0] n_r, k_r, row_r;
    // Replicated by synthesis: each fans out to the 128 block-mode DSPs.
    (* max_fanout = 16 *) reg signed [9:0] a_offset_r, b_offset_r;
    reg [11:0] word_count_r, word_index_r;
    reg [31:0] a_words [0:2047];
    reg [31:0] a_word_r, b_word_r;
    reg mac_valid_r, product_valid_r, sum_valid_r;
    reg signed [19:0] p0_r, p1_r, p2_r, p3_r;
    reg signed [21:0] lane_sum_r;
    reg [31:0] accum_r;
    reg aw_sent_r, w_sent_r;
    reg axi_error_r;
    // Block mode state.
    reg blk_mode_r;
    reg [5:0] blk_m_r;          // rows in the block, 1..32 (1..16 INT32)
    reg [15:0] blk_stride_r;    // bytes between A rows
    reg [5:0] la_row_r;         // A row being loaded
    reg [31:0] la_row_addr_r;
    reg [4:0] wb_idx_r;         // write beat index
    reg wb_w_done_r;
    reg [31:0] blk_a_word_r [0:BLK_M-1];
    // DSP48 multipliers: in LUTs the BRAM -> offset add -> multiply path
    // used 13 logic levels (OOC WNS 0.58 ns at 75 MHz).
    (* use_dsp = "yes" *) reg signed [19:0] bp_r [0:BLK_M-1][0:3];
    reg signed [21:0] blk_sum_r [0:BLK_M-1];
    reg [31:0] blk_acc_r [0:BLK_M-1];
    // Block + requant mode state.
    reg rq_mode_r;
    reg [31:0] rq_mult_r;
    reg [4:0] rq_shift_r;
    reg [31:0] rq_mask_r;            // 2^r - 1
    reg signed [7:0] rq_zp_r, rq_min_r, rq_max_r;
    reg [31:0] bias_base_r, out_base_r;
    reg [31:0] rq_acc_r [0:BLK_M-1]; // accumulator snapshot of one B row
    reg [31:0] rq_bias_r;
    reg [10:0] rq_n_r;               // output column of the snapshot
    reg rq_issue_r;
    reg [5:0] rq_i_r;
    reg rq_v0, rq_v1, rq_v2, rq_v3, rq_v4, rq_v5, rq_v6;
    reg [4:0] rq_m0, rq_m1, rq_m2, rq_m3, rq_m4, rq_m5, rq_m6;
    reg signed [31:0] rq_x0;
    (* use_dsp = "yes" *) reg signed [63:0] rq_p1;
    reg signed [63:0] rq_p2, rq_p3;
    reg signed [31:0] rq_h4, rq_q5;
    reg [7:0] rq_y6;
    // Output write-out state.
    reg [4:0] ob_row_r;              // output row being written
    reg [31:0] ob_row_base_r;        // out_base + ob_row * N
    reg [31:0] ob_addr_r;            // next burst address
    reg [9:0] ob_left_r;             // words left in this row
    reg [8:0] ob_word_r;             // word index within the row
    reg [8:0] ob_beat_r;             // beat index within the burst
    reg [31:0] ob_dout_r [0:BLK_M-1];

    // Each packed word contains four signed INT8 lanes. Offsets are the
    // negated tensor zero-points, exactly as in the TFLM reference kernels.
    wire signed [9:0] a0 = $signed({{2{a_word_r[7]}}, a_word_r[7:0]}) + a_offset_r;
    wire signed [9:0] a1 = $signed({{2{a_word_r[15]}}, a_word_r[15:8]}) + a_offset_r;
    wire signed [9:0] a2 = $signed({{2{a_word_r[23]}}, a_word_r[23:16]}) + a_offset_r;
    wire signed [9:0] a3 = $signed({{2{a_word_r[31]}}, a_word_r[31:24]}) + a_offset_r;
    wire signed [9:0] b0 = $signed({{2{b_word_r[7]}}, b_word_r[7:0]}) + b_offset_r;
    wire signed [9:0] b1 = $signed({{2{b_word_r[15]}}, b_word_r[15:8]}) + b_offset_r;
    wire signed [9:0] b2 = $signed({{2{b_word_r[23]}}, b_word_r[23:16]}) + b_offset_r;
    wire signed [9:0] b3 = $signed({{2{b_word_r[31]}}, b_word_r[31:24]}) + b_offset_r;
    wire signed [19:0] p0 = a0 * b0;
    wire signed [19:0] p1 = a1 * b1;
    wire signed [19:0] p2 = a2 * b2;
    wire signed [19:0] p3 = a3 * b3;
    wire signed [21:0] lane_sum =
        $signed({{2{p0_r[19]}}, p0_r}) + $signed({{2{p1_r[19]}}, p1_r}) +
        $signed({{2{p2_r[19]}}, p2_r}) + $signed({{2{p3_r[19]}}, p3_r});
    wire [31:0] lane_sum_ext = {{10{lane_sum_r[21]}}, lane_sum_r};

    wire [11:0] words_remaining = word_count_r - word_index_r;
    wire rq_busy = rq_issue_r | rq_v0 | rq_v1 | rq_v2 | rq_v3 | rq_v4 |
                   rq_v5 | rq_v6;
    // One B row is finished: snapshot the accumulators for the requant unit
    // and clear them so the next row can stream at once.
    wire rq_start = state_r == B_FLUSH && rq_mode_r && !mac_valid_r &&
                    !product_valid_r && !sum_valid_r &&
                    word_index_r == word_count_r && !rq_busy;
    wire [12:0] ob_bytes_to_page = 13'd4096 - {1'b0, ob_addr_r[11:0]};
    wire [10:0] ob_words_to_page = ob_bytes_to_page[12:2];
    wire [9:0] ob_burst_a = (ob_left_r > 10'd256) ? 10'd256 : ob_left_r;
    wire [9:0] ob_burst =
        ({1'b0, ob_burst_a} > ob_words_to_page) ? ob_words_to_page[9:0] :
                                                  ob_burst_a;
    // Clear the block accumulators when a block run starts and before each
    // following B row (same points where the single-row path clears accum_r).
    wire blk_clear_acc =
        (state_r == IDLE && gemm_start && funct3_i[2:0] == 3'd3 &&
         (funct7_i[3:0] == 4'd5 || funct7_i[3:0] == 4'd8)) ||
        (state_r == WRITE_RESP && M_AXI_BVALID && blk_mode_r) || rq_start;
    wire [31:0] next_read_addr =
        (state_r == A_ADDR ? a_base_r :
         state_r == LA_ADDR ? la_row_addr_r :
         state_r == BI_ADDR ? bias_base_r : b_row_addr_r) +
        {18'd0, word_index_r, 2'b00};
    // AXI bursts may not cross a 4 KiB address boundary.
    wire [12:0] bytes_to_page =
        13'd4096 - {1'b0, next_read_addr[11:0]};
    wire [10:0] words_to_page = bytes_to_page[12:2];
    wire [8:0] burst_words =
        (words_remaining > 12'd256) ? 9'd256 : words_remaining[8:0];
    wire [8:0] safe_burst_words =
        ({2'b00, burst_words} > words_to_page) ?
        words_to_page[8:0] : burst_words;
    assign gemm_M_AXI_ARLEN = safe_burst_words[7:0] - 8'd1;
    assign gemm_M_AXI_AWLEN = rq_mode_r ? ob_burst[7:0] - 8'd1 :
                         blk_mode_r ? {2'd0, blk_m_r - 6'd1} : 8'd0;
    assign M_AXI_AWSIZE = 3'b010;
    assign M_AXI_ARSIZE = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_AWLOCK = 1'b0;
    assign M_AXI_ARLOCK = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_AWPROT = 3'b000;
    assign M_AXI_ARPROT = 3'b000;
    assign M_AXI_AWQOS = 4'b0000;
    assign M_AXI_ARQOS = 4'b0000;
    assign M_AXI_AWUSER = 16'd0;
    assign M_AXI_ARUSER = 16'd0;
    assign gemm_M_AXI_WSTRB = 4'b1111;
    assign gemm_M_AXI_BREADY = (state_r == WRITE_RESP || state_r == OB_RESP);
    assign gemm_M_AXI_RREADY =
        (state_r == A_DATA || state_r == B_DATA || state_r == LA_DATA ||
         state_r == BI_DATA);

    always @(*) begin
        gemm_M_AXI_AWADDR = (state_r == OB_AW) ? ob_addr_r : c_addr_r;
        gemm_M_AXI_ARADDR = next_read_addr;
        gemm_M_AXI_ARVALID =
            (state_r == A_ADDR || state_r == B_ADDR || state_r == LA_ADDR ||
             state_r == BI_ADDR);
        if (state_r == OB_AW || state_r == OB_RD || state_r == OB_W) begin
            gemm_M_AXI_AWVALID = (state_r == OB_AW);
            gemm_M_AXI_WVALID = (state_r == OB_W);
            gemm_M_AXI_WDATA = ob_dout_r[ob_row_r[4:0]];
            gemm_M_AXI_WLAST = ({1'b0, ob_beat_r} == ob_burst - 10'd1);
        end else if (state_r == WB_SEND) begin
            // Address first, then the M data beats.
            gemm_M_AXI_AWVALID = !aw_sent_r;
            gemm_M_AXI_WVALID = aw_sent_r && !wb_w_done_r;
            gemm_M_AXI_WDATA = blk_acc_r[wb_idx_r[3:0]];
            gemm_M_AXI_WLAST = ({1'b0, wb_idx_r} == blk_m_r - 6'd1);
        end else begin
            gemm_M_AXI_AWVALID = (state_r == WRITE_SEND && !aw_sent_r);
            gemm_M_AXI_WVALID = (state_r == WRITE_SEND && !w_sent_r);
            gemm_M_AXI_WDATA = accum_r;
            gemm_M_AXI_WLAST = 1'b1;
        end
    end

    // Block-mode A banks: one 512 x 32 RAM per activation row.
    genvar gm;
    generate
        for (gm = 0; gm < BLK_M; gm = gm + 1) begin : g_bank
            reg [31:0] bank [0:511];
            always @(posedge clk) begin
                if (state_r == LA_DATA && M_AXI_RVALID &&
                    la_row_r == gm)
                    bank[word_index_r[8:0]] <= M_AXI_RDATA;
                if (state_r == B_DATA && M_AXI_RVALID && blk_mode_r)
                    blk_a_word_r[gm] <= bank[word_index_r[8:0]];
            end
        end
    endgenerate

    // Requant output banks: one 512 x 32 RAM (2048 INT8) per output row,
    // byte-written by the requant unit, word-read by the write-out.
    wire [3:0] rq_be6 = 4'b0001 << rq_n_r[1:0];
    genvar go;
    integer ob;
    generate
        for (go = 0; go < BLK_M; go = go + 1) begin : g_obank
            reg [31:0] obank [0:511];
            always @(posedge clk) begin
                if (rq_v6 && rq_m6 == go)
                    for (ob = 0; ob < 4; ob = ob + 1)
                        if (rq_be6[ob])
                            obank[rq_n_r[10:2]][8*ob +: 8] <= rq_y6;
                if (state_r == OB_RD && ob_row_r == go)
                    ob_dout_r[go] <= obank[ob_word_r];
            end
        end
    endgenerate

    // Requant unit: M outputs per B row, one per cycle, 7 stages.
    wire signed [32:0] rq_sum5 = $signed(rq_q5) + $signed(rq_zp_r);
    wire [31:0] rq_rem4 = rq_h4 & rq_mask_r;
    wire [31:0] rq_thr4 = (rq_mask_r >> 1) + {31'd0, rq_h4[31]};
    integer rqm;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rq_issue_r <= 0;
            rq_i_r <= 0;
            {rq_v0, rq_v1, rq_v2, rq_v3, rq_v4, rq_v5, rq_v6} <= 7'd0;
        end else begin
            if (rq_start) begin
                for (rqm = 0; rqm < BLK_M; rqm = rqm + 1)
                    rq_acc_r[rqm] <= blk_acc_r[rqm];
                rq_bias_r <= a_word_r;   // bias[row_r], read during B_DATA
                rq_n_r <= row_r[10:0];
                rq_i_r <= 0;
                rq_issue_r <= 1'b1;
            end else if (rq_issue_r) begin
                rq_i_r <= rq_i_r + 6'd1;
                if (rq_i_r + 6'd1 == blk_m_r) rq_issue_r <= 1'b0;
            end
            // s0: add bias
            rq_v0 <= rq_issue_r;
            rq_m0 <= rq_i_r[4:0];
            rq_x0 <= rq_acc_r[rq_i_r[4:0]] + rq_bias_r;
            // s1..s3: 32 x 32 signed multiply, registered for the DSP cascade
            rq_v1 <= rq_v0; rq_m1 <= rq_m0;
            rq_p1 <= rq_x0 * $signed(rq_mult_r);
            rq_v2 <= rq_v1; rq_m2 <= rq_m1; rq_p2 <= rq_p1;
            rq_v3 <= rq_v2; rq_m3 <= rq_m2; rq_p3 <= rq_p2;
            // s4: SRDHM = (p + 2^30) >> 31
            rq_v4 <= rq_v3; rq_m4 <= rq_m3;
            rq_h4 <= (rq_p3 + 64'sd1073741824) >>> 31;
            // s5: rounding divide by 2^r
            rq_v5 <= rq_v4; rq_m5 <= rq_m4;
            rq_q5 <= (rq_h4 >>> rq_shift_r) +
                     ((rq_rem4 > rq_thr4) ? 32'sd1 : 32'sd0);
            // s6: zero point and clamp
            rq_v6 <= rq_v5; rq_m6 <= rq_m5;
            rq_y6 <= (rq_sum5 < $signed(rq_min_r)) ? rq_min_r :
                     (rq_sum5 > $signed(rq_max_r)) ? rq_max_r : rq_sum5[7:0];
        end
    end

    // Block-mode MAC pipeline, same three stages and valid bits as the
    // single-row path: products, lane sum, accumulate.
    integer bm, bl;
    reg signed [9:0] ba, bb;
    always @(posedge clk) begin
        if (mac_valid_r && blk_mode_r) begin
            for (bm = 0; bm < BLK_M; bm = bm + 1)
                for (bl = 0; bl < 4; bl = bl + 1) begin
                    ba = $signed({{2{blk_a_word_r[bm][8*bl+7]}},
                                  blk_a_word_r[bm][8*bl +: 8]}) + a_offset_r;
                    bb = $signed({{2{b_word_r[8*bl+7]}},
                                  b_word_r[8*bl +: 8]}) + b_offset_r;
                    bp_r[bm][bl] <= ba * bb;
                end
        end
        if (product_valid_r && blk_mode_r) begin
            for (bm = 0; bm < BLK_M; bm = bm + 1)
                blk_sum_r[bm] <=
                    $signed({{2{bp_r[bm][0][19]}}, bp_r[bm][0]}) +
                    $signed({{2{bp_r[bm][1][19]}}, bp_r[bm][1]}) +
                    $signed({{2{bp_r[bm][2][19]}}, bp_r[bm][2]}) +
                    $signed({{2{bp_r[bm][3][19]}}, bp_r[bm][3]});
        end
        if (blk_clear_acc) begin
            for (bm = 0; bm < BLK_M; bm = bm + 1) blk_acc_r[bm] <= 32'd0;
        end else if (sum_valid_r && blk_mode_r) begin
            for (bm = 0; bm < BLK_M; bm = bm + 1)
                blk_acc_r[bm] <= blk_acc_r[bm] +
                                 {{10{blk_sum_r[bm][21]}}, blk_sum_r[bm]};
        end
    end

    // Keep the RAM ports in a clock-only process. Vivado cannot infer BRAM
    // when the memory shares the asynchronous reset process below.
    always @(posedge clk) begin
        // a_words holds A in single-row mode and the bias in requant mode.
        if ((state_r == A_DATA || state_r == BI_DATA) && M_AXI_RVALID)
            a_words[word_index_r[10:0]] <= M_AXI_RDATA;
        if (state_r == B_DATA && M_AXI_RVALID)
            a_word_r <= a_words[rq_mode_r ? row_r[10:0] : word_index_r[10:0]];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r <= IDLE;
            gemm_NPU_out <= 32'd0;
            gemm_NPU_done <= 1'b0;
            scalar_a_r <= 0;
            scalar_b_r <= 0;
            scalar_funct7_r <= 0;
            a_base_r <= 0;
            b_base_r <= 0;
            c_base_r <= 0;
            b_row_addr_r <= 0;
            c_addr_r <= 0;
            n_r <= 0;
            k_r <= 0;
            row_r <= 0;
            a_offset_r <= 0;
            b_offset_r <= 0;
            word_count_r <= 0;
            word_index_r <= 0;
            b_word_r <= 0;
            mac_valid_r <= 0;
            product_valid_r <= 0;
            sum_valid_r <= 0;
            p0_r <= 0;
            p1_r <= 0;
            p2_r <= 0;
            p3_r <= 0;
            lane_sum_r <= 0;
            accum_r <= 0;
            aw_sent_r <= 0;
            w_sent_r <= 0;
            axi_error_r <= 0;
            blk_mode_r <= 0;
            blk_m_r <= 6'd1;
            blk_stride_r <= 0;
            la_row_r <= 0;
            la_row_addr_r <= 0;
            wb_idx_r <= 0;
            wb_w_done_r <= 0;
            rq_mode_r <= 0;
            rq_mult_r <= 0;
            rq_shift_r <= 0;
            rq_mask_r <= 0;
            rq_zp_r <= 0;
            rq_min_r <= -8'sd128;
            rq_max_r <= 8'sd127;
            bias_base_r <= 0;
            out_base_r <= 0;
            ob_row_r <= 0;
            ob_row_base_r <= 0;
            ob_addr_r <= 0;
            ob_left_r <= 0;
            ob_word_r <= 0;
            ob_beat_r <= 0;
        end else begin
            gemm_NPU_done <= 1'b0;
            // Register each MAC stage so a BRAM read, four products, their
            // sum, and the accumulator never share one timing path.
            mac_valid_r <= 1'b0;
            product_valid_r <= mac_valid_r;
            sum_valid_r <= product_valid_r;
            if (mac_valid_r) begin
                p0_r <= p0;
                p1_r <= p1;
                p2_r <= p2;
                p3_r <= p3;
            end
            if (product_valid_r) lane_sum_r <= lane_sum;
            if (sum_valid_r) accum_r <= accum_r + lane_sum_ext;
            case (state_r)
                IDLE: if (gemm_start) begin
                    gemm_NPU_out <= 0;
                    case (funct3_i[2:0])
                        3'd0: begin
                            scalar_a_r <= rs1_i;
                            scalar_b_r <= rs2_i;
                            scalar_funct7_r <= funct7_i;
                            state_r <= SCALAR;
                        end
                        3'd3: begin
                            case (funct7_i[3:0])
                                4'd0: begin
                                    a_base_r <= rs1_i;
                                    b_base_r <= rs2_i;
                                    state_r <= DONE;
                                end
                                4'd1: begin
                                    c_base_r <= rs1_i;
                                    n_r <= rs2_i[31:16];
                                    k_r <= rs2_i[15:0];
                                    state_r <= DONE;
                                end
                                4'd2: begin
                                    a_offset_r <= rs1_i[9:0];
                                    b_offset_r <= rs2_i[9:0];
                                    state_r <= DONE;
                                end
                                4'd4: begin
                                    blk_m_r <= rs1_i[5:0];
                                    blk_stride_r <= rs2_i[15:0];
                                    state_r <= DONE;
                                end
                                4'd6: begin
                                    rq_mult_r <= rs1_i;
                                    rq_shift_r <= rs2_i[4:0];
                                    rq_mask_r <= (32'd1 << rs2_i[4:0]) - 32'd1;
                                    rq_zp_r <= rs2_i[15:8];
                                    rq_min_r <= rs2_i[23:16];
                                    rq_max_r <= rs2_i[31:24];
                                    state_r <= DONE;
                                end
                                4'd7: begin
                                    bias_base_r <= rs1_i;
                                    out_base_r <= rs2_i;
                                    state_r <= DONE;
                                end
                                4'd8: begin
                                    if (a_base_r[1:0] != 0 ||
                                        b_base_r[1:0] != 0 ||
                                        bias_base_r[1:0] != 0 ||
                                        out_base_r[1:0] != 0 ||
                                        blk_stride_r[1:0] != 0 ||
                                        blk_m_r == 0 || blk_m_r > BLK_M ||
                                        k_r == 0 || k_r[1:0] != 0 ||
                                        k_r > 16'd2048 || n_r == 0 ||
                                        n_r[1:0] != 0 || n_r > 16'd2048 ||
                                        rq_mult_r[31]) begin
                                        gemm_NPU_out <= 32'd1;
                                        state_r <= DONE;
                                    end else begin
                                        blk_mode_r <= 1'b1;
                                        rq_mode_r <= 1'b1;
                                        word_count_r <= n_r[11:0];
                                        word_index_r <= 0;
                                        row_r <= 0;
                                        la_row_r <= 0;
                                        la_row_addr_r <= a_base_r;
                                        b_row_addr_r <= b_base_r;
                                        mac_valid_r <= 0;
                                        product_valid_r <= 0;
                                        sum_valid_r <= 0;
                                        axi_error_r <= 0;
                                        state_r <= BI_ADDR;
                                    end
                                end
                                4'd5: begin
                                    if (a_base_r[1:0] != 0 ||
                                        b_base_r[1:0] != 0 ||
                                        c_base_r[5:0] != 0 ||
                                        blk_stride_r[1:0] != 0 ||
                                        blk_m_r == 0 || blk_m_r > BLK_M_INT32 ||
                                        k_r == 0 || k_r[1:0] != 0 ||
                                        k_r > 16'd2048 || n_r == 0) begin
                                        gemm_NPU_out <= 32'd1;
                                        state_r <= DONE;
                                    end else begin
                                        blk_mode_r <= 1'b1;
                                        rq_mode_r <= 1'b0;
                                        word_count_r <= k_r[13:2];
                                        word_index_r <= 0;
                                        row_r <= 0;
                                        la_row_r <= 0;
                                        la_row_addr_r <= a_base_r;
                                        b_row_addr_r <= b_base_r;
                                        c_addr_r <= c_base_r;
                                        mac_valid_r <= 0;
                                        product_valid_r <= 0;
                                        sum_valid_r <= 0;
                                        axi_error_r <= 0;
                                        state_r <= LA_ADDR;
                                    end
                                end
                                4'd3: begin
                                    if (a_base_r[1:0] != 0 ||
                                        b_base_r[1:0] != 0 ||
                                        c_base_r[1:0] != 0 ||
                                        k_r == 0 || k_r[1:0] != 0 ||
                                        k_r > 16'd8192 || n_r == 0) begin
                                        gemm_NPU_out <= 32'd1;
                                        state_r <= DONE;
                                    end else begin
                                        blk_mode_r <= 1'b0;
                                        rq_mode_r <= 1'b0;
                                        word_count_r <= k_r[13:2];
                                        word_index_r <= 0;
                                        row_r <= 0;
                                        b_row_addr_r <= b_base_r;
                                        c_addr_r <= c_base_r;
                                        accum_r <= 0;
                                        mac_valid_r <= 0;
                                        product_valid_r <= 0;
                                        sum_valid_r <= 0;
                                        axi_error_r <= 0;
                                        state_r <= A_ADDR;
                                    end
                                end
                                default: begin
                                    gemm_NPU_out <= 32'd1;
                                    state_r <= DONE;
                                end
                            endcase
                        end
                        default: begin
                            gemm_NPU_out <= 32'd1;
                            state_r <= DONE;
                        end
                    endcase
                end

                SCALAR: begin
                    gemm_NPU_out <= scalar_a_r + scalar_b_r + scalar_funct7_r;
                    state_r <= DONE;
                end

                A_ADDR: if (M_AXI_ARREADY) state_r <= A_DATA;
                A_DATA: if (M_AXI_RVALID) begin
                    if (M_AXI_RRESP != 2'b00) axi_error_r <= 1'b1;
                    word_index_r <= word_index_r + 12'd1;
                    if (M_AXI_RLAST) begin
                        if (word_index_r + 12'd1 == word_count_r) begin
                            word_index_r <= 0;
                            state_r <= B_ADDR;
                        end else begin
                            state_r <= A_ADDR;
                        end
                    end
                end

                BI_ADDR: if (M_AXI_ARREADY) state_r <= BI_DATA;
                BI_DATA: if (M_AXI_RVALID) begin
                    if (M_AXI_RRESP != 2'b00) axi_error_r <= 1'b1;
                    word_index_r <= word_index_r + 12'd1;
                    if (M_AXI_RLAST) begin
                        if (word_index_r + 12'd1 == word_count_r) begin
                            word_index_r <= 0;
                            word_count_r <= k_r[13:2];
                            state_r <= LA_ADDR;
                        end else begin
                            state_r <= BI_ADDR;
                        end
                    end
                end

                LA_ADDR: if (M_AXI_ARREADY) state_r <= LA_DATA;
                LA_DATA: if (M_AXI_RVALID) begin
                    if (M_AXI_RRESP != 2'b00) axi_error_r <= 1'b1;
                    word_index_r <= word_index_r + 12'd1;
                    if (M_AXI_RLAST) begin
                        if (word_index_r + 12'd1 == word_count_r) begin
                            word_index_r <= 0;
                            if (la_row_r + 6'd1 == blk_m_r) begin
                                state_r <= B_ADDR;
                            end else begin
                                la_row_r <= la_row_r + 6'd1;
                                la_row_addr_r <= la_row_addr_r +
                                                 {16'd0, blk_stride_r};
                                state_r <= LA_ADDR;
                            end
                        end else begin
                            state_r <= LA_ADDR;
                        end
                    end
                end

                B_ADDR: if (M_AXI_ARREADY) state_r <= B_DATA;
                B_DATA: begin
                    if (M_AXI_RVALID) begin
                        b_word_r <= M_AXI_RDATA;
                        mac_valid_r <= 1'b1;
                        if (M_AXI_RRESP != 2'b00) axi_error_r <= 1'b1;
                        word_index_r <= word_index_r + 12'd1;
                        if (M_AXI_RLAST) state_r <= B_FLUSH;
                    end
                end
                B_FLUSH: begin
                    if (rq_mode_r) begin
                        // Requant mode: hand the row to the requant unit (it
                        // waits for the previous row) and stream the next one.
                        if (rq_start) begin
                            if (row_r + 16'd1 == n_r) begin
                                state_r <= OB_WAIT;
                            end else begin
                                row_r <= row_r + 16'd1;
                                b_row_addr_r <= b_row_addr_r + {16'd0, k_r};
                                word_index_r <= 0;
                                state_r <= B_ADDR;
                            end
                        end else if (!mac_valid_r && !product_valid_r &&
                                     !sum_valid_r &&
                                     word_index_r != word_count_r) begin
                            state_r <= B_ADDR;
                        end
                    end else if (!mac_valid_r && !product_valid_r &&
                                 !sum_valid_r) begin
                        if (word_index_r == word_count_r) begin
                            aw_sent_r <= 0;
                            w_sent_r <= 0;
                            wb_idx_r <= 0;
                            wb_w_done_r <= 0;
                            state_r <= blk_mode_r ? WB_SEND : WRITE_SEND;
                        end else begin
                            state_r <= B_ADDR;
                        end
                    end
                end
                WRITE_SEND: begin
                    if (gemm_M_AXI_AWVALID && M_AXI_AWREADY) aw_sent_r <= 1'b1;
                    if (gemm_M_AXI_WVALID && M_AXI_WREADY) w_sent_r <= 1'b1;
                    if ((aw_sent_r || (gemm_M_AXI_AWVALID && M_AXI_AWREADY)) &&
                        (w_sent_r || (gemm_M_AXI_WVALID && M_AXI_WREADY)))
                        state_r <= WRITE_RESP;
                end
                WB_SEND: begin
                    if (gemm_M_AXI_AWVALID && M_AXI_AWREADY) aw_sent_r <= 1'b1;
                    if (gemm_M_AXI_WVALID && M_AXI_WREADY) begin
                        if (gemm_M_AXI_WLAST) wb_w_done_r <= 1'b1;
                        else wb_idx_r <= wb_idx_r + 5'd1;
                    end
                    if (aw_sent_r &&
                        (wb_w_done_r ||
                         (gemm_M_AXI_WVALID && M_AXI_WREADY && gemm_M_AXI_WLAST)))
                        state_r <= WRITE_RESP;
                end
                WRITE_RESP: if (M_AXI_BVALID) begin
                    if (M_AXI_BRESP != 2'b00) axi_error_r <= 1'b1;
                    if (row_r + 16'd1 == n_r) begin
                        gemm_NPU_out <= (axi_error_r || M_AXI_BRESP != 2'b00) ?
                                   32'd2 : 32'd0;
                        state_r <= DONE;
                    end else begin
                        row_r <= row_r + 16'd1;
                        b_row_addr_r <= b_row_addr_r + {16'd0, k_r};
                        c_addr_r <= c_addr_r + (blk_mode_r ? 32'd64 : 32'd4);
                        word_index_r <= 0;
                        accum_r <= 0;
                        state_r <= B_ADDR;
                    end
                end
                OB_WAIT: if (!rq_busy) begin
                    ob_row_r <= 0;
                    ob_row_base_r <= out_base_r;
                    ob_addr_r <= out_base_r;
                    ob_left_r <= n_r[11:2];
                    ob_word_r <= 0;
                    ob_beat_r <= 0;
                    state_r <= OB_AW;
                end
                OB_AW: if (M_AXI_AWREADY) begin
                    ob_beat_r <= 0;
                    state_r <= OB_RD;
                end
                OB_RD: state_r <= OB_W;
                OB_W: if (M_AXI_WREADY) begin
                    ob_word_r <= ob_word_r + 9'd1;
                    ob_beat_r <= ob_beat_r + 9'd1;
                    state_r <= gemm_M_AXI_WLAST ? OB_RESP : OB_RD;
                end
                OB_RESP: if (M_AXI_BVALID) begin
                    if (M_AXI_BRESP != 2'b00) axi_error_r <= 1'b1;
                    if (ob_left_r == ob_burst) begin
                        if ({1'b0, ob_row_r} + 6'd1 == blk_m_r) begin
                            gemm_NPU_out <= (axi_error_r || M_AXI_BRESP != 2'b00) ?
                                       32'd2 : 32'd0;
                            state_r <= DONE;
                        end else begin
                            ob_row_r <= ob_row_r + 5'd1;
                            ob_row_base_r <= ob_row_base_r + {16'd0, n_r};
                            ob_addr_r <= ob_row_base_r + {16'd0, n_r};
                            ob_left_r <= n_r[11:2];
                            ob_word_r <= 0;
                            state_r <= OB_AW;
                        end
                    end else begin
                        ob_addr_r <= ob_addr_r + {20'd0, ob_burst, 2'b00};
                        ob_left_r <= ob_left_r - ob_burst;
                        state_r <= OB_AW;
                    end
                end
                DONE: begin
                    gemm_NPU_done <= 1'b1;
                    state_r <= IDLE;
                end
                default: state_r <= IDLE;
            endcase
        end
    end
endmodule

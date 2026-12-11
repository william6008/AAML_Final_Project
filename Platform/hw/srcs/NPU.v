`timescale 1ns / 1ps

// One INT8 GEMM datapath shared by FullyConnected and BatchMatMul.
// A command computes C[n] = dot(A[0:K], B[n][0:K]), for N rows of B.
// Software invokes this row-oriented primitive repeatedly to form GEMM.
// A is loaded once into inferred block RAM. Each B row is streamed through
// the same four-lane MAC pipeline. All DDR reads use AXI INCR bursts.
// The AXI interface, clock, memory map, and existing scalar command are kept.
module NPU (
    input clk,
    input rst_n,
    input [31:0] rs1_i,
    input [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input NPU_start,
    output reg NPU_done,
    input [3:0] funct3_i,
    input [31:0] funct7_i,
    output reg [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output reg M_AXI_AWVALID,
    input M_AXI_AWREADY,
    output reg [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output reg M_AXI_WLAST,
    output reg M_AXI_WVALID,
    input M_AXI_WREADY,
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,
    output reg [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output reg M_AXI_ARVALID,
    input M_AXI_ARREADY,
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    localparam IDLE = 4'd0;
    localparam SCALAR = 4'd1;
    localparam A_ADDR = 4'd2;
    localparam A_DATA = 4'd3;
    localparam B_ADDR = 4'd4;
    localparam B_DATA = 4'd5;
    localparam B_FLUSH = 4'd6;
    localparam WRITE_ADDR = 4'd7;
    localparam WRITE_PREP = 4'd8;
    localparam WRITE_DATA = 4'd9;
    localparam WRITE_RESP = 4'd10;
    localparam DONE = 4'd11;

    reg [3:0] state_r;
    reg [31:0] scalar_a_r, scalar_b_r, scalar_funct7_r;
    reg [31:0] a_base_r, b_base_r, c_base_r;
    reg [31:0] b_row_addr_r, c_write_addr_r;
    reg [15:0] n_r, k_r, row_r;
    reg signed [9:0] a_offset_r, b_offset_r;
    reg [11:0] word_count_r, word_index_r;
    reg [31:0] a_words [0:2047];
    reg [31:0] a_word_r, b_word_r;
    reg mac_valid_r, product_valid_r, sum_valid_r;
    reg signed [19:0] p0_r, p1_r, p2_r, p3_r;
    reg signed [21:0] lane_sum_r;
    reg [31:0] accum_r;
    reg [31:0] c_words [0:255];
    reg [31:0] c_word_r;
    reg [8:0] c_buffer_count_r, c_write_count_r, c_write_index_r;
    reg axi_error_r;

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
    wire [31:0] next_read_addr =
        (state_r == A_ADDR ? a_base_r : b_row_addr_r) +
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
    assign M_AXI_ARLEN = safe_burst_words[7:0] - 8'd1;
    assign M_AXI_AWLEN = c_write_count_r[7:0] - 8'd1;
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
    assign M_AXI_WSTRB = 4'b1111;
    wire [10:0] c_words_to_page =
        (13'd4096 - {1'b0, c_write_addr_r[11:0]}) >> 2;
    wire [7:0] c_read_index = c_write_index_r[7:0] +
                              ((state_r == WRITE_DATA) ? 8'd1 : 8'd0);
    assign M_AXI_BREADY = (state_r == WRITE_RESP);
    assign M_AXI_RREADY = (state_r == A_DATA || state_r == B_DATA);

    always @(*) begin
        M_AXI_AWADDR = c_write_addr_r;
        M_AXI_AWVALID = (state_r == WRITE_ADDR);
        M_AXI_WDATA = c_word_r;
        M_AXI_WLAST = (c_write_index_r + 9'd1 == c_write_count_r);
        M_AXI_WVALID = (state_r == WRITE_DATA);
        M_AXI_ARADDR = next_read_addr;
        M_AXI_ARVALID = (state_r == A_ADDR || state_r == B_ADDR);
    end

    // Keep the RAM ports in a clock-only process. Vivado cannot infer BRAM
    // when the memory shares the asynchronous reset process below.
    always @(posedge clk) begin
        if (state_r == A_DATA && M_AXI_RVALID)
            a_words[word_index_r[10:0]] <= M_AXI_RDATA;
        if (state_r == B_DATA && M_AXI_RVALID)
            a_word_r <= a_words[word_index_r[10:0]];
        if (state_r == B_FLUSH && !mac_valid_r && !product_valid_r &&
            !sum_valid_r && word_index_r == word_count_r)
            c_words[c_buffer_count_r[7:0]] <= accum_r;
        if (state_r == WRITE_PREP ||
            (state_r == WRITE_DATA && M_AXI_WREADY && !M_AXI_WLAST))
            c_word_r <= c_words[c_read_index];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_r <= IDLE;
            NPU_out <= 32'd0;
            NPU_done <= 1'b0;
            scalar_a_r <= 0;
            scalar_b_r <= 0;
            scalar_funct7_r <= 0;
            a_base_r <= 0;
            b_base_r <= 0;
            c_base_r <= 0;
            b_row_addr_r <= 0;
            c_write_addr_r <= 0;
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
            c_buffer_count_r <= 0;
            c_write_count_r <= 0;
            c_write_index_r <= 0;
            axi_error_r <= 0;
        end else begin
            NPU_done <= 1'b0;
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
                IDLE: if (NPU_start) begin
                    NPU_out <= 0;
                    case (funct3_i[2:0])
                        3'd0: begin
                            scalar_a_r <= rs1_i;
                            scalar_b_r <= rs2_i;
                            scalar_funct7_r <= funct7_i;
                            state_r <= SCALAR;
                        end
                        3'd3: begin
                            case (funct7_i[2:0])
                                3'd0: begin
                                    a_base_r <= rs1_i;
                                    b_base_r <= rs2_i;
                                    state_r <= DONE;
                                end
                                3'd1: begin
                                    c_base_r <= rs1_i;
                                    n_r <= rs2_i[31:16];
                                    k_r <= rs2_i[15:0];
                                    state_r <= DONE;
                                end
                                3'd2: begin
                                    a_offset_r <= rs1_i[9:0];
                                    b_offset_r <= rs2_i[9:0];
                                    state_r <= DONE;
                                end
                                3'd3: begin
                                    if (a_base_r[1:0] != 0 ||
                                        b_base_r[1:0] != 0 ||
                                        c_base_r[1:0] != 0 ||
                                        k_r == 0 || k_r[1:0] != 0 ||
                                        k_r > 16'd8192 || n_r == 0) begin
                                        NPU_out <= 32'd1;
                                        state_r <= DONE;
                                    end else begin
                                        word_count_r <= k_r[13:2];
                                        word_index_r <= 0;
                                        row_r <= 0;
                                        b_row_addr_r <= b_base_r;
                                        c_write_addr_r <= c_base_r;
                                        c_buffer_count_r <= 0;
                                        c_write_count_r <= 0;
                                        c_write_index_r <= 0;
                                        accum_r <= 0;
                                        mac_valid_r <= 0;
                                        product_valid_r <= 0;
                                        sum_valid_r <= 0;
                                        axi_error_r <= 0;
                                        state_r <= A_ADDR;
                                    end
                                end
                                default: begin
                                    NPU_out <= 32'd1;
                                    state_r <= DONE;
                                end
                            endcase
                        end
                        default: begin
                            NPU_out <= 32'd1;
                            state_r <= DONE;
                        end
                    endcase
                end

                SCALAR: begin
                    NPU_out <= scalar_a_r + scalar_b_r + scalar_funct7_r;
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
                    if (!mac_valid_r && !product_valid_r && !sum_valid_r) begin
                        if (word_index_r == word_count_r) begin
                            c_buffer_count_r <= c_buffer_count_r + 9'd1;
                            if (c_buffer_count_r == 9'd255 ||
                                {2'b00, c_buffer_count_r} + 11'd1 ==
                                    c_words_to_page ||
                                row_r + 16'd1 == n_r) begin
                                c_write_count_r <= c_buffer_count_r + 9'd1;
                                c_write_index_r <= 0;
                                state_r <= WRITE_ADDR;
                            end else begin
                                row_r <= row_r + 16'd1;
                                b_row_addr_r <= b_row_addr_r + {16'd0, k_r};
                                word_index_r <= 0;
                                accum_r <= 0;
                                state_r <= B_ADDR;
                            end
                        end else begin
                            state_r <= B_ADDR;
                        end
                    end
                end
                WRITE_ADDR: if (M_AXI_AWREADY) state_r <= WRITE_PREP;
                WRITE_PREP: state_r <= WRITE_DATA;
                WRITE_DATA: if (M_AXI_WREADY) begin
                    if (M_AXI_WLAST) state_r <= WRITE_RESP;
                    else begin
                        c_write_index_r <= c_write_index_r + 9'd1;
                    end
                end
                WRITE_RESP: if (M_AXI_BVALID) begin
                    if (M_AXI_BRESP != 2'b00) axi_error_r <= 1'b1;
                    if (row_r + 16'd1 == n_r) begin
                        NPU_out <= (axi_error_r || M_AXI_BRESP != 2'b00) ?
                                   32'd2 : 32'd0;
                        state_r <= DONE;
                    end else begin
                        row_r <= row_r + 16'd1;
                        b_row_addr_r <= b_row_addr_r + {16'd0, k_r};
                        c_write_addr_r <= c_write_addr_r +
                                          {21'd0, c_write_count_r, 2'b00};
                        c_buffer_count_r <= 0;
                        word_index_r <= 0;
                        accum_r <= 0;
                        state_r <= B_ADDR;
                    end
                end
                DONE: begin
                    NPU_done <= 1'b1;
                    state_r <= IDLE;
                end
                default: state_r <= IDLE;
            endcase
        end
    end
endmodule

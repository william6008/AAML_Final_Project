`timescale 1ns / 1ps

// INT8 vector and broadcast operations over the existing 32-bit AXI port.
// A tile uses two input burst buffers and one output buffer. Only complete
// operations are reported to the CPU, after the last AXI write response.
// Tiles are up to 1 KiB (256-beat bursts) so the DDR latency of each burst is
// paid once per KiB. Binary operations on word-aligned streams run four lanes
// (one 32-bit word per cycle); other cases use one byte per cycle.
module bert_vector (
    input clk, rst_n, start,
    input [6:0] command,
    input [31:0] rs1, rs2,
    output reg done,
    output reg [31:0] status,
    output [31:0] araddr,
    output [7:0] arlen,
    output arvalid,
    input arready,
    input [31:0] rdata,
    input [1:0] rresp,
    input rvalid, rlast,
    output rready,
    output [31:0] awaddr,
    output [7:0] awlen,
    output awvalid,
    input awready,
    output [31:0] wdata,
    output [3:0] wstrb,
    output wvalid, wlast,
    input wready,
    input [1:0] bresp,
    input bvalid,
    output bready
);
    localparam IDLE=4'd0, SETUP=4'd1, READ_A=4'd2, GET_A=4'd3,
               READ_B=4'd4, GET_B=4'd5, COMPUTE=4'd6, WRITE_ADDR=4'd7,
               WRITE_DATA=4'd8, WRITE_RESPONSE=4'd9, DONE=4'd10,
               INDEX_ADDR=5'd11, INDEX_DATA=5'd12, INDEX_SELECT=5'd13,
               LUT_ADDR=5'd14, LUT_DATA=5'd15, MEAN_WAIT=5'd16,
               SOFT_STORE=5'd17, SOFT_SUM=5'd18, SOFT_RECIP=5'd19,
               SOFT_WAIT=5'd20, SOFT_OUTPUT=5'd21, MEAN_READ=5'd22, MEAN_COMPARE=5'd23, TILE_PLAN=5'd24;
    localparam BINARY=3'd0, COPY=3'd1, TRANSPOSE=3'd2, GATHER=3'd3, LOOKUP=3'd4, MEAN=3'd5, SOFTMAX=3'd6, MEAN_QUANT=3'd7;
    localparam [15:0] TILE_BYTES = 16'd1024;
    reg [4:0] state;
    reg [2:0] mode;
    reg [15:0] groups, group_stride, groups_left;
    reg [31:0] a_group, gather_limit, gather_addr, index_value;
    reg [31:0] a_base, b_base, c_base;
    reg [15:0] rows, cols, a_stride, b_stride;
    reg [1:0] operation;
    reg a_increment, b_increment;
    reg signed [31:0] a_offset, b_offset, output_offset;
    reg signed [31:0] a_multiplier, b_multiplier, output_multiplier;
    reg signed [7:0] minimum, maximum;
    reg [4:0] left_shift, a_shift, b_shift, output_shift;

    reg [31:0] a_row, b_row, a_tile, b_tile, c_tile;
    reg [15:0] rows_left, cols_left, planned_bytes;
    reg [10:0] byte_count, input_byte, output_byte;
    reg [8:0] a_beats, b_beats, c_beats;
    reg [8:0] bus_word;
    reg [31:0] a_buffer [0:255];
    reg [31:0] b_buffer [0:255];
    // Output buffer, one array per byte lane (byte writes, word reads).
    reg [7:0] c_buffer0 [0:255];
    reg [7:0] c_buffer1 [0:255];
    reg [7:0] c_buffer2 [0:255];
    reg [7:0] c_buffer3 [0:255];
    reg [31:0] lookup_table [0:255];
    reg signed [7:0] soft_row [0:127];
    reg signed [31:0] soft_exp [0:127];
    reg signed [7:0] soft_max;
    reg [7:0] soft_index, soft_out_index, soft_store_index;
    reg [2:0] soft_pipe_valid;
    reg signed [7:0] soft_input;
    reg [7:0] soft_distance;
    reg signed [31:0] soft_exp_value;
    wire soft_issue = state == SOFT_SUM && {8'd0,soft_index} < cols;
    reg [31:0] soft_sum;
    reg [7:0] mean_best, mean_trial, mean_byte;
    reg signed [31:0] mean_threshold;
    wire [7:0] mean_candidate = mean_best | mean_trial;
    wire [7:0] mean_next = mean_result >= mean_threshold ? mean_candidate : mean_best;
    wire [31:0] soft_accum_term = {12'd0,soft_exp_value[31:12]} +
                                 {31'd0,soft_exp_value[11]};
    wire soft_recip_done;
    wire signed [31:0] soft_scale;
    wire [4:0] soft_shift;
    wire soft_valid;
    wire [7:0] soft_result;
    bert_softmax_reciprocal reciprocal (
        .clk(clk), .rst_n(rst_n), .start(state == SOFT_RECIP),
        .sum(soft_sum), .done(soft_recip_done), .scale(soft_scale), .output_shift(soft_shift)
    );

    function [15:0] min16;
        input [15:0] a,b;
        begin min16 = a < b ? a : b; end
    endfunction

    wire mean_reduce = mode == MEAN || mode == MEAN_QUANT;
    wire a_sequential = mode != BINARY || a_increment;
    wire matching_alignment = a_tile[1:0] == c_tile[1:0];
    wire direct_copy = (mode == COPY || mode == TRANSPOSE || mode == GATHER) &&
                       matching_alignment;

    wire [15:0] a_page_room = 16'd4096 - {4'd0,a_tile[11:0]};
    wire [15:0] b_page_room = 16'd4096 - {4'd0,b_tile[11:0]};
    wire [15:0] c_page_room = (mean_reduce || mode == SOFTMAX) ? TILE_BYTES : 16'd4096 - {4'd0,c_tile[11:0]};
    // 1024 bytes need 256 beats only when the stream starts on a word.
    wire [15:0] tile_limit =
        ((a_sequential && a_tile[1:0] != 0) || (b_increment && b_tile[1:0] != 0) ||
         c_tile[1:0] != 0) ? TILE_BYTES - 16'd4 : TILE_BYTES;
    wire [15:0] next_tile_bytes = min16(
        min16(min16(cols_left, tile_limit), c_page_room),
        min16(a_sequential ? a_page_room : TILE_BYTES,
              mode == BINARY && b_increment ? b_page_room : TILE_BYTES));

    wire [10:0] a_byte = {9'd0,a_tile[1:0]} + (a_sequential ? input_byte : 11'd0);
    wire [10:0] b_byte = {9'd0,b_tile[1:0]} + (b_increment ? input_byte : 11'd0);
    wire [10:0] c_byte = {9'd0,c_tile[1:0]} + output_byte;
    wire [31:0] a_word = a_buffer[a_byte[9:2]];
    wire [31:0] b_word = b_buffer[b_byte[9:2]];
    wire signed [7:0] a_value = a_word[{a_byte[1:0],3'b000} +: 8];
    wire signed [7:0] b_value = b_word[{b_byte[1:0],3'b000} +: 8];
    // Four lanes: every incrementing stream starts on a word, so lane i reads
    // byte i of the current word; a broadcast stream repeats its one byte.
    wire wide = mode == BINARY && (!a_increment || a_tile[1:0] == 0) &&
                (!b_increment || b_tile[1:0] == 0) && c_tile[1:0] == 0;
    wire [10:0] lane_step = wide ? 11'd4 : 11'd1;
    wire lane_in = state == COMPUTE && input_byte < byte_count;
    wire lane_out;
    wire [7:0] value;
    bert_softmax_quantize soft_quantize (
        .clk(clk), .rst_n(rst_n), .in_valid(lane_in && mode == SOFTMAX),
        .exponent(soft_exp[soft_out_index[6:0]]), .scale(soft_scale),
        .shift(soft_shift), .out_valid(soft_valid), .result(soft_result)
    );
    wire store_valid = mode == BINARY ? lane_out : mode == SOFTMAX ? soft_valid : lane_in;
    wire [31:0] table_word = lookup_table[a_value[7:2]];
    wire [7:0] lut_result = table_word[{a_value[1:0],3'b000} +: 8];
    wire [7:0] store_byte = mode == BINARY ? value :
                            mode == LOOKUP ? lut_result :
                            mode == SOFTMAX ? soft_result : a_value;

    // Register the lane operands: the buffer read and byte select would
    // otherwise share one cycle with the lane's offset add and DSP inputs.
    reg binary_in_r, wide_in_r;
    reg [7:0] lane_x_r [0:3];
    reg [7:0] lane_y_r [0:3];
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            binary_in_r <= 0; wide_in_r <= 0;
        end else begin
            binary_in_r <= lane_in && mode == BINARY;
            wide_in_r <= lane_in && wide;
        end
    integer li;
    always @(posedge clk) begin
        lane_x_r[0] <= a_value;
        lane_y_r[0] <= b_value;
        for (li = 1; li < 4; li = li + 1) begin
            lane_x_r[li] <= a_increment ? a_word[8*li +: 8] : a_value;
            lane_y_r[li] <= b_increment ? b_word[8*li +: 8] : b_value;
        end
    end
    bert_binary_lane arithmetic (
        .clk(clk), .rst_n(rst_n), .in_valid(binary_in_r), .operation(operation),
        .x(lane_x_r[0]), .y(lane_y_r[0]), .x_offset(a_offset), .y_offset(b_offset),
        .out_offset(output_offset), .x_multiplier(a_multiplier), .y_multiplier(b_multiplier),
        .out_multiplier(output_multiplier), .left_shift(left_shift),
        .x_right_shift(a_shift), .y_right_shift(b_shift), .out_right_shift(output_shift),
        .minimum(minimum), .maximum(maximum), .out_valid(lane_out), .result(value)
    );
    wire [7:0] wide_value [1:3];
    genvar wl;
    generate
        for (wl=1; wl<4; wl=wl+1) begin : wide_lane
            bert_binary_lane arithmetic (
                .clk(clk), .rst_n(rst_n), .in_valid(wide_in_r), .operation(operation),
                .x(lane_x_r[wl]), .y(lane_y_r[wl]),
                .x_offset(a_offset), .y_offset(b_offset),
                .out_offset(output_offset), .x_multiplier(a_multiplier), .y_multiplier(b_multiplier),
                .out_multiplier(output_multiplier), .left_shift(left_shift),
                .x_right_shift(a_shift), .y_right_shift(b_shift), .out_right_shift(output_shift),
                .minimum(minimum), .maximum(maximum), .out_valid(), .result(wide_value[wl])
            );
        end
    endgenerate

    assign arvalid = state == READ_A || state == READ_B || state == INDEX_ADDR || state == LUT_ADDR;
    assign araddr = state == LUT_ADDR ? b_base : state == INDEX_ADDR ? gather_addr : state == READ_A ? {a_tile[31:2],2'b0} : {b_tile[31:2],2'b0};
    assign arlen = state == LUT_ADDR ? (mode == SOFTMAX || mode == MEAN_QUANT ? 8'd255 : 8'd63) : state == INDEX_ADDR ? 8'd0 : (state == READ_A ? a_beats[7:0] : b_beats[7:0]) - 8'd1;
    assign rready = state == GET_A || state == GET_B || state == INDEX_DATA || state == LUT_DATA;
    assign awaddr = {c_tile[31:2],2'b0};
    assign awlen = c_beats[7:0] - 8'd1;
    assign awvalid = state == WRITE_ADDR;
    assign wvalid = state == WRITE_DATA;
    assign wlast = bus_word + 9'd1 == c_beats;
    assign wdata = mode == MEAN ? mean_result :
                   mode == MEAN_QUANT ? {4{mean_byte}} :
                   direct_copy ? a_buffer[bus_word[7:0]] :
                   {c_buffer3[bus_word[7:0]], c_buffer2[bus_word[7:0]],
                    c_buffer1[bus_word[7:0]], c_buffer0[bus_word[7:0]]};
    assign bready = state == WRITE_RESPONSE;

    wire [10:0] w_first_byte = {1'b0,bus_word[7:0],2'b0};
    wire [10:0] w_end = {9'd0,c_tile[1:0]} + byte_count;
    wire [10:0] a_first_byte = {1'b0,bus_word[7:0],2'b0};
    wire [10:0] a_end_byte = {9'd0,a_tile[1:0]} + byte_count;
    wire [3:0] mean_keep;
    wire signed [31:0] mean_result;
    wire mean_valid;
    bert_row_sum reduction (
        .clk(clk), .rst_n(rst_n), .clear(state == IDLE),
        .in_valid(state == GET_A && mean_reduce && rvalid),
        .in_last(rlast && cols_left == {5'd0,byte_count}),
        .word(rdata), .keep(mean_keep), .out_valid(mean_valid), .result(mean_result)
    );

    genvar lane;
    generate
        for (lane=0; lane<4; lane=lane+1) begin : write_mask
            wire [10:0] byte_position = w_first_byte + lane;
            wire [10:0] input_position = a_first_byte + lane;
            assign mean_keep[lane] = input_position >= {9'd0,a_tile[1:0]} && input_position < a_end_byte;
            assign wstrb[lane] = mode == MEAN || (mode == MEAN_QUANT ?
                lane == c_tile[1:0] : byte_position >= {9'd0,c_tile[1:0]} && byte_position < w_end);
        end
    endgenerate

    always @(posedge clk) begin
        if (state == GET_A && rvalid) a_buffer[bus_word[7:0]] <= rdata;
        if (state == GET_B && rvalid) b_buffer[bus_word[7:0]] <= rdata;
        if (state == LUT_DATA && rvalid) lookup_table[bus_word[7:0]] <= rdata;
        if (state == SOFT_STORE) soft_row[soft_index[6:0]] <= a_value;
        if (soft_issue) soft_input <= soft_row[soft_index[6:0]];
        if (soft_pipe_valid[0]) soft_distance <= soft_max - soft_input;
        if (soft_pipe_valid[1]) soft_exp_value <= lookup_table[soft_distance];
        if (soft_pipe_valid[2]) soft_exp[soft_store_index[6:0]] <= soft_exp_value;
        if (state == MEAN_READ) mean_threshold <= lookup_table[mean_candidate];
        if (state == COMPUTE && store_valid) begin
            if (wide) begin
                c_buffer0[c_byte[9:2]] <= value;
                c_buffer1[c_byte[9:2]] <= wide_value[1];
                c_buffer2[c_byte[9:2]] <= wide_value[2];
                c_buffer3[c_byte[9:2]] <= wide_value[3];
            end else begin
                if (c_byte[1:0] == 2'd0) c_buffer0[c_byte[9:2]] <= store_byte;
                if (c_byte[1:0] == 2'd1) c_buffer1[c_byte[9:2]] <= store_byte;
                if (c_byte[1:0] == 2'd2) c_buffer2[c_byte[9:2]] <= store_byte;
                if (c_byte[1:0] == 2'd3) c_buffer3[c_byte[9:2]] <= store_byte;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            soft_max <= -8'sd128; soft_index <= 0; soft_out_index <= 0; soft_sum <= 0;
            soft_pipe_valid <= 0; soft_store_index <= 0;
            mean_best <= 0; mean_trial <= 0; mean_byte <= 0;
            mode <= BINARY;
            groups <= 0; groups_left <= 0; group_stride <= 0; a_group <= 0;
            gather_addr <= 0; gather_limit <= 0; index_value <= 0;
            done <= 0;
            status <= 0;
            a_base <= 0; b_base <= 0; c_base <= 0;
            rows <= 0; cols <= 0; a_stride <= 0; b_stride <= 0;
            operation <= 0; a_increment <= 0; b_increment <= 0;
            a_offset <= 0; b_offset <= 0; output_offset <= 0;
            a_multiplier <= 0; b_multiplier <= 0; output_multiplier <= 0;
            minimum <= 0; maximum <= 0;
            left_shift <= 0; a_shift <= 0; b_shift <= 0; output_shift <= 0;
            a_row <= 0; b_row <= 0; a_tile <= 0; b_tile <= 0; c_tile <= 0;
            rows_left <= 0; cols_left <= 0; planned_bytes <= 0;
            byte_count <= 0; input_byte <= 0; output_byte <= 0;
            a_beats <= 0; b_beats <= 0; c_beats <= 0; bus_word <= 0;
        end else begin
            done <= 0;
            soft_pipe_valid <= {soft_pipe_valid[1:0],soft_issue};
            case (state)
                IDLE: if (start) begin
                    status <= 0;
                    state <= DONE;
                    case (command)
                        0: begin a_base <= rs1; b_base <= rs2; end
                        1: begin c_base <= rs1; rows <= rs2[31:16]; cols <= rs2[15:0]; end
                        2: begin
                            a_stride <= rs1[31:16]; b_stride <= rs1[15:0];
                            {b_increment,a_increment,operation} <= rs2[3:0];
                        end
                        3: begin
                            a_offset <= {{16{rs1[31]}},rs1[31:16]};
                            b_offset <= {{16{rs1[15]}},rs1[15:0]};
                            output_offset <= {{24{rs2[15]}},rs2[15:8]};
                            minimum <= rs2[23:16]; maximum <= rs2[31:24];
                            left_shift <= rs2[4:0];
                        end
                        4: begin a_multiplier <= rs1; b_multiplier <= rs2; end
                        5: begin
                            output_multiplier <= rs1;
                            {output_shift,b_shift,a_shift} <= rs2[14:0];
                        end
                        9: begin
                            groups <= rs1[31:16]; group_stride <= rs1[15:0];
                            gather_limit <= rs2;
                        end
                        6, 7, 8, 10, 11, 12, 13, 14: begin
                            if (rows == 0 || cols == 0 || (command == 8 && groups == 0) ||
                                (command == 10 && (b_base[1:0] != 0 || gather_limit == 0)) ||
                                (command == 11 && b_base[7:0] != 0) ||
                                (command == 12 && c_base[1:0] != 0) ||
                                (command == 13 && (b_base[9:0] != 0 || cols > 128)) ||
                                (command == 14 && b_base[9:0] != 0)) status <= 1;
                            else begin
                                case (command)
                                    6: mode <= BINARY;
                                    7: mode <= COPY;
                                    8: mode <= TRANSPOSE;
                                    10: mode <= GATHER;
                                    11: mode <= LOOKUP;
                                    12: mode <= MEAN;
                                    13: mode <= SOFTMAX;
                                    default: mode <= MEAN_QUANT;
                                endcase
                                groups_left <= command == 8 ? groups : 16'd1;
                                a_group <= a_base;
                                gather_addr <= b_base;
                                a_row <= a_base; b_row <= b_base;
                                a_tile <= a_base; b_tile <= b_base; c_tile <= c_base;
                                rows_left <= rows; cols_left <= cols;
                                bus_word <= 0;
                                soft_max <= -8'sd128; soft_index <= 0; soft_out_index <= 0;
                                state <= command == 11 || command == 13 || command == 14 ? LUT_ADDR :
                                         command == 10 ? INDEX_ADDR : TILE_PLAN;
                            end
                        end
                        default: status <= 1;
                    endcase
                end
                TILE_PLAN: begin
                    planned_bytes <= next_tile_bytes;
                    state <= SETUP;
                end
                SETUP: begin
                    byte_count <= planned_bytes[10:0];
                    a_beats <= a_sequential ? ((planned_bytes + {14'd0,a_tile[1:0]} + 16'd3) >> 2) : 9'd1;
                    b_beats <= b_increment ? ((planned_bytes + {14'd0,b_tile[1:0]} + 16'd3) >> 2) : 9'd1;
                    c_beats <= mean_reduce ? 9'd1 :
                               (planned_bytes + {14'd0,c_tile[1:0]} + 16'd3) >> 2;
                    bus_word <= 0;
                    state <= READ_A;
                end
                LUT_ADDR: if (arready) state <= LUT_DATA;
                LUT_DATA: if (rvalid) begin
                    if (rresp != 0) status <= 2;
                    bus_word <= bus_word + 9'd1;
                    if (rlast) state <= (status != 0 || rresp != 0) ? DONE : TILE_PLAN;
                end
                INDEX_ADDR: if (arready) state <= INDEX_DATA;
                INDEX_DATA: if (rvalid) begin
                    if (rresp != 0 || !rlast) begin
                        status <= 2; state <= DONE;
                    end else if (rdata >= gather_limit) begin
                        status <= 1; state <= DONE;
                    end else begin
                        index_value <= rdata;
                        state <= INDEX_SELECT;
                    end
                end
                INDEX_SELECT: begin
                    a_tile <= a_base + index_value * {16'd0,cols};
                    state <= TILE_PLAN;
                end
                READ_A: if (arready) state <= GET_A;
                GET_A: if (rvalid) begin
                    if (rresp != 0) status <= 2;
                    bus_word <= bus_word + 9'd1;
                    if (rlast) begin
                        bus_word <= 0;
                        input_byte <= 0; output_byte <= 0;
                        if (status != 0 || rresp != 0) state <= DONE;
                        else if (mode == BINARY) state <= READ_B;
                        else if (mode == SOFTMAX) state <= SOFT_STORE;
                        else if (mean_reduce) begin
                            if (cols_left == {5'd0,byte_count}) state <= MEAN_WAIT;
                            else begin
                                a_tile <= a_tile + {21'd0,byte_count};
                                cols_left <= cols_left - {5'd0,byte_count};
                                state <= TILE_PLAN;
                            end
                        end else state <= direct_copy ? WRITE_ADDR : COMPUTE;
                    end
                end
                READ_B: if (arready) state <= GET_B;
                GET_B: if (rvalid) begin
                    if (rresp != 0) status <= 2;
                    bus_word <= bus_word + 9'd1;
                    if (rlast) begin
                        input_byte <= 0; output_byte <= 0; bus_word <= 0;
                        state <= (status != 0 || rresp != 0) ? DONE : COMPUTE;
                    end
                end
                SOFT_STORE: begin
                    if (a_value > soft_max) soft_max <= a_value;
                    soft_index <= soft_index + 8'd1;
                    input_byte <= input_byte + 11'd1;
                    if (input_byte + 11'd1 == byte_count) begin
                        if (cols_left == {5'd0,byte_count}) begin
                            soft_index <= 0;
                            soft_store_index <= 0;
                            soft_sum <= 0;
                            cols_left <= cols;
                            state <= SOFT_SUM;
                        end else begin
                            a_tile <= a_tile + {21'd0,byte_count};
                            cols_left <= cols_left - {5'd0,byte_count};
                            state <= TILE_PLAN;
                        end
                    end
                end
                SOFT_SUM: begin
                    if (soft_issue) soft_index <= soft_index + 8'd1;
                    if (soft_pipe_valid[2]) begin
                        soft_sum <= soft_sum + soft_accum_term;
                        soft_store_index <= soft_store_index + 8'd1;
                        if ({8'd0,soft_store_index} + 16'd1 == cols) state <= SOFT_RECIP;
                    end
                end
                SOFT_RECIP: state <= SOFT_WAIT;
                SOFT_WAIT: if (soft_recip_done) state <= SOFT_OUTPUT;
                SOFT_OUTPUT: begin
                    byte_count <= min16(cols_left,16'd4096 - {4'd0,c_tile[11:0]});
                    c_beats <= (min16(cols_left,16'd4096 - {4'd0,c_tile[11:0]}) +
                                {14'd0,c_tile[1:0]} + 16'd3) >> 2;
                    bus_word <= 0;
                    input_byte <= 0;
                    output_byte <= 0;
                    state <= COMPUTE;
                end
                COMPUTE: begin
                    if (mode == LOOKUP && lane_in && a_value < minimum) begin
                        status <= 1;
                        state <= DONE;
                    end else begin
                        if (lane_in) begin
                            input_byte <= input_byte + lane_step;
                            if (mode == SOFTMAX) soft_out_index <= soft_out_index + 8'd1;
                        end
                        if (store_valid) begin
                            output_byte <= output_byte + lane_step;
                            if (output_byte + lane_step >= byte_count) state <= WRITE_ADDR;
                        end
                    end
                end
                MEAN_WAIT: if (mean_valid) begin
                    if (mode == MEAN_QUANT) begin
                        mean_best <= 0;
                        mean_trial <= 8'd128;
                        state <= MEAN_READ;
                    end else state <= WRITE_ADDR;
                end
                MEAN_READ: state <= MEAN_COMPARE;
                MEAN_COMPARE: begin
                    mean_best <= mean_next;
                    mean_trial <= mean_trial >> 1;
                    if (mean_trial == 8'd1) begin
                        mean_byte <= mean_next ^ 8'h80;
                        state <= WRITE_ADDR;
                    end else state <= MEAN_READ;
                end
                WRITE_ADDR: if (awready) state <= WRITE_DATA;
                WRITE_DATA: if (wready) begin
                    bus_word <= bus_word + 9'd1;
                    if (wlast) state <= WRITE_RESPONSE;
                end
                WRITE_RESPONSE: if (bvalid) begin
                    if (bresp != 0) begin
                        status <= 2;
                        state <= DONE;
                    end else if (cols_left == {5'd0,byte_count}) begin
                        if (rows_left == 16'd1 && groups_left == 16'd1) state <= DONE;
                        else begin
                            c_tile <= c_tile + (mode == MEAN ? 32'd4 : mode == MEAN_QUANT ? 32'd1 : {21'd0,byte_count});
                            cols_left <= cols;
                            if (rows_left == 16'd1) begin
                                groups_left <= groups_left - 16'd1;
                                rows_left <= rows;
                                a_group <= a_group + {16'd0,group_stride};
                                a_row <= a_group + {16'd0,group_stride};
                                a_tile <= a_group + {16'd0,group_stride};
                            end else begin
                                rows_left <= rows_left - 16'd1;
                                a_row <= a_row + {16'd0,a_stride};
                                b_row <= b_row + {16'd0,b_stride};
                                a_tile <= a_row + {16'd0,a_stride};
                                b_tile <= b_row + {16'd0,b_stride};
                            end
                            gather_addr <= gather_addr + 32'd4;
                            soft_index <= 0; soft_out_index <= 0; soft_max <= -8'sd128;
                            state <= mode == GATHER ? INDEX_ADDR : TILE_PLAN;
                        end
                    end else begin
                        cols_left <= cols_left - {5'd0,byte_count};
                        if (a_sequential) a_tile <= a_tile + {21'd0,byte_count};
                        if (b_increment) b_tile <= b_tile + {21'd0,byte_count};
                        c_tile <= c_tile + {21'd0,byte_count};
                        state <= mode == SOFTMAX ? SOFT_OUTPUT : TILE_PLAN;
                    end
                end
                DONE: begin done <= 1; state <= IDLE; end
                default: state <= IDLE;
            endcase
        end
    end
endmodule

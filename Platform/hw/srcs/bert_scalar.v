`timescale 1ns / 1ps

// BERT's scalar conversions. The floating results are IEEE binary32 words.
// Quantize searches breakpoints derived with the TFLM rounding rule.
module bert_scalar (
    input clk, rst_n, start,
    input [6:0] command,
    input [31:0] rs1, rs2,
    output reg done,
    output reg [31:0] result
);
    localparam IDLE=3'd0, NORMALIZE=3'd1, ROUND=3'd2,
               LUT_READ=3'd3, LUT_COMPARE=3'd4, DONE=3'd5;
    reg [2:0] state;
    reg [31:0] magnitude, normalized;
    reg sign;
    reg [7:0] exponent_bias, exponent;
    reg [31:0] float_key;
    reg [7:0] best, trial;
    reg [31:0] breakpoints [0:255];
    reg [31:0] breakpoint;

    function [4:0] leading_zeros;
        input [31:0] x;
        reg [31:0] data;
        begin
            leading_zeros[4] = x[31:16] == 0;
            data = leading_zeros[4] ? x << 16 : x;
            leading_zeros[3] = data[31:24] == 0;
            if (leading_zeros[3]) data = data << 8;
            leading_zeros[2] = data[31:28] == 0;
            if (leading_zeros[2]) data = data << 4;
            leading_zeros[1] = data[31:30] == 0;
            if (leading_zeros[1]) data = data << 2;
            leading_zeros[0] = data[31] == 0;
        end
    endfunction

    wire [4:0] zeros = leading_zeros(magnitude);
    wire [31:0] abs_input = rs1[31] ? 32'd0 - rs1 : rs1;
    wire [7:0] mul_input = abs_input[7:0];
    wire [23:0] f32_mantissa = {1'b1,rs2[22:0]};
    wire round_up = normalized[7] && ((|normalized[6:0]) || normalized[8]);
    wire [23:0] fraction = {1'b0,normalized[30:8]} + {23'd0,round_up};
    wire [7:0] rounded_exponent = exponent + {7'd0,fraction[23]};
    wire [7:0] candidate = best | trial;
    wire [7:0] next_best = float_key >= breakpoint ? candidate : best;

    always @(posedge clk) begin
        if (state == IDLE && start && command == 2)
            breakpoints[rs1[7:0]] <= rs2;
        if (state == LUT_READ) breakpoint <= breakpoints[candidate];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            done <= 0;
            result <= 0;
            magnitude <= 0;
            normalized <= 0;
            sign <= 0;
            exponent_bias <= 0;
            exponent <= 0;
            float_key <= 0;
            best <= 0;
            trial <= 0;
        end else begin
            done <= 0;
            case (state)
                IDLE: if (start) begin
                    case (command)
                        0: begin
                            magnitude <= abs_input;
                            sign <= rs1[31];
                            exponent_bias <= 127;
                            state <= NORMALIZE;
                        end
                        1: begin
                            magnitude <= mul_input * f32_mantissa;
                            sign <= rs1[31] ^ rs2[31];
                            exponent_bias <= rs2[30:23] - 8'd23;
                            state <= NORMALIZE;
                        end
                        3: begin
                            float_key <= rs1[31] ? ~rs1 : rs1 ^ 32'h80000000;
                            best <= 0;
                            trial <= 8'd128;
                            state <= LUT_READ;
                        end
                        default: begin result <= 0; state <= DONE; end
                    endcase
                end
                NORMALIZE: begin
                    normalized <= magnitude << zeros;
                    exponent <= exponent_bias + 8'd31 - {3'd0,zeros};
                    state <= ROUND;
                end
                ROUND: begin
                    result <= magnitude == 0 ? 32'd0 : {sign,rounded_exponent,fraction[22:0]};
                    state <= DONE;
                end
                LUT_READ: state <= LUT_COMPARE;
                LUT_COMPARE: begin
                    best <= next_best;
                    trial <= trial >> 1;
                    if (trial == 8'd1) begin
                        result <= {24'd0,next_best ^ 8'h80};
                        state <= DONE;
                    end else state <= LUT_READ;
                end
                DONE: begin done <= 1; state <= IDLE; end
                default: state <= IDLE;
            endcase
        end
    end
endmodule

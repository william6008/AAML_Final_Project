`timescale 1ns / 1ps

// TFLM's GetReciprocal for a positive sum in Q12.19. One signed DSP
// multiplier runs the same three Newton iterations as gemmlowp.
module bert_softmax_reciprocal (
    input clk, rst_n, start,
    input [31:0] sum,
    output reg done,
    output reg signed [31:0] scale,
    output reg [4:0] output_shift
);
    localparam IDLE=3'd0, COUNT_ZEROS=3'd1, NORMALIZE=3'd2,
               MULTIPLY=3'd3, ROUND_PRODUCT=3'd4, ITERATE=3'd5, FINISH=3'd6;
    localparam INITIAL_PRODUCT=2'd0, DX_PRODUCT=2'd1, ERROR_PRODUCT=2'd2;
    reg [2:0] state;
    reg [1:0] phase, iterations;
    reg [31:0] input_sum;
    reg [4:0] zeros;
    reg signed [31:0] denominator, estimate, high;
    reg signed [31:0] mul_a, mul_b;
    reg signed [63:0] product;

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

    wire [31:0] normalized = input_sum << zeros;
    // (normalized - 2^31 + (2^31-1) + 1) / 2
    wire signed [31:0] half_denom = $signed(normalized >> 1);
    wire signed [31:0] first_estimate = 32'sd1515870810 + high;
    wire signed [31:0] correction =
        high > 32'sd536870911 ? 32'sh7fffffff :
        high < -32'sd536870912 ? 32'sh80000000 : high <<< 2;
    wire signed [31:0] next_estimate = estimate + correction;
    wire signed [31:0] error_term = 32'sd536870912 - high;

    always @(posedge clk)
        if (state == MULTIPLY) product <= mul_a * mul_b;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            phase <= INITIAL_PRODUCT;
            done <= 0;
            iterations <= 0;
            input_sum <= 0;
            zeros <= 0;
            denominator <= 0;
            estimate <= 0;
            high <= 0;
            mul_a <= 0;
            mul_b <= 0;
            scale <= 0;
            output_shift <= 0;
        end else begin
            done <= 0;
            case (state)
                IDLE: if (start) begin
                    input_sum <= sum;
                    state <= COUNT_ZEROS;
                end
                COUNT_ZEROS: begin
                    zeros <= leading_zeros(input_sum);
                    state <= NORMALIZE;
                end
                NORMALIZE: begin
                    denominator <= half_denom;
                    output_shift <= 6'd35 - {1'b0,zeros};
                    iterations <= 0;
                    mul_a <= half_denom;
                    mul_b <= -32'sd1010580540;
                    phase <= INITIAL_PRODUCT;
                    state <= MULTIPLY;
                end
                MULTIPLY: state <= ROUND_PRODUCT;
                ROUND_PRODUCT: begin
                    high <= (product + 64'sd1073741824) >>> 31;
                    state <= ITERATE;
                end
                ITERATE: case (phase)
                    INITIAL_PRODUCT: begin
                        estimate <= first_estimate;
                        mul_a <= denominator;
                        mul_b <= first_estimate;
                        phase <= DX_PRODUCT;
                        state <= MULTIPLY;
                    end
                    DX_PRODUCT: begin
                        mul_a <= estimate;
                        mul_b <= error_term;
                        phase <= ERROR_PRODUCT;
                        state <= MULTIPLY;
                    end
                    ERROR_PRODUCT: begin
                        estimate <= next_estimate;
                        if (iterations == 2) state <= FINISH;
                        else begin
                            iterations <= iterations + 2'd1;
                            mul_a <= denominator;
                            mul_b <= next_estimate;
                            phase <= DX_PRODUCT;
                            state <= MULTIPLY;
                        end
                    end
                    default: state <= IDLE;
                endcase
                FINISH: begin
                    scale <= estimate > 32'sd1073741823 ? 32'sh7fffffff : estimate <<< 1;
                    done <= 1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule

module bert_softmax_quantize (
    input clk, rst_n, in_valid,
    input signed [31:0] exponent, scale,
    input [4:0] shift,
    output out_valid,
    output reg [7:0] result
);
    reg [1:0] valid;
    reg signed [63:0] product;
    // Both factors are nonnegative Q0.31.
    wire [31:0] high = (product + 64'sd1073741824) >>> 31;
    wire [31:0] nudge = (32'd1 << shift) >> 1;
    wire [31:0] rounded = (high + nudge) >> shift;
    assign out_valid = valid[1];

    always @(posedge clk or negedge rst_n)
        if (!rst_n) valid <= 0;
        else valid <= {valid[0],in_valid};

    always @(posedge clk) begin
        if (in_valid) product <= exponent * scale;
        if (valid[0]) result <= rounded > 255 ? 8'h7f : rounded[7:0] ^ 8'h80;
    end
endmodule

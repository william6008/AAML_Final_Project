`timescale 1ns / 1ps

// The command keeps quantization fields stable until the pipeline drains.
module bert_binary_lane (
    input clk, rst_n, in_valid,
    input [1:0] operation,
    input signed [7:0] x, y,
    input signed [31:0] x_offset, y_offset, out_offset,
    input signed [31:0] x_multiplier, y_multiplier, out_multiplier,
    input [4:0] left_shift, x_right_shift, y_right_shift, out_right_shift,
    input signed [7:0] minimum, maximum,
    output out_valid,
    output reg signed [7:0] result
);
    localparam ADD = 2'd0, SUB = 2'd1, MUL = 2'd2, SQDIFF = 2'd3;

    function signed [31:0] round_scale;
        input signed [63:0] product;
        input [4:0] shift;
        reg signed [31:0] high;
        reg [31:0] mask, remainder_value, threshold;
        begin
            high = (product + 64'sd1073741824) >>> 31;
            mask = (32'd1 << shift) - 32'd1;
            remainder_value = high & mask;
            threshold = (mask >> 1) + {31'd0, high[31]};
            round_scale = (high >>> shift) + $signed({31'd0, remainder_value > threshold});
        end
    endfunction

    wire signed [31:0] x_unscaled = x_offset + {{24{x[7]}}, x};
    wire signed [31:0] y_unscaled = y_offset + {{24{y[7]}}, y};
    wire signed [31:0] x_scaled = x_unscaled <<< left_shift;
    wire signed [31:0] y_scaled = y_unscaled <<< left_shift;
    // INT8 tensors have INT8 zero points, so offset-adjusted inputs fit signed 9-bit.
    wire signed [8:0] x_mul = x_unscaled[8:0];
    wire signed [8:0] y_mul = y_unscaled[8:0];

    // Isolate broadcast-buffer read / operand rescale from the DSP inputs.
    reg signed [31:0] x_scaled_r, y_scaled_r;
    reg signed [8:0] x_mul_r, y_mul_r;
    reg signed [63:0] x_product, y_product, output_product;
    reg signed [31:0] x_rounded, y_rounded, combined;
    reg signed [17:0] multiply_product, multiply_delayed;
    wire signed [31:0] difference = x_rounded - y_rounded;
    // Output requant is split over two stages: the 64-bit round and shift,
    // then the offset add and clamp (one stage missed 75 MHz once the NPU
    // grew to 32 block rows).
    reg signed [31:0] out_scaled;
    wire signed [31:0] quantized = out_scaled + out_offset;
    reg [6:0] valid;

    assign out_valid = valid[6];
    always @(posedge clk or negedge rst_n)
        if (!rst_n) valid <= 0;
        else valid <= {valid[5:0], in_valid};

    always @(posedge clk) begin
        if (in_valid) begin
            x_scaled_r <= x_scaled;
            y_scaled_r <= y_scaled;
            x_mul_r <= x_mul;
            y_mul_r <= y_mul;
        end
        if (valid[0]) begin
            x_product <= x_scaled_r * x_multiplier;
            y_product <= y_scaled_r * y_multiplier;
            multiply_product <= x_mul_r * y_mul_r;
        end
        if (valid[1]) begin
            x_rounded <= round_scale(x_product, x_right_shift);
            y_rounded <= round_scale(y_product, y_right_shift);
            multiply_delayed <= multiply_product;
        end
        if (valid[2])
            case (operation)
                ADD: combined <= x_rounded + y_rounded;
                SUB: combined <= difference;
                MUL: combined <= {{14{multiply_delayed[17]}}, multiply_delayed};
                SQDIFF: combined <= difference * difference;
            endcase
        if (valid[3]) output_product <= combined * out_multiplier;
        if (valid[4]) out_scaled <= round_scale(output_product, out_right_shift);
        if (valid[5])
            result <= quantized < $signed({{24{minimum[7]}}, minimum}) ? minimum :
                      quantized > $signed({{24{maximum[7]}}, maximum}) ? maximum : quantized[7:0];
    end
endmodule

`timescale 1ns / 1ps

// Signed reduction over a row. keep marks the input bytes on the final beat.
module bert_row_sum (
    input clk, rst_n, clear, in_valid, in_last,
    input [31:0] word,
    input [3:0] keep,
    output reg out_valid,
    output reg signed [31:0] result
);
    function signed [9:0] lane;
        input [7:0] value;
        input enable;
        begin
            lane = enable ? {{2{value[7]}}, value} : 10'sd0;
        end
    endfunction

    wire signed [9:0] beat_sum =
        (lane(word[7:0], keep[0]) + lane(word[15:8], keep[1])) +
        (lane(word[23:16], keep[2]) + lane(word[31:24], keep[3]));
    reg signed [31:0] accumulator;
    wire signed [31:0] next_sum = accumulator + {{22{beat_sum[9]}},beat_sum};

    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin
            accumulator <= 0;
            result <= 0;
            out_valid <= 0;
        end else begin
            out_valid <= in_valid && in_last;
            if (clear) accumulator <= 0;
            else if (in_valid) begin
                accumulator <= in_last ? 0 : next_sum;
                if (in_last) result <= next_sum;
            end
        end
endmodule

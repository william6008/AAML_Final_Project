`timescale 1ns / 1ps

// Two-way, 16 KiB instruction cache with a one-request-per-cycle hit path.
//
// The data arrays are synchronous BRAMs.  A request accepted in cycle N is
// compared with the corresponding tags and returned in cycle N+1.  While that
// response is being consumed, the next index is already presented to the
// BRAMs, so crossing a 32-byte cache-line boundary does not insert a setup
// bubble.  Miss handling remains deliberately blocking.
module icache_pipelined(
    input         clk,
    input         rst_n,
    input         fetch_vld,
    input  [31:0] fetch_addr,
    input         invalidate_i,
    input         flush_i,
    output        flush_status_o,
    output        icache_rdy_o,
    output [31:0] cpu_inst_o,
    output reg    i_exception,
    output        hit_o,
    output        icache_vld_o,
    input         rm_rdy,
    output [31:0] mem_addr,
    input         rm_success,
    input         rm_complete,
    output        req_rm,
    input  [255:0] rm_data
);
    localparam IDLE   = 2'd0;
    localparam RM     = 2'd1;
    localparam UPDATE = 2'd2;
    localparam REPLAY = 2'd3;

    reg [1:0] cs;

    // Stage 1 holds the request metadata that corresponds to the synchronous
    // BRAM outputs.  Tags/valids are asynchronous arrays, so snapshot them at
    // the request edge to keep them aligned with the following-cycle data.
    reg        s1_valid;
    reg [31:0] s1_addr;
    reg [18:0] s1_tag0;
    reg [18:0] s1_tag1;
    reg        s1_vld0;
    reg        s1_vld1;

    reg [31:0] miss_addr;
    reg        drop_miss;
    reg        invalidate_seen;

    wire [18:0] tag_0;
    wire [18:0] tag_1;
    wire        vld_0;
    wire        vld_1;
    wire [31:0] cpu_inst_0;
    wire [31:0] cpu_inst_1;

    wire s1_match0 = s1_vld0 && (s1_addr[31:13] == s1_tag0);
    wire s1_match1 = s1_vld1 && (s1_addr[31:13] == s1_tag1);
    wire s1_hit    = s1_match0 || s1_match1;
    wire s1_miss   = s1_valid && !s1_hit;

    // Do not accept a younger request once the current response is known to
    // miss.  On a hit, response A and request B can proceed in the same cycle.
    // Flush/invalidate completes immediately while idle, matching the legacy
    // interface contract used by Fetch_ctrl.invalid_complete.  Such a cycle
    // is an acknowledgement, not a new cache request.
    assign icache_rdy_o = (cs == IDLE) &&
                          (invalidate_i || flush_i || !s1_miss);
    wire request_fire = fetch_vld && icache_rdy_o &&
                        !invalidate_i && !flush_i;

    assign hit_o          = (cs == IDLE) && s1_valid && s1_hit;
    assign icache_vld_o   = hit_o && !invalidate_i && !flush_i;
    assign cpu_inst_o     = s1_match1 ? cpu_inst_1 : cpu_inst_0;
    assign flush_status_o = drop_miss;

    assign req_rm   = (cs == RM);
    assign mem_addr = {miss_addr[31:5], 5'b0};

    // The array read index belongs to the incoming request, while the word
    // select belongs to the response already in stage 1.  Keeping these two
    // independent is what permits a new line lookup every cycle.
    wire [7:0] array_index = (cs == IDLE) ? fetch_addr[12:5]
                                          : miss_addr[12:5];
    wire [2:0] response_word = (cs == IDLE) ? s1_addr[4:2]
                                             : miss_addr[4:2];
    wire [18:0] array_tag = (cs == IDLE) ? fetch_addr[31:13]
                                         : miss_addr[31:13];

    wire replacement_way;
    wire fill_fire  = (cs == UPDATE) && rm_complete && rm_success;
    wire fill_valid = !invalidate_seen && !invalidate_i;
    wire wr0 = fill_fire && !replacement_way;
    wire wr1 = fill_fire &&  replacement_way;

    fifo_block1bx256 replacement (
        .clk   (clk),
        .en    (fill_fire),
        .index (array_index),
        .fifo  (replacement_way)
    );

    way_32Bx256 way0 (
        .clk         (clk),
        .rst_n       (rst_n),
        .invalidate  (invalidate_i),
        .write       (wr0),
        .wr_vld      (wr0),
        .tag_i       (array_tag),
        .index       (array_index),
        .word_offset (response_word),
        .mem_data    (rm_data),
        .vld_i       (fill_valid),
        .tag_o       (tag_0),
        .cpu_inst_o  (cpu_inst_0),
        .vld_o       (vld_0)
    );

    way_32Bx256 way1 (
        .clk         (clk),
        .rst_n       (rst_n),
        .invalidate  (invalidate_i),
        .write       (wr1),
        .wr_vld      (wr1),
        .tag_i       (array_tag),
        .index       (array_index),
        .word_offset (response_word),
        .mem_data    (rm_data),
        .vld_i       (fill_valid),
        .tag_o       (tag_1),
        .cpu_inst_o  (cpu_inst_1),
        .vld_o       (vld_1)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cs              <= IDLE;
            s1_valid        <= 1'b0;
            s1_addr         <= 32'b0;
            s1_tag0         <= 19'b0;
            s1_tag1         <= 19'b0;
            s1_vld0         <= 1'b0;
            s1_vld1         <= 1'b0;
            miss_addr       <= 32'b0;
            drop_miss       <= 1'b0;
            invalidate_seen <= 1'b0;
            i_exception     <= 1'b0;
        end else begin
            i_exception <= 1'b0;

            case (cs)
                IDLE: begin
                    drop_miss       <= 1'b0;
                    invalidate_seen <= 1'b0;

                    if (invalidate_i || flush_i) begin
                        s1_valid <= 1'b0;
                    end else if (s1_miss) begin
                        // The frontend has already advanced to the next PC;
                        // preserve this request until its line is refilled.
                        miss_addr <= s1_addr;
                        s1_valid  <= 1'b0;
                        cs        <= RM;
                    end else begin
                        s1_valid <= request_fire;
                        if (request_fire) begin
                            s1_addr <= fetch_addr;
                            s1_tag0 <= tag_0;
                            s1_tag1 <= tag_1;
                            s1_vld0 <= vld_0;
                            s1_vld1 <= vld_1;
                        end
                    end
                end

                RM: begin
                    if (flush_i)
                        drop_miss <= 1'b1;
                    if (invalidate_i) begin
                        drop_miss       <= 1'b1;
                        invalidate_seen <= 1'b1;
                    end
                    if (rm_rdy)
                        cs <= UPDATE;
                end

                UPDATE: begin
                    if (flush_i)
                        drop_miss <= 1'b1;
                    if (invalidate_i) begin
                        drop_miss       <= 1'b1;
                        invalidate_seen <= 1'b1;
                    end

                    if (rm_complete && rm_success) begin
                        if (drop_miss || flush_i || invalidate_seen || invalidate_i)
                            cs <= IDLE;
                        else
                            cs <= REPLAY;
                    end else if (rm_complete && !rm_success) begin
                        i_exception <= 1'b1;
                        cs          <= IDLE;
                    end
                end

                REPLAY: begin
                    // The fill was written one edge ago.  This edge performs a
                    // clean synchronous read and recreates the held response.
                    if (invalidate_i || flush_i) begin
                        s1_valid <= 1'b0;
                    end else begin
                        s1_valid <= 1'b1;
                        s1_addr  <= miss_addr;
                        s1_tag0  <= tag_0;
                        s1_tag1  <= tag_1;
                        s1_vld0  <= vld_0;
                        s1_vld1  <= vld_1;
                    end
                    cs <= IDLE;
                end

                default: begin
                    cs       <= IDLE;
                    s1_valid <= 1'b0;
                end
            endcase
        end
    end
endmodule

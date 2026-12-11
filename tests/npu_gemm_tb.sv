`timescale 1ns/1ps
module npu_gemm_tb;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0;
    reg [31:0] rs1_i = 0, rs2_i = 0, funct7_i = 0;
    reg [3:0] funct3_i = 0;
    reg NPU_start = 0;
    wire [31:0] NPU_out;
    wire NPU_done;
    wire [31:0] awaddr, wdata, araddr;
    wire [7:0] awlen, arlen;
    wire [2:0] awsize, arsize, awprot, arprot;
    wire [1:0] awburst, arburst;
    wire awlock, arlock, awvalid, wlast, wvalid, arvalid, rready, bready;
    wire [3:0] awcache, arcache, awqos, arqos, wstrb;
    wire [15:0] awuser, aruser;
    reg aw_seen = 0, w_seen = 0;
    reg [31:0] saved_awaddr = 0, saved_wdata = 0;
    wire awready, wready;
    reg [1:0] bresp = 0;
    reg bvalid = 0;
    wire arready;
    wire [3:0] rid = 0;
    wire [31:0] rdata;
    wire [1:0] rresp = 0;
    wire rlast, rvalid;
    reg [31:0] mem [0:8191];
    reg reading = 0;
    reg [31:0] read_addr = 0;
    reg [8:0] read_beat = 0;
    reg [8:0] read_length = 0;
    integer cycle = 0;
    assign awready = !aw_seen && cycle % 3 != 0;
    assign wready = !w_seen && cycle % 4 != 0;

    NPU dut (
        .clk(clk), .rst_n(rst_n), .rs1_i(rs1_i), .rs2_i(rs2_i),
        .NPU_out(NPU_out), .NPU_start(NPU_start), .NPU_done(NPU_done),
        .funct3_i(funct3_i), .funct7_i(funct7_i),
        .M_AXI_AWADDR(awaddr), .M_AXI_AWLEN(awlen),
        .M_AXI_AWSIZE(awsize), .M_AXI_AWBURST(awburst),
        .M_AXI_AWLOCK(awlock), .M_AXI_AWCACHE(awcache),
        .M_AXI_AWPROT(awprot), .M_AXI_AWQOS(awqos),
        .M_AXI_AWUSER(awuser), .M_AXI_AWVALID(awvalid),
        .M_AXI_AWREADY(awready), .M_AXI_WDATA(wdata),
        .M_AXI_WSTRB(wstrb), .M_AXI_WLAST(wlast),
        .M_AXI_WVALID(wvalid), .M_AXI_WREADY(wready),
        .M_AXI_BRESP(bresp), .M_AXI_BVALID(bvalid),
        .M_AXI_BREADY(bready), .M_AXI_ARADDR(araddr),
        .M_AXI_ARLEN(arlen), .M_AXI_ARSIZE(arsize),
        .M_AXI_ARBURST(arburst), .M_AXI_ARLOCK(arlock),
        .M_AXI_ARCACHE(arcache), .M_AXI_ARPROT(arprot),
        .M_AXI_ARQOS(arqos), .M_AXI_ARUSER(aruser),
        .M_AXI_ARVALID(arvalid), .M_AXI_ARREADY(arready),
        .M_AXI_RID(rid), .M_AXI_RDATA(rdata),
        .M_AXI_RRESP(rresp), .M_AXI_RLAST(rlast),
        .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready)
    );

    assign arready = !reading && (cycle % 4 != 0);
    assign rvalid = reading && (cycle % 5 != 0);
    assign rdata = mem[(read_addr >> 2) + read_beat];
    assign rlast = read_beat == read_length - 1;

    always @(posedge clk) begin
        cycle <= cycle + 1;
        if (!rst_n) begin
            reading <= 0;
            bvalid <= 0;
            read_beat <= 0;
            aw_seen <= 0;
            w_seen <= 0;
        end else begin
            if (arvalid && arready) begin
                if (araddr[1:0] != 0 || arsize != 3'b010 ||
                    arburst != 2'b01 ||
                    {1'b0, araddr[11:0]} + ({5'd0, arlen} + 13'd1) * 13'd4 > 13'd4096)
                    $fatal(1, "invalid AR protocol or 4K crossing");
                reading <= 1;
                read_addr <= araddr;
                read_length <= {1'b0, arlen} + 9'd1;
                read_beat <= 0;
            end
            if (rvalid && rready) begin
                if (rlast) reading <= 0;
                else read_beat <= read_beat + 9'd1;
            end
            if (awvalid && awready) begin
                if (awlen != 0 || awsize != 3'b010 || awburst != 2'b01)
                    $fatal(1, "invalid AW protocol");
                saved_awaddr <= awaddr;
                aw_seen <= 1;
            end
            if (wvalid && wready) begin
                if (!wlast || wstrb != 4'hf)
                    $fatal(1, "invalid W protocol");
                saved_wdata <= wdata;
                w_seen <= 1;
            end
            if ((aw_seen || (awvalid && awready)) &&
                (w_seen || (wvalid && wready)) && !bvalid) begin
                mem[(aw_seen ? saved_awaddr : awaddr) >> 2] <=
                    w_seen ? saved_wdata : wdata;
                bvalid <= 1;
                aw_seen <= 0;
                w_seen <= 0;
            end
            if (bvalid && bready) bvalid <= 0;
        end
    end

    task command(input [2:0] op, input [6:0] sub,
                 input [31:0] lhs, input [31:0] rhs,
                 output [31:0] result);
        integer deadline;
        begin
            @(negedge clk);
            funct3_i = {1'b0, op};
            funct7_i = {25'd0, sub};
            rs1_i = lhs;
            rs2_i = rhs;
            NPU_start = 1;
            @(negedge clk);
            NPU_start = 0;
            deadline = 0;
            while (!NPU_done && deadline < 100000) begin
                @(negedge clk);
                deadline = deadline + 1;
            end
            if (!NPU_done) $fatal(1, "NPU timeout op=%0d sub=%0d", op, sub);
            result = NPU_out;
        end
    endtask

    localparam A = 32'h00000f00;
    localparam B = 32'h00001f00;
    localparam C = 32'h00003000;
    localparam K = 1032;
    localparam N = 3;
    integer expected [0:N-1];
    integer i, j, av, bv;
    reg [31:0] result;
    integer start_cycle;
    integer main_cycles;

    initial begin
        for (i = 0; i < 8192; i = i + 1) mem[i] = 0;
        for (j = 0; j < N; j = j + 1) expected[j] = 0;
        for (i = 0; i < K; i = i + 1) begin
            av = ((i * 7) % 251) - 125;
            mem[(A + i) >> 2][8 * ((A + i) % 4) +: 8] = av[7:0];
            for (j = 0; j < N; j = j + 1) begin
                bv = (((i + j * 17) * 11) % 253) - 126;
                mem[(B + j * K + i) >> 2]
                   [8 * ((B + j * K + i) % 4) +: 8] = bv[7:0];
                expected[j] = expected[j] + (av + 2) * (bv - 3);
            end
        end
        repeat (5) @(negedge clk);
        rst_n = 1;

        command(0, 5, 100, 200, result);
        if (result !== 305) $fatal(1, "scalar regression: %0d", result);
        command(3, 0, A, B, result);
        command(3, 1, C, {16'(N), 16'(K)}, result);
        command(3, 2, 2, -3, result);
        start_cycle = cycle;
        command(3, 3, 0, 0, result);
        if (result !== 0) $fatal(1, "GEMM status: %0d", result);
        for (j = 0; j < N; j = j + 1) begin
            if ($signed(mem[(C >> 2) + j]) !== expected[j])
                $fatal(1, "row %0d got %0d expected %0d", j,
                       $signed(mem[(C >> 2) + j]), expected[j]);
        end
        main_cycles = cycle - start_cycle;
        mem[A >> 2] = 32'h04030201;
        mem[B >> 2] = 32'h08070605;
        command(3, 0, A, B, result);
        command(3, 1, C, {16'd1, 16'd4}, result);
        command(3, 2, 0, 0, result);
        command(3, 3, 0, 0, result);
        if (result !== 0 || mem[C >> 2] !== 32'd70)
            $fatal(1, "short K=4 GEMM failed: status=%0d value=%0d",
                   result, mem[C >> 2]);
        command(3, 1, C, {16'd1, 16'd0}, result);
        command(3, 3, 0, 0, result);
        if (result !== 1) $fatal(1, "invalid K was not rejected");
        $display("PASS scalar + GEMM: N=%0d K=%0d cycles=%0d",
                 N, K, main_cycles);
        $finish;
    end
endmodule

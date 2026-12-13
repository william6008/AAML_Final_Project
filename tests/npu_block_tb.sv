`timescale 1ns/1ps
// rtl-loop P2 for O2-A: NPU block mode (funct7=4 / funct7=5).
// AXI slave model with random read latency, R gaps, AR/AW/W backpressure and
// delayed B. Checks AXI rules (INCR, size 4, no 4 KiB crossing, AWLEN/WLAST
// consistency, full strobes), every output word against a golden dot product,
// and that nothing outside the expected output words is written.
// Run: iverilog -g2012 -o /tmp/blk.vvp tests/npu_block_tb.sv Platform/hw/srcs/NPU.v && vvp /tmp/blk.vvp
// Plusargs: +seed=N  +lat=MAX_READ_LATENCY  +quiet
module npu_block_tb;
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
    reg awready_r = 0, wready_r = 0, arready_r = 0, rvalid_r = 0, bvalid = 0;
    wire [3:0] rid = 0;
    // Error injection: err_mode 1 -> SLVERR on every R beat,
    // 2 -> SLVERR on every B response.
    integer err_mode = 0;
    wire [1:0] rresp = (err_mode == 1) ? 2'b10 : 2'b00;
    wire [1:0] bresp = (err_mode == 2) ? 2'b10 : 2'b00;

    localparam MEMW = 1 << 20;  // 4 MiB of 32-bit words
    reg [31:0] mem [0:MEMW-1];
    reg [31:0] shadow [0:MEMW-1];  // expected memory image

    NPU dut (
        .clk(clk), .rst_n(rst_n), .rs1_i(rs1_i), .rs2_i(rs2_i),
        .NPU_out(NPU_out), .NPU_start(NPU_start), .NPU_done(NPU_done),
        .funct3_i(funct3_i), .funct7_i(funct7_i),
        .M_AXI_AWADDR(awaddr), .M_AXI_AWLEN(awlen),
        .M_AXI_AWSIZE(awsize), .M_AXI_AWBURST(awburst),
        .M_AXI_AWLOCK(awlock), .M_AXI_AWCACHE(awcache),
        .M_AXI_AWPROT(awprot), .M_AXI_AWQOS(awqos),
        .M_AXI_AWUSER(awuser), .M_AXI_AWVALID(awvalid),
        .M_AXI_AWREADY(awready_r), .M_AXI_WDATA(wdata),
        .M_AXI_WSTRB(wstrb), .M_AXI_WLAST(wlast),
        .M_AXI_WVALID(wvalid), .M_AXI_WREADY(wready_r),
        .M_AXI_BRESP(bresp), .M_AXI_BVALID(bvalid),
        .M_AXI_BREADY(bready), .M_AXI_ARADDR(araddr),
        .M_AXI_ARLEN(arlen), .M_AXI_ARSIZE(arsize),
        .M_AXI_ARBURST(arburst), .M_AXI_ARLOCK(arlock),
        .M_AXI_ARCACHE(arcache), .M_AXI_ARPROT(arprot),
        .M_AXI_ARQOS(arqos), .M_AXI_ARUSER(aruser),
        .M_AXI_ARVALID(arvalid), .M_AXI_ARREADY(arready_r),
        .M_AXI_RID(rid), .M_AXI_RDATA(mem[rd_word]),
        .M_AXI_RRESP(rresp), .M_AXI_RLAST(rd_last),
        .M_AXI_RVALID(rvalid_r), .M_AXI_RREADY(rready)
    );

    integer seed = 1;
    integer max_lat = 12;
    integer cycle = 0;
    integer errors = 0;
    integer checks = 0;

    // ---------------- read channel model ----------------
    reg reading = 0;
    reg [31:0] rd_word = 0;
    reg [8:0] rd_beat = 0, rd_len = 0;
    integer rd_wait = 0;
    wire rd_last = reading && (rd_beat == rd_len - 1);

    // ---------------- write channel model ----------------
    reg aw_have = 0;
    reg [31:0] aw_word = 0;
    reg [8:0] aw_len = 0;
    reg [8:0] w_beat = 0;
    reg w_done = 0;
    integer b_wait = 0;
    reg profile_rq_write = 0;
    reg fixed_latency = 0;
    integer weight_offset = 0, weight_bursts = 0;
    integer bias_cycles = 0, activation_cycles = 0, weight_addr_cycles = 0;
    integer weight_beats = 0, weight_wait = 0, flush_cycles = 0, output_cycles = 0;
    always @(posedge clk) if (profile_rq_write) begin
        if (arvalid && arready_r && araddr >= 32'h210000 + weight_offset &&
            araddr < 32'h250000 + weight_offset) weight_bursts = weight_bursts + 1;
        case (dut.state_r)
            dut.BI_ADDR, dut.BI_DATA: bias_cycles = bias_cycles + 1;
            dut.LA_ADDR, dut.LA_DATA: activation_cycles = activation_cycles + 1;
            dut.B_ADDR: weight_addr_cycles = weight_addr_cycles + 1;
            dut.B_DATA: if (rvalid_r) weight_beats = weight_beats + 1;
                        else weight_wait = weight_wait + 1;
            dut.B_FLUSH: flush_cycles = flush_cycles + 1;
            dut.OB_WAIT, dut.OB_AW, dut.OB_RD, dut.OB_W, dut.OB_RESP:
                output_cycles = output_cycles + 1;
            default: ;
        endcase
    end

    integer burst_start, write_cycles = 0, write_words = 0, write_bursts = 0;

    always @(posedge clk) begin
        cycle <= cycle + 1;
        if (!rst_n) begin
            reading <= 0; rvalid_r <= 0; arready_r <= 0;
            aw_have <= 0; w_beat <= 0; w_done <= 0; bvalid <= 0;
            awready_r <= 0; wready_r <= 0;
        end else begin
            // AR
            arready_r <= !reading && (fixed_latency || ($random(seed) & 3) != 0);
            if (arvalid && arready_r) begin
                if (araddr[1:0] != 0 || arsize != 3'b010 || arburst != 2'b01)
                    $fatal(1, "AR protocol");
                if ({1'b0, araddr[11:0]} + ({5'd0, arlen} + 13'd1) * 13'd4 > 13'd4096)
                    $fatal(1, "AR crosses 4 KiB at %h len %0d", araddr, arlen);
                if ((araddr >> 2) + arlen >= MEMW) $fatal(1, "AR out of memory");
                reading <= 1;
                rd_word <= araddr >> 2;
                rd_beat <= 0;
                rd_len <= {1'b0, arlen} + 9'd1;
                rd_wait <= fixed_latency ? max_lat : $unsigned($random(seed)) % (max_lat + 1);
                arready_r <= 0;
            end
            // R
            if (reading) begin
                if (rvalid_r && rready) begin
                    if (rd_last) begin
                        reading <= 0;
                        rvalid_r <= 0;
                    end else begin
                        rd_beat <= rd_beat + 1;
                        rd_word <= rd_word + 1;
                        rvalid_r <= fixed_latency || ($random(seed) % 5) != 0;
                    end
                end else if (rd_wait > 0) begin
                    rd_wait <= rd_wait - 1;
                end else if (!rvalid_r) begin
                    rvalid_r <= fixed_latency || ($random(seed) % 5) != 0;
                end
            end
            // AW
            awready_r <= !aw_have && (fixed_latency || ($random(seed) % 3) != 0);
            if (awvalid && awready_r) begin
                burst_start = cycle;
                if (awaddr[1:0] != 0 || awsize != 3'b010 || awburst != 2'b01)
                    $fatal(1, "AW protocol");
                if ({1'b0, awaddr[11:0]} + ({5'd0, awlen} + 13'd1) * 13'd4 > 13'd4096)
                    $fatal(1, "AW crosses 4 KiB");
                aw_have <= 1;
                aw_word <= awaddr >> 2;
                aw_len <= {1'b0, awlen} + 9'd1;
                w_beat <= 0;
                w_done <= 0;
                awready_r <= 0;
            end
            // W (accepted only after AW, as this design sends AW first)
            wready_r <= aw_have && !w_done &&
                        (profile_rq_write || ($random(seed) % 4) != 0);
            if (wvalid && wready_r) begin
                if (!aw_have) $fatal(1, "W before AW accepted");
                if (wstrb != 4'hf) $fatal(1, "partial strobe");
                if (wlast != (w_beat == aw_len - 1))
                    $fatal(1, "WLAST at beat %0d of %0d", w_beat, aw_len);
                mem[aw_word + w_beat] <= wdata;
                if (wlast) begin
                    write_cycles = write_cycles + cycle - burst_start;
                    write_words = write_words + aw_len;
                    write_bursts = write_bursts + 1;
                    w_done <= 1;
                    wready_r <= 0;
                    b_wait <= fixed_latency ? 2 : $unsigned($random(seed)) % 6;
                end
                w_beat <= w_beat + 1;
            end
            // B
            if (aw_have && w_done && !bvalid) begin
                if (b_wait > 0) b_wait <= b_wait - 1;
                else bvalid <= 1;
            end
            if (bvalid && bready) begin
                bvalid <= 0;
                aw_have <= 0;
                w_done <= 0;
            end
        end
    end

    // ---------------- AXI stability checker ----------------
    // Once VALID is high without READY, VALID and the payload must hold.
    reg p_ar = 0, p_aw = 0, p_w = 0;
    reg [31:0] p_araddr, p_awaddr, p_wdata;
    reg [7:0] p_arlen, p_awlen;
    reg p_wlast;
    integer stability_checks = 0;
    always @(posedge clk) begin
        if (rst_n) begin
            if (p_ar) begin
                stability_checks = stability_checks + 1;
                if (!arvalid || araddr !== p_araddr || arlen !== p_arlen)
                    $fatal(1, "AR changed before handshake");
            end
            if (p_aw) begin
                stability_checks = stability_checks + 1;
                if (!awvalid || awaddr !== p_awaddr || awlen !== p_awlen)
                    $fatal(1, "AW changed before handshake");
            end
            if (p_w) begin
                stability_checks = stability_checks + 1;
                if (!wvalid || wdata !== p_wdata || wlast !== p_wlast)
                    $fatal(1, "W changed before handshake");
            end
        end
        p_ar <= rst_n && arvalid && !arready_r;
        p_aw <= rst_n && awvalid && !awready_r;
        p_w <= rst_n && wvalid && !wready_r;
        p_araddr <= araddr; p_arlen <= arlen;
        p_awaddr <= awaddr; p_awlen <= awlen;
        p_wdata <= wdata; p_wlast <= wlast;
    end

    // ---------------- command helper ----------------
    task command(input [2:0] op, input [6:0] sub, input [31:0] lhs,
                 input [31:0] rhs, output [31:0] result);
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
            while (!NPU_done && deadline < 20000000) begin
                @(negedge clk);
                deadline = deadline + 1;
            end
            if (!NPU_done) $fatal(1, "NPU timeout sub=%0d", sub);
            result = NPU_out;
        end
    endtask

    function integer sbyte(input integer addr);  // signed int8 at byte addr
        reg [7:0] v;
        begin
            v = mem[addr >> 2][8 * (addr % 4) +: 8];
            sbyte = $signed(v);
        end
    endfunction

    task put_byte(input integer addr, input integer v);
        begin
            mem[addr >> 2][8 * (addr % 4) +: 8] = v[7:0];
        end
    endtask

    integer i;
    task snapshot;
        for (i = 0; i < MEMW; i = i + 1) shadow[i] = mem[i];
    endtask

    // Fill A (M rows, stride) and B (N x K) with random bytes; extremes biased.
    function integer rbyte(input integer mode);
        integer r;
        begin
            r = $random(seed);
            case (mode)
                0: rbyte = (r % 256);
                1: rbyte = ((r & 1) ? 127 : -128);
                default: rbyte = ((r & 7) == 0) ? -128 : (r % 128);
            endcase
        end
    endfunction

    // One block-mode case: fills memory, runs, checks every output and the
    // rest of memory.
    task run_block(input integer M, input integer N, input integer K,
                   input integer stride, input integer abase,
                   input integer bbase, input integer cbase,
                   input integer aoff, input integer boff, input integer mode,
                   input [255:0] name);
        integer m, n, k, acc, got, ncyc, start;
        reg [31:0] res;
        begin
            for (m = 0; m < M; m = m + 1)
                for (k = 0; k < K; k = k + 1)
                    put_byte(abase + m * stride + k, rbyte(mode));
            for (n = 0; n < N; n = n + 1)
                for (k = 0; k < K; k = k + 1)
                    put_byte(bbase + n * K + k, rbyte(mode));
            // poison the whole output area (64 B per row)
            for (n = 0; n < N; n = n + 1)
                for (m = 0; m < 16; m = m + 1)
                    mem[(cbase >> 2) + n * 16 + m] = 32'hdeadbeef;
            snapshot();
            // expected outputs into shadow
            for (n = 0; n < N; n = n + 1)
                for (m = 0; m < M; m = m + 1) begin
                    acc = 0;
                    for (k = 0; k < K; k = k + 1)
                        acc = acc + (sbyte(abase + m * stride + k) + aoff) *
                                    (sbyte(bbase + n * K + k) + boff);
                    shadow[(cbase >> 2) + n * 16 + m] = acc;
                end
            command(3, 0, abase, bbase, res);
            command(3, 1, cbase, (N << 16) | K, res);
            command(3, 2, aoff, boff, res);
            command(3, 4, M, stride, res);
            start = cycle;
            command(3, 5, 0, 0, res);
            ncyc = cycle - start;
            if (res !== 0) begin
                $display("FAIL %0s: status %0d", name, res);
                errors = errors + 1;
            end
            // whole-memory compare
            for (i = 0; i < MEMW; i = i + 1) begin
                if (mem[i] !== shadow[i]) begin
                    if (errors < 20)
                        $display("FAIL %0s: word %h got %h expected %h", name,
                                 i * 4, mem[i], shadow[i]);
                    errors = errors + 1;
                end
            end
            checks = checks + N * M;
            if (!$test$plusargs("quiet"))
                $display("case %0s M=%0d N=%0d K=%0d stride=%0d aoff=%0d boff=%0d cycles=%0d (%0d per B row, %0d B words)",
                         name, M, N, K, stride, aoff, boff, ncyc, ncyc / N, K / 4);
        end
    endtask

    // Golden requant (same formula as tests/requant_golden.cc, which matches
    // TFLM MultiplyByQuantizedMultiplier for shift <= 0).
    function integer golden_rq(input integer x, input integer mult,
                               input integer r, input integer zp,
                               input integer amin, input integer amax);
        longint p, h64;
        integer h, mask, rem, thr, q, y;
        begin
            p = longint'(x) * longint'(mult);
            h64 = (p + 64'sd1073741824) >>> 31;
            h = h64[31:0];
            mask = (r == 0) ? 0 : ((1 << r) - 1);
            rem = h & mask;
            thr = (mask >>> 1) + (h < 0 ? 1 : 0);
            q = (h >>> r) + (rem > thr ? 1 : 0);
            y = q + zp;
            if (y < amin) y = amin;
            if (y > amax) y = amax;
            golden_rq = y;
        end
    endfunction

    // Block + requant case: INT8 output Y[m][n] at obase + m * N + n.
    task run_rq(input integer M, input integer N, input integer K,
                input integer stride, input integer abase, input integer bbase,
                input integer biasbase, input integer obase,
                input integer aoff, input integer boff, input integer mult,
                input integer r, input integer zp, input integer amin,
                input integer amax, input integer mode, input [255:0] name);
        integer m, n, k, acc, ncyc, start, y;
        reg [31:0] res;
        begin
            for (m = 0; m < M; m = m + 1)
                for (k = 0; k < K; k = k + 1)
                    put_byte(abase + m * stride + k, rbyte(mode));
            for (n = 0; n < N; n = n + 1)
                for (k = 0; k < K; k = k + 1)
                    put_byte(bbase + n * K + k, rbyte(mode));
            for (n = 0; n < N; n = n + 1)
                mem[(biasbase >> 2) + n] = (mode == 1) ?
                    (($random(seed) & 1) ? 32'h7fff0000 : 32'h80010000) :
                    ($random(seed) % 400000);
            // poison the output rows plus one word on each side
            for (i = (obase >> 2) - 1; i <= ((obase + M * N) >> 2); i = i + 1)
                mem[i] = 32'hdeadbeef;
            snapshot();
            for (n = 0; n < N; n = n + 1)
                for (m = 0; m < M; m = m + 1) begin
                    acc = 0;
                    for (k = 0; k < K; k = k + 1)
                        acc = acc + (sbyte(abase + m * stride + k) + aoff) *
                                    (sbyte(bbase + n * K + k) + boff);
                    y = golden_rq(acc + $signed(mem[(biasbase >> 2) + n]),
                                  mult, r, zp, amin, amax);
                    shadow[(obase + m * N + n) >> 2]
                          [8 * ((obase + m * N + n) % 4) +: 8] = y[7:0];
                end
            command(3, 0, abase, bbase, res);
            command(3, 1, 32'h0, (N << 16) | K, res);
            command(3, 2, aoff, boff, res);
            command(3, 4, M, stride, res);
            command(3, 6, mult, ((amax & 255) << 24) | ((amin & 255) << 16) |
                                ((zp & 255) << 8) | r, res);
            command(3, 7, biasbase, obase, res);
            start = cycle;
            command(3, 8, 0, 0, res);
            ncyc = cycle - start;
            if (res !== 0) begin
                $display("FAIL %0s: status %0d", name, res);
                errors = errors + 1;
            end
            for (i = 0; i < MEMW; i = i + 1)
                if (mem[i] !== shadow[i]) begin
                    if (errors < 20)
                        $display("FAIL %0s: word %h got %h expected %h", name,
                                 i * 4, mem[i], shadow[i]);
                    errors = errors + 1;
                end
            checks = checks + N * M;
            if (!$test$plusargs("quiet"))
                $display("case %0s RQ M=%0d N=%0d K=%0d r=%0d zp=%0d cycles=%0d (%0d per B row, %0d B words)",
                         name, M, N, K, r, zp, ncyc, ncyc / N, K / 4);
        end
    endtask

    task expect_rq_reject(input integer M, input integer N, input integer K,
                          input integer biasbase, input integer obase,
                          input integer mult, input [255:0] name);
        reg [31:0] res;
        begin
            command(3, 0, 32'h1000, 32'h2000, res);
            command(3, 1, 32'h0, (N << 16) | K, res);
            command(3, 4, M, K, res);
            command(3, 6, mult, 32'h7f800000, res);
            command(3, 7, biasbase, obase, res);
            command(3, 8, 0, 0, res);
            checks = checks + 1;
            if (res !== 1) begin
                $display("FAIL reject %0s: status %0d", name, res);
                errors = errors + 1;
            end
        end
    endtask

    task expect_rq_error(input integer mode, input [255:0] name);
        reg [31:0] res;
        begin
            command(3, 0, 32'h00016000, 32'h00017000, res);
            command(3, 1, 32'h0, (8 << 16) | 16, res);
            command(3, 2, 0, 0, res);
            command(3, 4, 3, 16, res);
            command(3, 6, 32'h40000000, 32'h7f800008, res);
            command(3, 7, 32'h00018000, 32'h00019000, res);
            err_mode = mode;
            command(3, 8, 0, 0, res);
            err_mode = 0;
            checks = checks + 1;
            if (res !== 2) begin
                $display("FAIL %0s: status %0d, expected 2", name, res);
                errors = errors + 1;
            end
        end
    endtask

    task run_single(input integer N, input integer K, input integer abase,
                    input integer bbase, input integer cbase, input integer aoff,
                    input integer boff, input [255:0] name);
        integer n, k, acc, ncyc, start;
        reg [31:0] res;
        begin
            for (k = 0; k < K; k = k + 1) put_byte(abase + k, rbyte(0));
            for (n = 0; n < N; n = n + 1)
                for (k = 0; k < K; k = k + 1) put_byte(bbase + n * K + k, rbyte(0));
            for (n = 0; n < N; n = n + 1) mem[(cbase >> 2) + n] = 32'hdeadbeef;
            snapshot();
            for (n = 0; n < N; n = n + 1) begin
                acc = 0;
                for (k = 0; k < K; k = k + 1)
                    acc = acc + (sbyte(abase + k) + aoff) * (sbyte(bbase + n * K + k) + boff);
                shadow[(cbase >> 2) + n] = acc;
            end
            command(3, 0, abase, bbase, res);
            command(3, 1, cbase, (N << 16) | K, res);
            command(3, 2, aoff, boff, res);
            start = cycle;
            command(3, 3, 0, 0, res);
            ncyc = cycle - start;
            if (res !== 0) begin
                $display("FAIL %0s: status %0d", name, res);
                errors = errors + 1;
            end
            for (i = 0; i < MEMW; i = i + 1)
                if (mem[i] !== shadow[i]) begin
                    if (errors < 20)
                        $display("FAIL %0s: word %h got %h expected %h", name,
                                 i * 4, mem[i], shadow[i]);
                    errors = errors + 1;
                end
            checks = checks + N;
            if (!$test$plusargs("quiet"))
                $display("case %0s single N=%0d K=%0d cycles=%0d", name, N, K, ncyc);
        end
    endtask

    task expect_reject(input integer M, input integer K, input integer stride,
                       input integer cbase, input [255:0] name);
        reg [31:0] res;
        begin
            command(3, 0, 32'h1000, 32'h2000, res);
            command(3, 1, cbase, (4 << 16) | K, res);
            command(3, 4, M, stride, res);
            command(3, 5, 0, 0, res);
            checks = checks + 1;
            if (res !== 1) begin
                $display("FAIL reject %0s: status %0d", name, res);
                errors = errors + 1;
            end
        end
    endtask

    task expect_error(input integer mode, input [255:0] name);
        reg [31:0] res;
        begin
            command(3, 0, 32'h00016000, 32'h00017000, res);
            command(3, 1, 32'h000E1000, (2 << 16) | 16, res);
            command(3, 2, 0, 0, res);
            command(3, 4, 3, 16, res);
            err_mode = mode;
            command(3, 5, 0, 0, res);
            err_mode = 0;
            checks = checks + 1;
            if (res !== 2) begin
                $display("FAIL %0s: status %0d, expected 2", name, res);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        if ($value$plusargs("seed=%d", seed)) ;
        if ($value$plusargs("lat=%d", max_lat)) ;
        for (i = 0; i < MEMW; i = i + 1) mem[i] = $random(seed);
        repeat (5) @(negedge clk);
        rst_n = 1;
        if ($test$plusargs("rq_write_profile")) begin
            profile_rq_write = 1;
            fixed_latency = $test$plusargs("fixed_latency");
            if ($value$plusargs("weight_offset=%d", weight_offset)) ;
            run_rq(16, 512, 512, 512, 32'h200000, 32'h210000 + weight_offset, 32'h270000,
                   32'h280000, 110, 0, 1077444564, 12, -109, -128, 127,
                   0, "FC write profile");
            if (errors || write_words != 2048 || write_bursts != 16)
                $fatal(1, "FC write profile failed");
            $display("Weight offset=%0d burst count=%0d", weight_offset, weight_bursts);
            if (weight_beats != 65536) $fatal(1, "unexpected weight traffic");
            $display("FC phases: bias=%0d A=%0d B_addr=%0d B_beats=%0d B_wait=%0d flush=%0d output=%0d",
                     bias_cycles, activation_cycles, weight_addr_cycles, weight_beats,
                     weight_wait, flush_cycles, output_cycles);
            $display("PASS FC writes: words=%0d bursts=%0d AW-to-WLAST cycles=%0d",
                     write_words, write_bursts, write_cycles);
            $finish;
        end
        // Addresses: A rows and B start near 4 KiB edges to force split bursts.
        run_block(16, 8, 512, 512, 32'h00010F00, 32'h00020FF0, 32'h00080000, 110, 0, 0, "fc-like K512");
        run_single(125, 64, 32'h00050000, 32'h00060000, 32'h000A8000, 3, -11, "BMM-like single");
        run_block(16, 125, 64, 64, 32'h00051000, 32'h00061000, 32'h000B0000, 3, -11, 0, "BMM-like block16");
        run_block(13, 5, 2048, 2048, 32'h00030004, 32'h00040FFC, 32'h00090040, -6, 0, 0, "tail M13 K2048");
        run_block(1, 7, 64, 64, 32'h00011000, 32'h00012000, 32'h000A0000, 128, -3, 1, "M1 extremes off+128");
        run_block(16, 3, 4, 8, 32'h00013000, 32'h00014000, 32'h000A1000, -128, 127, 1, "K4 stride8");
        run_block(7, 9, 1032, 1040, 32'h00015FFC, 32'h00018000, 32'h000A2000, 255, -256, 2, "odd stride offsets range");
        run_single(5, 1032, 32'h00021F00, 32'h00022000, 32'h000B0000, 2, -3, "single after block");
        run_block(16, 4, 2048, 4096, 32'h00100000, 32'h00110FF0, 32'h000C0000, -110, 0, 0, "after single, stride 4096");
        expect_reject(0, 512, 512, 32'h000D0000, "M=0");
        expect_reject(17, 512, 512, 32'h000D0000, "M=17");
        expect_reject(4, 2052, 2052, 32'h000D0000, "K=2052");
        expect_reject(4, 512, 514, 32'h000D0000, "stride%4");
        expect_reject(4, 512, 512, 32'h000D0020, "C not 64-aligned");
        expect_reject(4, 0, 512, 32'h000D0000, "K=0");
        // ---- block + requant mode (O2-B) ----
        // model-like: K=512, N=512 rows of 512 B cross 4 KiB pages
        run_rq(16, 64, 512, 512, 32'h00200000, 32'h00210FF0, 32'h00230000,
               32'h00240F00, 110, 0, 1077444564, 12, -109, -128, 127, 0,
               "rq fc-like");
        run_rq(13, 12, 2048, 2048, 32'h00250004, 32'h00260FFC, 32'h00270FFC,
               32'h00280FFC, -6, 0, 2029441691, 7, 5, -128, 127, 0,
               "rq tail M13 K2048");
        // N=2048: 512-word output rows (split by 256 and by 4 KiB),
        // 2048 bias words
        run_rq(2, 2048, 16, 16, 32'h00290000, 32'h002A0000, 32'h002B0800,
               32'h002C0400, 3, -2, 1500000000, 9, 0, -128, 127, 0,
               "rq N2048");
        // tiny K: requant slower than the B row, forces the busy stall
        run_rq(16, 8, 4, 4, 32'h002D0000, 32'h002D1000, 32'h002D2000,
               32'h002D3000, -128, 127, 2147483647, 0, 127, -128, 127, 1,
               "rq K4 stall r0");
        run_rq(5, 16, 64, 68, 32'h002E0000, 32'h002E1000, 32'h002E2000,
               32'h002E3004, 255, -256, 1, 31, -128, -128, 127, 2,
               "rq r31 mult1");
        run_rq(7, 20, 128, 128, 32'h002F0000, 32'h002F4000, 32'h002F8000,
               32'h002FC000, 17, 0, 0, 5, 3, -128, 127, 0, "rq mult0");
        run_rq(9, 28, 256, 256, 32'h00300000, 32'h00304000, 32'h00308000,
               32'h0030C000, -40, 0, 1610612736, 10, -20, -50, 90, 1,
               "rq narrow act, extreme bias");
        // rounding: mult 2^24 and r=1 keep most outputs unclamped, so ties
        // and the sign term of the rounding are exercised many times
        run_rq(16, 256, 4, 4, 32'h00320000, 32'h00321000, 32'h00322000,
               32'h00323000, 0, 0, 16777216, 1, 0, -128, 127, 0,
               "rq rounding ties");
        run_rq(16, 64, 8, 8, 32'h00324000, 32'h00325000, 32'h00326000,
               32'h00327000, -3, 0, 33554432, 2, -7, -128, 127, 0,
               "rq rounding r2");
        run_block(4, 3, 64, 64, 32'h00310000, 32'h00311000, 32'h00312000, 7, 0, 0, "block after rq");
        run_single(3, 64, 32'h00313000, 32'h00314000, 32'h00315000, 1, 2, "single after rq");
        run_rq(1, 4, 8, 8, 32'h00316000, 32'h00317000, 32'h00318000,
               32'h00319000, 0, 0, 4194304, 1, 0, -128, 127, 0, "rq M1 N4 after single");
        // Output write-out must wait for the requant unit: with M=1, N=4 the
        // only word is read right after the last snapshot. Unclamped values
        // so a stale byte from the previous command cannot match by chance.
        run_rq(1, 4, 8, 8, 32'h0031A000, 32'h0031B000, 32'h0031C000,
               32'h0031D000, 5, 0, 262144, 1, 3, -128, 127, 0, "rq M1 N4 drain");
        expect_rq_reject(4, 514, 64, 32'h3000, 32'h4000, 32'h40000000, "rq N%4");
        expect_rq_reject(4, 2052, 64, 32'h3000, 32'h4000, 32'h40000000, "rq N>2048");
        expect_rq_reject(4, 64, 64, 32'h3002, 32'h4000, 32'h40000000, "rq bias align");
        expect_rq_reject(4, 64, 64, 32'h3000, 32'h4001, 32'h40000000, "rq out align");
        expect_rq_reject(4, 64, 64, 32'h3000, 32'h4000, 32'h80000000, "rq mult<0");
        expect_rq_reject(17, 64, 64, 32'h3000, 32'h4000, 32'h40000000, "rq M17");
        expect_rq_error(1, "rq read SLVERR");
        expect_rq_error(2, "rq write SLVERR");
        // a requant run right after the error runs must succeed again
        run_rq(4, 16, 32, 32, 32'h0031E000, 32'h0031F000, 32'h00320800,
               32'h00321F00, 2, 0, 262144, 1, -4, -128, 127, 0,
               "rq after errors");
        // AXI error responses must give status 2, then normal runs recover.
        expect_error(1, "read SLVERR");
        expect_error(2, "write SLVERR");
        // mode switch back still works
        run_block(2, 2, 16, 16, 32'h00016000, 32'h00017000, 32'h000E0000, 0, 0, 0, "after rejects");
        if (errors == 0)
            $display("PASS npu_block_tb lat=%0d checks=%0d stability=%0d", max_lat, checks, stability_checks);
        else
            $display("FAIL npu_block_tb errors=%0d", errors);
        $finish;
    end
endmodule

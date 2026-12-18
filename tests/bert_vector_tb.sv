`timescale 1ns / 1ps
module bert_vector_tb;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0, start = 0;
    reg [6:0] command = 0;
    reg [31:0] rs1 = 0, rs2 = 0;
    wire done;
    wire [31:0] status;
    wire [31:0] araddr, awaddr, wdata;
    wire [7:0] arlen, awlen;
    wire [3:0] wstrb;
    wire arvalid, rready, awvalid, wvalid, wlast, bready;
    reg [31:0] lfsr = 32'h5249f310;
    always @(posedge clk) lfsr <= {lfsr[30:0],lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]};

    reg [7:0] mem [0:65535];
    reg [7:0] expected [0:65535];
    reg read_active = 0, write_active = 0, read_error = 0, write_error = 0;
    reg rvalid = 0, bvalid = 0;
    reg [31:0] read_address = 0, write_address = 0;
    reg [7:0] read_left = 0, write_left = 0;
    wire arready = !read_active && lfsr[1];
    wire awready = !write_active && !bvalid && lfsr[5];
    wire wready = write_active && lfsr[9];
    wire [31:0] rdata = {mem[read_address+3], mem[read_address+2],
                         mem[read_address+1], mem[read_address]};
    wire [1:0] rresp = read_error ? 2'b10 : 2'b00;
    wire [1:0] bresp = write_error ? 2'b10 : 2'b00;
    wire rlast = read_left == 0;
    bert_vector dut (.*);

    integer k;
    always @(posedge clk) if (rst_n) begin
        if (arvalid && arready) begin
            if (araddr[1:0] || araddr[11:0] + 4*(arlen+1) > 4096)
                $fatal(1,"Invalid read burst: %h %d",araddr,arlen);
            read_active <= 1;
            read_address <= araddr;
            read_left <= arlen;
        end
        if (read_active && !rvalid && lfsr[11]) rvalid <= 1;
        if (rvalid && rready) begin
            rvalid <= 0;
            if (rlast) read_active <= 0;
            else begin
                read_address <= read_address + 4;
                read_left <= read_left - 1;
            end
        end
        if (awvalid && awready) begin
            if (awaddr[1:0] || awaddr[11:0] + 4*(awlen+1) > 4096)
                $fatal(1,"Invalid write burst: %h %d",awaddr,awlen);
            write_active <= 1;
            write_address <= awaddr;
            write_left <= awlen;
        end
        if (wvalid && wready) begin
            if (wlast !== (write_left == 0) || wstrb == 0)
                $fatal(1,"Invalid WLAST or WSTRB");
            for (k=0; k<4; k=k+1)
                if (wstrb[k]) mem[write_address+k] <= wdata[8*k +: 8];
            write_address <= write_address + 4;
            write_left <= write_left - 1;
            if (wlast) begin
                write_active <= 0;
                bvalid <= 1;
            end
        end
        if (bvalid && bready) bvalid <= 0;
    end

    reg old_ar_hold = 0, old_aw_hold = 0, old_w_hold = 0;
    reg [39:0] old_ar, old_aw;
    reg [36:0] old_w;
    always @(posedge clk) if (rst_n) begin
        if (old_ar_hold && (!arvalid || old_ar !== {araddr,arlen})) $fatal(1,"AR changed while stalled");
        if (old_aw_hold && (!awvalid || old_aw !== {awaddr,awlen})) $fatal(1,"AW changed while stalled");
        if (old_w_hold && (!wvalid || old_w !== {wdata,wstrb,wlast})) $fatal(1,"W changed while stalled");
        old_ar_hold <= arvalid && !arready;
        old_aw_hold <= awvalid && !awready;
        old_w_hold <= wvalid && !wready;
        old_ar <= {araddr,arlen};
        old_aw <= {awaddr,awlen};
        old_w <= {wdata,wstrb,wlast};
    end

    function integer scale(input integer x,mult,r);
        longint prod;
        integer high, mask, rem, threshold;
        begin
            prod=longint'(x)*mult;
            high=(prod+64'sd1073741824) >>> 31;
            mask=(32'd1<<r)-1;
            rem=high&mask;
            threshold=(mask>>1)+(high<0 ? 1 : 0);
            scale=(high>>>r)+(rem>threshold ? 1 : 0);
        end
    endfunction

    task cmd(input integer op,input [31:0] a,b,input integer expected_status);
        begin
            @(negedge clk); command=op; rs1=a; rs2=b; start=1;
            @(negedge clk); start=0;
            while (!done) @(negedge clk);
            if (status !== expected_status) $fatal(1,"Command %d status %d expected %d",op,status,expected_status);
        end
    endtask

    integer cases=0, checks=0;
    task run(input integer op, rows, cols, aa, bb, cc, ars, brs, acs, bcs,
             input integer expected_status);
        integer r,c,x,y,a,b,gold,i,ls,rx,ry,ro,expected_length;
        reg [31:0] flags, offsets, limits, multiplier, shifts, seed;
        begin
            seed=32'h4231253+cases;
            for (i=0;i<65536;i=i+1) begin
                seed=$random(seed);
                mem[i]=seed[7:0];
                expected[i]=mem[i];
            end
            ls=op==2 ? 0 : 7; rx=2; ry=1; ro=op==3 ? 12 : 5;
            multiplier=32'd1431655765;
            offsets={16'd11,16'hfff9};
            limits={8'd95,8'hba,8'd7,3'd0,ls[4:0]};
            shifts={17'd0,ro[4:0],ry[4:0],rx[4:0]};
            flags=op|(acs<<2)|(bcs<<3);
            for (r=0;r<rows;r=r+1)
                for (c=0;c<cols;c=c+1) begin
                    x=$signed(mem[aa+r*ars+c*acs]);
                    y=$signed(mem[bb+r*brs+c*bcs]);
                    a=scale((x+11)<<ls,32'd1073741824,rx);
                    b=scale((y-7)<<ls,32'd1431655765,ry);
                    case (op)
                        0: gold=a+b;
                        1: gold=a-b;
                        2: gold=(x+11)*(y-7);
                        3: gold=(a-b)*(a-b);
                    endcase
                    gold=scale(gold,multiplier,ro)+7;
                    expected[cc+r*cols+c]=(gold < -70 ? -70 : gold > 95 ? 95 : gold);
                end
            cmd(0,aa,bb,0);
            cmd(1,cc,{rows[15:0],cols[15:0]},0);
            cmd(2,{ars[15:0],brs[15:0]},flags,0);
            cmd(3,offsets,limits,0);
            cmd(4,32'd1073741824,32'd1431655765,0);
            cmd(5,multiplier,shifts,0);
            cmd(6,0,0,expected_status);
            if (!read_error && !write_error) begin
                for (i=0;i<65536;i=i+1)
                    if (mem[i] !== expected[i])
                        $fatal(1,"case %d byte %h actual %h expected %h",cases,i,mem[i],expected[i]);
                checks=checks+rows*cols;
            end
            cases=cases+1;
        end
    endtask

    task transfer(input integer action, rows, cols, groups, source, indices, destination,
                  input integer stride, group_stride, error_code);
        integer i, r, g, c, address, offset, index;
        integer index_list [0:7];
        begin
            for (i=0; i<65536; i=i+1) begin
                mem[i]=(i ^ (i >> 8)) & 255;
                expected[i]=mem[i];
            end
            for (r=0; r<rows && action==10; r=r+1) begin
                index_list[r]=(r*3+5)%7;
                if (error_code != 0 && r == rows-1) index_list[r]=9;
                {mem[indices+4*r+3],mem[indices+4*r+2],mem[indices+4*r+1],mem[indices+4*r]}=index_list[r];
                {expected[indices+4*r+3],expected[indices+4*r+2],expected[indices+4*r+1],expected[indices+4*r]}=index_list[r];
            end
            for (g=0;g<groups;g=g+1)
                for (r=0;r<rows;r=r+1) begin
                    index=action==10 ? index_list[r] : 0;
                    if (action!=10 || index<7)
                        for (c=0;c<cols;c=c+1) begin
                            address=source+g*group_stride+r*stride+index*cols+c;
                            offset=destination+(g*rows+r)*cols+c;
                            expected[offset]=mem[address];
                        end
                end
            cmd(0,source,indices,0);
            cmd(1,destination,{rows[15:0],cols[15:0]},0);
            cmd(2,{stride[15:0],16'd0},0,0);
            cmd(9,{groups[15:0],group_stride[15:0]},7,0);
            cmd(action,0,0,error_code);
            for (i=0;i<65536;i=i+1)
                if (mem[i] !== expected[i])
                    $fatal(1,"transfer %d byte %h actual %h expected %h",action,i,mem[i],expected[i]);
            cases=cases+1;
            checks=checks+rows*cols*groups;
        end
    endtask

    task reduction(input integer rows, cols, source, destination);
        integer i,r,c,sum;
        begin
            for (i=0;i<65536;i=i+1) begin
                mem[i]=(i ^ (i>>5)) & 255; expected[i]=mem[i];
            end
            for (r=0;r<rows;r=r+1) begin
                sum=0;
                for (c=0;c<cols;c=c+1) sum=sum+$signed(mem[source+r*cols+c]);
                {expected[destination+4*r+3],expected[destination+4*r+2],
                 expected[destination+4*r+1],expected[destination+4*r]}=sum;
            end
            cmd(0,source,0,0);
            cmd(1,destination,{rows[15:0],cols[15:0]},0);
            cmd(2,{cols[15:0],16'd0},0,0);
            cmd(12,0,0,0);
            for (i=0;i<65536;i=i+1)
                if (mem[i] !== expected[i]) $fatal(1,"MEAN sum byte %h: %h expected %h",i,mem[i],expected[i]);
            cases=cases+1;
            checks=checks+4*rows;
        end
    endtask

    task quantized_mean(input integer rows, cols, source, table_addr, destination);
        integer i,r,c,sum,y,threshold;
        begin
            for (i=0;i<65536;i=i+1) begin
                mem[i]=(i ^ (i>>5)) & 255; expected[i]=mem[i];
            end
            for (i=0;i<256;i=i+1) begin
                threshold=(i-128)*256;
                {mem[table_addr+4*i+3],mem[table_addr+4*i+2],
                 mem[table_addr+4*i+1],mem[table_addr+4*i]}=threshold;
                {expected[table_addr+4*i+3],expected[table_addr+4*i+2],
                 expected[table_addr+4*i+1],expected[table_addr+4*i]}=threshold;
            end
            for (r=0;r<rows;r=r+1) begin
                sum=0;
                for (c=0;c<cols;c=c+1) sum=sum+$signed(mem[source+r*cols+c]);
                y=sum >>> 8;
                expected[destination+r]=y < -128 ? -128 : y > 127 ? 127 : y;
            end
            cmd(0,source,table_addr,0);
            cmd(1,destination,{rows[15:0],cols[15:0]},0);
            cmd(2,{cols[15:0],16'd0},0,0);
            cmd(14,0,0,0);
            for (i=0;i<65536;i=i+1)
                if (mem[i] !== expected[i]) $fatal(1,"Quantized MEAN byte %h: %h expected %h",i,mem[i],expected[i]);
            cases=cases+1;
            checks=checks+rows;
        end
    endtask
    task lookup(input integer source, table_addr, destination, count, min_value, expected_status);
        integer i, c;
        begin
            for (i=0;i<65536;i=i+1) begin
                mem[i]=(i ^ (i>>5)) & 255; expected[i]=mem[i];
            end
            if (!expected_status)
                for (c=0;c<count;c=c+1) expected[destination+c]=mem[table_addr+mem[source+c]];
            cmd(0,source,table_addr,0);
            cmd(1,destination,{16'd1,count[15:0]},0);
            cmd(3,0,{8'd0,min_value[7:0],16'd0},0);
            cmd(11,0,0,expected_status);
            for (i=0;i<65536;i=i+1)
                if (mem[i] !== expected[i]) $fatal(1,"Lookup byte %h: %h expected %h",i,mem[i],expected[i]);
            cases=cases+1;
            checks=checks+count;
        end
    endtask

    task softmax(input integer rows, cols, source, table_addr, destination);
        integer i,r,c,ties, probability;
        begin
            for (i=0;i<65536;i=i+1) begin
                mem[i]=(i ^ (i>>5)) & 255; expected[i]=mem[i];
            end
            for (i=0;i<1024;i=i+1) begin
                mem[table_addr+i]=(i==0 ? 8'hff : i==1 ? 8'hff :
                                   i==2 ? 8'hff : i==3 ? 8'h7f : 8'h00);
                expected[table_addr+i]=mem[table_addr+i];
            end
            for (r=0;r<rows;r=r+1) begin
                ties=0;
                for (c=0;c<cols;c=c+1) begin
                    mem[source+r*cols+c]=(c%5==0 || r%2==0) ? 8'd10 : 8'hf8;
                    expected[source+r*cols+c]=mem[source+r*cols+c];
                    if (mem[source+r*cols+c]==8'd10) ties=ties+1;
                end
                probability=(256+ties/2)/ties;
                if (probability>255) probability=255;
                for (c=0;c<cols;c=c+1)
                    expected[destination+r*cols+c]=mem[source+r*cols+c]==8'd10 ?
                                                    probability-128 : 8'h80;
            end
            cmd(0,source,table_addr,0);
            cmd(1,destination,{rows[15:0],cols[15:0]},0);
            cmd(2,{cols[15:0],16'd0},0,0);
            cmd(13,0,0,0);
            for (i=0;i<65536;i=i+1)
                if (mem[i] !== expected[i]) $fatal(1,"Softmax byte %h: %h expected %h",i,mem[i],expected[i]);
            cases=cases+1;
            checks=checks+rows*cols;
        end
    endtask

    initial begin
        repeat (3) @(negedge clk);
        rst_n=1;
        run(0,1,388,4093,8190,16383,0,0,1,1,0);
        run(1,8,125,9001,12289,20477,125,0,1,1,0);
        run(2,7,512,2003,9007,24999,1,512,0,1,0);
        run(3,5,255,8250,1041,33996,255,0,1,0,0);
        run(0,1,1,101,303,811,0,0,0,0,0);
        run(1,0,0,406,613,10013,0,0,0,0,1);
        read_error=1;
        run(2,1,100,2003,6006,19002,0,0,1,1,2);
        read_error=0;
        write_error=1;
        run(3,1,125,106,8205,14017,0,0,1,1,2);
        write_error=0;
        run(2,1,129,111,503,16383,0,0,1,1,0);
        // 1 KiB tiles and the four-lane path (word-aligned streams)
        run(0,1,9000,4096,16384,32768,0,0,1,1,0);      // flat, crosses pages
        run(2,1,5000,8192,20003,40000,0,0,1,0,0);      // scalar B at an odd address
        run(3,6,512,1024,30720,45056,512,0,1,1,0);     // row-broadcast B
        run(1,1,4097,2048,12288,50000,0,0,1,1,0);      // partial last word
        run(2,1,3,4096,8192,12288,0,0,1,1,0);          // one partial word
        run(0,1,2000,13001,24576,61440,0,0,0,1,0);     // scalar A at an odd address
        run(1,3,1023,100,7000,56004,1023,1023,1,1,0);  // rows alternate wide/narrow
        run(3,1,2500,4095,9001,20005,0,0,1,1,0);       // misaligned, 1020-byte tiles
        run(0,1,1024,4096,8192,12288,0,0,1,1,0);       // exactly one 256-beat tile
        run(2,1,1021,4097,8193,12289,0,0,1,1,0);       // misaligned, 256 beats
        transfer(7,1,9000,1,4096,0,20480,0,0,0);       // aligned copy, 1 KiB bursts
        transfer(7,1,5000,1,4099,0,20483,0,0,0);       // same alignment, odd start
        transfer(7,1,5000,1,4097,0,20482,0,0,0);       // byte copy path
        reduction(3,2500,4093,27008);
        transfer(7,1,666,1,4093,0,16381,0,0,0);
        transfer(7,1,666,1,4093,0,16382,0,0,0);
        transfer(8,8,64,5,8256,0,12416,320,64,0);
        transfer(10,7,512,1,5376,64,12001,0,0,0);
        transfer(10,7,512,1,5376,64,12001,0,0,1);
        reduction(6,512,4093,27008);
        reduction(4,125,8190,27008);
        reduction(2,1,9,27008);
        quantized_mean(7,512,4003,12288,16381);
        quantized_mean(2,3000,4096,12288,20001);
        lookup(4093,8192,16381,379,-128,0);
        lookup(213,8192,32769,8,127,1);
        softmax(11,125,4093,9216,16381);
        softmax(5,1,2701,9216,16381);
        $display("PASS: %0d commands, %0d checked result bytes and untouched memory", cases, checks);
        $finish;
    end
    initial begin #50000000; $fatal(1,"watchdog"); end
endmodule

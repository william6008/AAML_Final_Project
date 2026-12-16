`timescale 1ns / 1ps
module bert_scalar_tb;
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0, start=0;
    reg [6:0] command;
    reg [31:0] rs1,rs2;
    wire done;
    wire [31:0] result;
    bert_scalar dut(.*);
    string input_path;
    integer vectors, got, count, op;
    reg [31:0] a,b,expected;
    initial begin
        if (!$value$plusargs("vectors=%s",input_path)) $fatal(1,"Use +vectors=...");
        vectors=$fopen(input_path,"r");
        if (!vectors) $fatal(1,"Could not open vectors");
        repeat (3) @(negedge clk);
        rst_n=1;
        count=0;
        while (!$feof(vectors)) begin
            got=$fscanf(vectors,"%d %h %h %h\n",op,a,b,expected);
            if (got==4) begin
                @(negedge clk); command=op[6:0]; rs1=a; rs2=b; start=1;
                @(negedge clk); start=0;
                while (!done) @(negedge clk);
                if (result!==expected)
                    $fatal(1,"op=%d a=%h b=%h gave %h expected %h",op,a,b,result,expected);
                count=count+1;
            end
        end
        if (count==0) $fatal(1,"No vectors");
        $display("PASS: %0d scalar conversion commands",count);
        $finish;
    end
    initial begin #10000000; $fatal(1,"watchdog"); end
endmodule

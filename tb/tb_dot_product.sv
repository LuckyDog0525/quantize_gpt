module tb_dot_product;
    localparam int N = 64;

    logic signed [7:0]  x_mem [0:N-1];
    logic signed [7:0]  w_mem [0:N-1];
    logic signed [31:0] golden_mem [0:0];
    logic signed [31:0] acc_out;

    integer fd;

    dot_product #(
        .N(N)
    ) dut (
        .x_vec(x_mem),
        .w_vec(w_mem),
        .acc_out(acc_out)
    );

    initial begin
        $readmemh("artifacts/vectors/dot_product/x.mem", x_mem);
        $readmemh("artifacts/vectors/dot_product/w.mem", w_mem);
        $readmemh("artifacts/vectors/dot_product/golden_acc.mem", golden_mem);

        #1;

        fd = $fopen("sim/outputs/dot_product_out.txt", "w");
        if (fd == 0) begin
            $display("FAIL: could not open output file");
            $fatal;
        end
        $fdisplay(fd, "%0d", acc_out);
        $fclose(fd);

        if (acc_out !== golden_mem[0]) begin
            $display("FAIL: acc_out=%0d golden=%0d", acc_out, golden_mem[0]);
            $fatal;
        end

        $display("PASS: acc_out=%0d", acc_out);
        $finish;
    end
endmodule

module dot_product #(
    parameter int N = 64
) (
    input  logic signed [7:0]  x_vec [0:N-1],
    input  logic signed [7:0]  w_vec [0:N-1],
    output logic signed [31:0] acc_out
);
    integer i;
    logic signed [15:0] prod_i;
    logic signed [31:0] acc_next;

    always @* begin
        acc_next = 32'sd0;
        for (i = 0; i < N; i = i + 1) begin
            prod_i = x_vec[i] * w_vec[i];
            acc_next = acc_next + {{16{prod_i[15]}}, prod_i};
        end
        acc_out = acc_next;
    end
endmodule

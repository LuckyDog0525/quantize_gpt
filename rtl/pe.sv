module pe (
    input  logic signed [7:0]  a,
    input  logic signed [7:0]  b,
    output logic signed [15:0] product
);
    always_comb begin
        product = a * b;
    end
endmodule


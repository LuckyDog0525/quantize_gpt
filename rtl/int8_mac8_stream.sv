`timescale 1ns/1ps

module int8_mac8_stream (
    input  logic               clk,
    input  logic               rst_n,

    input  logic               start,
    input  logic               valid,
    input  logic               last,
    input  logic [63:0]        x_word,
    input  logic [63:0]        w_word,

    output logic               ready,
    output logic               done,
    output logic signed [31:0] acc_out
);
    logic signed [31:0] acc_reg;
    logic signed [31:0] chunk_sum;
    logic signed [31:0] acc_next;

    integer i;
    logic signed [7:0] x_lane;
    logic signed [7:0] w_lane;
    logic signed [15:0] product;

    assign ready = 1'b1;
    assign acc_next = (start ? 32'sd0 : acc_reg) + chunk_sum;

    always @* begin
        chunk_sum = 32'sd0;
        if (valid) begin
            for (i = 0; i < 8; i = i + 1) begin
                x_lane = x_word[i*8 +: 8];
                w_lane = w_word[i*8 +: 8];
                product = x_lane * w_lane;
                chunk_sum = chunk_sum + {{16{product[15]}}, product};
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg <= 32'sd0;
            acc_out <= 32'sd0;
            done <= 1'b0;
        end else begin
            done <= 1'b0;

            if (start && !valid) begin
                acc_reg <= 32'sd0;
                acc_out <= 32'sd0;
            end

            if (valid) begin
                acc_reg <= acc_next;
                if (last) begin
                    acc_out <= acc_next;
                    done <= 1'b1;
                end
            end
        end
    end
endmodule

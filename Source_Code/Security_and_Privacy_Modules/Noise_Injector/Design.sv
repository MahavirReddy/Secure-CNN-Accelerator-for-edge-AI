module differential_privacy_noise_injector (
    input  logic        clk,
    input  logic        resetn,
    input  logic        inject_noise,
    input  logic [3:0]  class_in,
    input  logic        cnn_done,
    output logic [3:0]  class_out
);

    logic [3:0] lfsr;
    logic [3:0] noise_offset;
    logic [4:0] noisy_class_sum;

    // Keep the perturbation in the valid CIFAR class range. The old XOR
    // expression class_in ^ (class_in ^ lfsr) reduced to lfsr, discarding
    // the classifier result entirely.
    assign noise_offset = lfsr % 4'd10;
    assign noisy_class_sum = {1'b0, class_in} + {1'b0, noise_offset};

    always_ff @(posedge clk or negedge resetn) begin
        if (!resetn) begin
            lfsr <= 4'b1111;
        end
        else begin
            lfsr <= {lfsr[2:0], lfsr[3] ^ lfsr[1]};
        end
    end

    always_ff @(posedge clk or negedge resetn) begin
        if (!resetn)
            class_out <= 4'b0000;
        else if (inject_noise && cnn_done)
            class_out <= (noisy_class_sum >= 5'd10)
                       ? noisy_class_sum - 5'd10
                       : noisy_class_sum[3:0];
        else
            class_out <= class_in;
    end

endmodule


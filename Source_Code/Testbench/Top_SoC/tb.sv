module Top_SOC_Module_tb;
    logic clk;
    logic rst;
    logic pipeline;
    logic [6:0] switches;
    logic [6:0] leds;
    logic       done;
    logic [3:0] predicted_class;
    logic [3:0] raw_cnn_class;

    Top_SOC_Module dut (
        .clk(clk),
        .rst(rst),
        .pipeline(pipeline),
        .switches(switches),
        .leds(leds),
        .done(done)
    );

    // The LED peripheral is an ALU history display, not the CNN class output.
    // Read the execute stage's captured CNN result for this simulation report.
    assign predicted_class = dut.cpu_inst.execute_inst.predicted_class_reg;
    assign raw_cnn_class = dut.cpu_inst.execute_inst.u_cnn.predicted_class_raw;

    always @(posedge clk) begin
        if (dut.cpu_inst.execute_inst.u_cnn.inference_done)
            $display("Privacy trace: raw=%0d noise_enable=%b injected=%b offset=%0d secure=%b result=%0d",
                     dut.cpu_inst.execute_inst.u_cnn.predicted_class_raw,
                     dut.cpu_inst.execute_inst.u_cnn.inject_noise,
                     dut.cpu_inst.execute_inst.u_cnn.inject,
                     dut.cpu_inst.execute_inst.u_cnn.u_noise.noise_offset,
                     dut.cpu_inst.execute_inst.u_cnn.secure_mode_active,
                     dut.cpu_inst.execute_inst.u_cnn.predicted_class_out);
    end


    initial clk = 0;
    always #10 clk = ~clk;
    string cifar10_classes [0:15] = '{
        "AIRPLANE", "AUTOMOBILE", "BIRD", "CAT", "DEER",
        "DOG", "FROG", "HORSE", "SHIP", "TRUCK",
        "LOCKED", "LOCKED", "LOCKED", "LOCKED", "LOCKED", "LOCKED"
    };

    initial begin
        rst = 1;
        pipeline = 1;
        switches = 7'b0100000;
        #100;
        rst = 0;
        #12000;
        wait (done);
        #1000;

        $display("\n--- CIFAR-10 CNN INFERENCE COMPLETE ---");
        $display("Raw CNN argmax: %0d | Class name: %s",
                 raw_cnn_class, cifar10_classes[raw_cnn_class]);
        $display("After privacy processing: %0d | Class name: %s",
                 predicted_class, cifar10_classes[predicted_class]);
        $display("NOTICE: bundled CIFAR weights and biases are zero-filled; the raw class is a tie-break result, not a trained prediction.");

        #10 $finish;
    end

endmodule


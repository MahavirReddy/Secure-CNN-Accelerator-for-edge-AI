module CNN_Accelerator_Engine_tb;

    logic clk;
    logic resetn;
    logic start;
    logic [3:0] predicted_digit;
    logic done;
    logic pipeline;
    logic [4:0] input_image_index;
    integer out_i;
    integer expected_digit;
    bit check_expected;
    string digit_labels [0:9] = '{"ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE"};

    initial clk = 0;
    always #5 clk = ~clk;

    MNIST_CNN_Accelerator_Engine uut (
        .clk(clk),
        .resetn(resetn),
        .start(start),
        .pipeline(pipeline),
        .input_image_index(input_image_index),
        .predicted_digit(predicted_digit),
        .done(done)
    );

    initial begin

        expected_digit = -1;
        check_expected = $value$plusargs("EXPECTED=%d", expected_digit);
        if (check_expected && (expected_digit < 0 || expected_digit > 9))
            $fatal(1, "EXPECTED must be a digit from 0 through 9");
        resetn = 0;
        start = 0;
        pipeline = 1;
        input_image_index = 1;
        #10;
        resetn = 1;

        #10;
        start = 1;

        #20;

        wait (done == 1);

        $display("Predicted Digit: %0d (%s)", predicted_digit, digit_labels[predicted_digit]);
        $display("Output scores (digit 0 through 9):");
        for (out_i = 0; out_i < 10; out_i = out_i + 1)
            $display("  %0d: %0d", out_i, $signed(uut.output_buffer[out_i]));
        if (check_expected) begin
            $display("Expected Digit: %0d", expected_digit);
            if (int'(predicted_digit) == expected_digit) begin
                $display("Match: PASS");
            end else begin
                $display("Match: FAIL");
                $fatal(1, "CNN prediction %0d did not match expected digit %0d",
                       predicted_digit, expected_digit);
            end
        end else begin
            $display("Label check skipped (pass +EXPECTED=<0..9> to enable)");
        end

        #10;
        $finish;
    end
endmodule


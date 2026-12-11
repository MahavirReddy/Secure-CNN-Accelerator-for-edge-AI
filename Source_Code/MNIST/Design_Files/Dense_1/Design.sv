module dense_layer_1600_to_128(
    input  wire        clk,
    input  wire        resetn,
    input  wire        start,
    input  wire [31:0] read_addr,
    output wire [31:0] read_data,
    output reg         done
);

    typedef enum logic [2:0] {
        IDLE,
        MAX_WAIT,
        LOAD_INPUT,
        LOAD_WAIT,
        LOAD_CAPTURE,
        COMPUTE,
        STORE,
        DONE
    } state_t;

    state_t state;

    localparam IN_DIM = 1600;
    localparam OUT_DIM = 128;
    localparam CHUNK_SIZE = 200;
    localparam NUM_CHUNKS = 8;
    localparam integer DENSE1_SHIFT = 6;

    reg signed [31:0] biases  [0:OUT_DIM-1];
    reg signed [7:0] weights [0:OUT_DIM*IN_DIM-1];
    reg signed [7:0] input_vector [0:IN_DIM-1];
    reg signed [31:0] output_vector [0:OUT_DIM-1];
    reg signed [31:0] scaled_output;
    reg [7:0] activation;

    integer i;
    reg [7:0] out_idx;
    reg [11:0] in_idx;
    reg [2:0] chunk_idx;

    wire [127:0] bram_dout;
    reg  [31:0] bram_addr_a;
    reg         bram_en_a;
    reg  [15:0] bram_we_a;
    reg  [127:0] bram_din_a;
    reg         bram_en_b;

    assign read_data =
        (read_addr[1:0] == 2'd0) ? bram_dout[127:96] :
        (read_addr[1:0] == 2'd1) ? bram_dout[95:64] :
        (read_addr[1:0] == 2'd2) ? bram_dout[63:32] :
                                   bram_dout[31:0];

    dense_128_bram_wrapper output_bram (
        .BRAM_PORTA_0_addr(bram_addr_a),
        .BRAM_PORTA_0_clk(clk),
        .BRAM_PORTA_0_din(bram_din_a),
        .BRAM_PORTA_0_dout(),
        .BRAM_PORTA_0_en(bram_en_a),
        .BRAM_PORTA_0_we(bram_we_a),
        // read_addr is a scalar feature index; the 128-bit BRAM uses byte offsets.
        .BRAM_PORTB_0_addr((read_addr >> 2) << 4),
        .BRAM_PORTB_0_clk(clk),
        .BRAM_PORTB_0_din(128'd0),
        .BRAM_PORTB_0_dout(bram_dout),
        .BRAM_PORTB_0_en(bram_en_b),
        .BRAM_PORTB_0_we(16'd0)
    );

    reg [31:0] mp_read_addr;
    wire [7:0] mp_read_data;
    reg        mp_start;
    wire       mp_done;

    maxpool2d_2x2_stride2_64ch_flatten maxpool_inst (
        .clk(clk),
        .resetn(resetn),
        .start(mp_start),
        .read_addr(mp_read_addr),
        .read_data(mp_read_data),
        .done(mp_done)
    );

    // Load eight 200-input blocks that together form the 128x1600 matrix.
    reg signed [31:0] mac_acc;
    integer mac_i;

    // Load the eight supplied dense1 parameter blocks in output-major order.
    initial begin
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/dense1_weights_block0.mem", weights, 0, 25599);
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/dense1_weights_block1.mem", weights, 25600, 51199);
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/dense1_weights_block2.mem", weights, 51200, 76799);
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/dense1_weights_block3.mem", weights, 76800, 102399);
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/dense1_weights_block4.mem", weights, 102400, 127999);
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/dense1_weights_block5.mem", weights, 128000, 153599);
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/dense1_weights_block6.mem", weights, 153600, 179199);
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/dense1_weights_block7.mem", weights, 179200, 204799);
        $readmemh("Source_Code/MNIST/Design_Files/Dense_1/mnist_dense1_bias.mem", biases);
    end

    always @(posedge clk) begin
        if (!resetn) begin
            state <= IDLE;
            done <= 0;
            bram_en_a <= 0;
            bram_we_a <= 0;
            bram_addr_a <= 0;
            bram_din_a <= 0;
            out_idx <= 0;
            in_idx <= 0;
            chunk_idx <= 0;
            for (i = 0; i < OUT_DIM; i = i + 1)
                output_vector[i] <= 0;
            mp_start <= 0;
            mp_read_addr <= 0;
        end else begin
            case (state)
                IDLE: begin
                    done <= 0;
                    if (start) begin
                        mp_start <= 1;
                        state <= MAX_WAIT;
                    end
                end
                MAX_WAIT: begin
                    mp_start <= 0;
                    if (mp_done) begin
                        in_idx <= 0;
                        state <= LOAD_INPUT;
                    end
                end
                LOAD_INPUT: begin
                    mp_read_addr <= in_idx;
                    state <= LOAD_WAIT;
                end
                LOAD_WAIT: begin
                    // Allow the synchronous pool BRAM read to reach mp_read_data.
                    state <= LOAD_CAPTURE;
                end
                LOAD_CAPTURE: begin
                    input_vector[in_idx] <= $signed(mp_read_data);
                    if (in_idx < IN_DIM - 1) begin
                        in_idx <= in_idx + 1;
                        state <= LOAD_INPUT;
                    end else begin
                        in_idx <= 0;
                        chunk_idx <= 0;
                        out_idx <= 0;
                        state <= COMPUTE;
                    end
                end
                COMPUTE: begin
                    if (out_idx < OUT_DIM) begin
                        if (chunk_idx == 0) output_vector[out_idx] = biases[out_idx];
                        for (mac_i = 0; mac_i < CHUNK_SIZE; mac_i = mac_i + 1) begin
                            mac_acc = weights[chunk_idx * OUT_DIM * CHUNK_SIZE + out_idx * CHUNK_SIZE + mac_i]
                                      * input_vector[chunk_idx * CHUNK_SIZE + mac_i];
                            output_vector[out_idx] = output_vector[out_idx] + mac_acc;
                        end
                        if (chunk_idx < NUM_CHUNKS - 1) begin
                            chunk_idx <= chunk_idx + 1;
                        end else begin
                            chunk_idx <= 0;
                            out_idx <= out_idx + 1;
                        end
                    end else begin
                        out_idx <= 0;
                        chunk_idx <= 0;
                        state <= STORE;
                    end
                end
                STORE: begin
                    if (out_idx < OUT_DIM) begin
                        scaled_output = output_vector[out_idx] >>> DENSE1_SHIFT;
                        if (scaled_output <= 0) activation = 8'd0;
                        else if (scaled_output >= 127) activation = 8'd127;
                        else activation = scaled_output[7:0];
                        bram_addr_a <= (out_idx >> 2) * 16;
                        case (out_idx % 4)
                            2'd0: bram_din_a[127:96] <= {24'd0, activation};
                            2'd1: bram_din_a[95:64]  <= {24'd0, activation};
                            2'd2: bram_din_a[63:32]  <= {24'd0, activation};
                            2'd3: bram_din_a[31:0]   <= {24'd0, activation};
                        endcase
                        bram_en_a <= 1;
                        bram_we_a <= 16'hffff;
                        bram_en_b <= 0;
                        out_idx <= out_idx + 1;
                    end else begin
                        bram_en_a <= 0;
                        bram_we_a <= 0;
                        state <= DONE;
                    end
                end
                DONE: begin
                    done <= 1;
                    bram_en_b <= 1;
                end
            endcase
        end
    end
endmodule


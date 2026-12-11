module wishbone_ram #(
    parameter logic [31:0] ADDRESS = 32'h00000000,
    parameter logic [31:0] SIZE    = 1024
)(
    input  logic clk,
    input  logic rst,
    input  logic [1:0] mode,
    wishbone_interface.slave port_a
);

    localparam int WORD_COUNT = SIZE / 4;

    logic [31:0] mem_init           [0:WORD_COUNT-1];

    logic [$clog2(WORD_COUNT)-1:0] idx_a;
    logic [31:0] selected_word;
    logic ack_a_pending;

    initial begin
        // Simulation and the repository README use the repository root as
        // the working directory, so resolve the bundled image from there.
        $readmemh("Source_Code/Instruction_RAM/cnn.mem", mem_init);

        for (int i = 0; i < WORD_COUNT; i++) begin
            if (mem_init[i]           === 32'bx) mem_init[i]           = 32'h00000013;
        end
    end

    // NOTE (fix): 'instruc' was a module-scope integer incremented inside
    // an always_comb block (instruc = instruc + 1). Since the block reads
    // the same variable it writes, this is a combinational self-loop --
    // it re-triggers itself indefinitely and never settles (Verilator:
    // "Settle region did not converge"). This block is debug-only
    // ($display of loaded instructions when mode==2'b01) and does not
    // drive selected_word or any port, so it is rewritten as an
    // edge-triggered block with a local scratch variable instead of the
    // persistent one, removing the feedback loop while keeping identical
    // debug output.
    always @(mode) begin
        if (mode == 2'b01) begin
            automatic integer instruc_local = 0;
            for (int i = 0; i < 21; i++) begin
                if (mem_init[i]==32'h00000013) begin instruc_local=instruc_local+1; end
                else $display("[INIT/CNN] mem[%0d] = %h", i-instruc_local, mem_init[i]);
            end
        end
    end

    always_comb begin
        case (mode)
            2'b01: selected_word = mem_init[idx_a];
            default: selected_word = 32'h00000013;
        endcase
    end

    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            port_a.ack      <= 0;
            port_a.dat_miso <= 0;
            ack_a_pending   <= 0;
        end else begin
            port_a.ack <= 0;
            // A Wishbone master keeps CYC/STB asserted until it observes ACK.
            // Hold the request as consumed through that ACK edge, and only
            // re-arm after the master releases the request. Otherwise this
            // RAM can accept the same instruction twice on consecutive cycles.
            if (!port_a.cyc || !port_a.stb) begin
                ack_a_pending <= 0;
            end else if (!ack_a_pending) begin
                idx_a = (port_a.adr - ADDRESS) >> 2;
                if (idx_a < WORD_COUNT)
                    port_a.dat_miso <= selected_word;
                else
                    port_a.dat_miso <= 32'h00000013;
                ack_a_pending <= 1;
            end else if (ack_a_pending) begin
                port_a.ack <= 1;
                // Keep pending asserted until CYC/STB are deasserted.
            end
        end
    end

endmodule


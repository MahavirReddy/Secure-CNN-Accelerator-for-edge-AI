# Secure CNN Accelerator for Edge AI

A privacy-aware RISC-V SoC with a CNN accelerator implemented for the Zynq ZedBoard.

## Repository layout

- `Source_Code/` - SystemVerilog RTL, testbenches, memory primitives, and model data.
- `proj_mnist_9PE/` - Vivado project for MNIST with 9 processing elements.
- `proj_mnist_144PE/` - Vivado project for MNIST with 144 processing elements.
- `proj_cifar10_9PE/` - Vivado project for CIFAR-10 with 9 processing elements.
- `proj_cifar10_144PE/` - Vivado project for CIFAR-10 with 144 processing elements.

Generated Vivado caches, simulations, checkpoints, waveforms, and implementation binaries are excluded.

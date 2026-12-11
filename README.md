# Secure CNN Accelerator for Edge AI

A collection of RTL, testbenches, Vivado metadata, and reports for a privacy-aware RISC-V SoC with a CNN accelerator targeting the Zynq ZedBoard platform.

## Repository layout

- `Source_Code/` - SystemVerilog RTL, testbenches, memory primitives, and model data.
- `proj_mnist_9PE/` - Vivado metadata and reports for an MNIST variant with a name indicating 9 processing elements.
- `proj_mnist_144PE/` - Vivado metadata and reports for an MNIST variant with a name indicating 144 processing elements.
- `proj_cifar10_9PE/` - Vivado metadata and reports for a CIFAR-10 variant with a name indicating 9 processing elements.
- `proj_cifar10_144PE/` - Vivado metadata and reports for a CIFAR-10 variant with a name indicating 144 processing elements.

## Verification status

- The RTL and Vivado project metadata have been statically reviewed, but they have not been proven to synthesize or run together from this checkout.
- The Vivado `.xpr` files reference source directories (`rtl/`, `mem/`, and `sim/`) that are not included in this repository. They also reference a missing ZedBoard constraints file and differ from the checked-in top module names.
- CIFAR-10 weight and bias hex files currently contain zero-filled values. CIFAR-10 inference results are therefore tie-break or default outputs, not trained classifications.
- The checked-in MNIST and CIFAR-10 testbenches are partial; not every module port or SoC slave path is exercised.
- The four Vivado projects embed Windows-specific machine paths and may require reconfiguration for a local Vivado installation.
- Vivado timing and routing reports are retained as build evidence, but they do not verify complete hardware behavior or reproducibility.

Generated Vivado caches, simulations, checkpoints, waveforms, and implementation binaries are excluded from version control.

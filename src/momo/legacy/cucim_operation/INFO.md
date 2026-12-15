# cuCIM distance transform

This directory contains portions of [cuCIM 23.02](https://github.com/rapidsai/cucim/tree/v23.02.00) vendored for Windows compatibility. MoMo uses the 3D distance transform only. Changes include local imports, a local 3D header path and a fallback when the optional elementwise padding kernel is absent.

The cuCIM Apache 2.0 notice is in `LICENSE`. The PBA+ kernel in `pba_kernels_3d.h` refers to upstream's `3rdparty/LICENSE.pba+`, included here as `LICENSE.pba+`. CuPy and NumPy notices for the padding implementation are included alongside it. See the [original third-party notices](https://github.com/rapidsai/cucim/tree/v23.02.00/3rdparty).

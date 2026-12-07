# mdapy-cuda12

The GPU part of [MDAPY](https://github.com/mushroomfire/mdapy), built with CUDA 12
for NVIDIA GPUs from the V100 on (compute capability 7.0), for Windows on x86-64 and Linux on
x86-64 and ARM (aarch64, as the GH200 and GB200). It needs an NVIDIA driver
supporting CUDA 12. Install it with MDAPY,
at the same version:

```bash
pip install "mdapy[cuda12]"
```

MDAPY then runs its potentials and molecular dynamics on the GPU with `device="cuda"`.
See [On the GPU](https://mushroomfire.github.io/mdapy/user-guide/simulation/gpu/).

The package also holds MDAPY's plane-wave DFT, which runs on MDAPY's own kernels.
To compare it with NVIDIA's cuBLAS, cuFFT and cuSOLVER (`DFT(kernels="vendor")`), the
extra `cuda12-vendor` installs them with this package from NVIDIA's own packages on PyPI (`nvidia-cublas-cu12`,
`nvidia-cufft-cu12`, `nvidia-cusolver-cu12`), which a build of PyTorch for CUDA 12
already has:

```bash
pip install "mdapy[cuda12-vendor]"
```

See [Plane-wave DFT](https://mushroomfire.github.io/mdapy/user-guide/potentials/dft/).

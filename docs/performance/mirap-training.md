# Training a potential

[`train_mirap`](../mlip/training.md) and the `mirap train` of
[mirap](https://github.com/mushroomfire/mirap), a PyTorch program, train the same
[MIRAP](../simulation/potentials/mirap.md) models from the same input file on the same GPU.
mirap runs compiled, its fastest way.

| Case | Frames | Atoms | Elements | A step | Model |
|---|---:|---:|---:|---|---|
| UNEP-v1 | 105 464 | 6 886 241 | 16 | 128 frames | without experts |
| a quarter of UNEP-v1 | 26 300 | 1 705 560 | 16 | 32 frames | X, without experts |
| MatPES | 386 544 | 3 049 029 | 89 | about 30 000 atoms | with 8 experts |

UNEP-v1 is the training set of [Song et al. (2024)](../reference/references.md#song2024),
metals and their alloys; MatPES the PBE structures of
[Kaplan et al. (2025)](../reference/references.md#kaplan2025) kept for training, over the
periodic table. The quarter, for the size X, was drawn once at random. A tenth of the frames
is held out, of the quarter 2300; the cutoffs are 6 Å and 5 Å, the learning rate of X is 1e-3,
and the other settings are those both programs start from.

## Results

One NVIDIA Tesla V100-PCIE-32GB (driver 580.173.02) and 6 cores of an Intel Xeon Gold 6134,
S, M and L in one job, XL in another and X in a third, both programs in each:

- MDAPY 2.4.0a2, branch `mirap-train`, for XL `mirap-train-xl` and for X
  `mirap-train-x`, built with CUDA 12.6.2 and GCC 13.3.0.
- mirap 1.1.0 with PyTorch 2.14.0 for CUDA 12.6.

The time of an epoch in seconds: every training frame once, and the errors of all frames;
and the most memory the arrays of the program held on the GPU; for X, all that the driver
shows as held on it.

| Case | Size | mirap (s) | MDAPY (s) | Ratio | mirap (GiB) | MDAPY (GiB) |
|---|---|---:|---:|---:|---:|---:|
| UNEP-v1 | S | 15.4 | 10.0 | 1.54 | 0.95 | 0.31 |
| UNEP-v1 | M | 32.1 | 17.3 | 1.86 | 1.80 | 0.68 |
| UNEP-v1 | L | 56.1 | 33.8 | 1.66 | 2.84 | 1.34 |
| UNEP-v1 | XL | 90.7 | 64.4 | 1.41 | 4.13 | 2.17 |
| a quarter of UNEP-v1 | X | 574.8 | 307.9 | 1.87 | 27.8 | 13.7 |
| MatPES | S | 6.2 | 5.7 | 1.08 | 2.42 | 1.22 |
| MatPES | M | 15.6 | 9.9 | 1.57 | 5.48 | 2.13 |
| MatPES | L | 35.6 | 21.1 | 1.69 | 10.20 | 2.92 |
| MatPES | XL | 57.4 | 37.5 | 1.53 | 17.32 | 3.98 |

- **An epoch** takes mirap 1.4 to 1.9 times as long as MDAPY, and 1.1 times for S on MatPES.
- **The memory** mirap holds on the GPU is 1.9 to 4.4 times that of MDAPY.
- **The first epoch** of mirap, in which it compiles, takes 141 to 361 s, and 670 s for X
  with the compiled code of an earlier run at hand; that of MDAPY takes as long as the others.

## How it was measured

- Five epochs of each training, of X two with MDAPY and three with mirap. The time is the
  one each program writes in its `loss.out`, the median of the epochs after the first, in which
  mirap compiles.
- The checkpoint after each epoch is not in that time in either program, nor are the reading
  of the frames before the first epoch and the errors of the final model after the last.

## Running it

The comparison is `benchmarks/mirap_training.py` in the source repository. It writes the
input that both programs read, and runs one of them:

```bash
python benchmarks/mirap_training.py input unep.xyz M unep-M.toml batch_size=128 mole_experts=false
python benchmarks/mirap_training.py input matpes.xyz M matpes-M.toml batch_atoms=30000
python benchmarks/mirap_training.py mdapy unep-M.toml unep-M-mdapy
python benchmarks/mirap_training.py mirap unep-M.toml unep-M-mirap
```

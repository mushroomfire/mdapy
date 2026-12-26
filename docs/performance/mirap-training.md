# Training a potential

This page compares [`train_mirap`](../mlip/training.md) of MDAPY with the command
`mirap train` of [mirap](https://github.com/mushroomfire/mirap), a PyTorch program. Both
train the same [MIRAP](../simulation/potentials/mirap.md) models from the same input file on
the same GPU. mirap runs with its models compiled, which is its fastest mode.

| Case | Frames | Atoms | Elements | A step | Model |
|---|---:|---:|---:|---|---|
| UNEP-v1 | 105 464 | 6 886 241 | 16 | 128 frames | without experts |
| a quarter of UNEP-v1 | 26 300 | 1 705 560 | 16 | 32 frames | X, without experts |
| MatPES | 386 544 | 3 049 029 | 89 | about 30 000 atoms | with 8 experts |

UNEP-v1 is the training set of [Song et al. (2024)](../reference/references.md#song2024) for
metals and their alloys. MatPES is the set of r²SCAN calculations, version 2025.2, of
[Kaplan et al. (2025)](../reference/references.md#kaplan2025), with 89 elements from all over
the periodic table. About a tenth of the frames is held out for validation, and the cutoffs
are 6 Å and 5 Å. The size X is trained on a quarter of UNEP-v1, drawn once at random, of which
2300 frames are held out, with a learning rate of 1e-3. All other settings are the defaults that
the two programs share.

## Results

The trainings ran on one NVIDIA Tesla V100-PCIE-32GB (driver 580.173.02) with 6 cores of an
Intel Xeon Gold 6134. The sizes S, M and L ran in one job, XL in another and X in a third, with
both programs in each job:

- MDAPY 2.4.0a2, built with CUDA 12.6.2 and GCC 13.3.0 from the branch `mirap-train`, for
  XL from `mirap-train-xl` and for X from `mirap-train-x`.
- mirap 1.1.0 with PyTorch 2.14.0 for CUDA 12.6.

The table lists the time of an epoch in seconds. In an epoch the program trains on every
training frame once and computes the errors of all frames. The memory is the most that the
arrays of the program used on the GPU. For X it is all the memory in use on the GPU, as the
driver shows it.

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

- **An epoch** takes mirap 1.4 to 1.9 times as long as MDAPY, except for S on MatPES, where it
  takes 1.1 times as long.
- **The GPU memory** that mirap uses is 1.9 to 4.4 times that of MDAPY.
- **The first epoch** of mirap takes 141 to 361 s, because mirap compiles the model in it. For X it
  takes 670 s, although the compiled code of an earlier run was at hand. The first epoch of MDAPY
  takes as long as the others.

## How it was measured

- Each training ran for five epochs, but that of X for two with MDAPY and three with mirap.
  The time is the one that each program writes to its `loss.out`. The table gives the median
  of the epochs after the first, so the time that mirap needs for compiling does not count.
- For both programs, this time does not include reading the frames before the first epoch,
  writing the checkpoint after each epoch, or computing the errors of the final model after
  the last.

## Running it

The script is `benchmarks/mirap_training.py` in the source repository. It writes the input
that both programs read, and runs one of them:

```bash
python benchmarks/mirap_training.py input unep.xyz M unep-M.toml batch_size=128 mole_experts=false
python benchmarks/mirap_training.py input matpes.xyz M matpes-M.toml batch_atoms=30000
python benchmarks/mirap_training.py mdapy unep-M.toml unep-M-mdapy
python benchmarks/mirap_training.py mirap unep-M.toml unep-M-mirap
```

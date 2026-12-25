# MIRAP

`MIRAP(path)` reads a model of [mirap](https://github.com/mushroomfire/mirap), the
Moment-Invariant Radial–Angular Potential, from the model file that mirap writes
(its first line is `mirap 4`, `mirap 5` for a [magnetic model](#magnetic-models) or
`mirap 6` for a [MIRAP-X model](#mirap-x)), and
computes every property, on the processor or on the GPU. The universal models of mirap
for 89 elements, in five sizes, are in the releases of
[MIRAP_models](https://github.com/mushroomfire/MIRAP_models); mirap's [Pretrained
models](https://mushroomfire.github.io/mirap/latest/models/) says which one to take. A
model of your own comes from [`train_mirap`](../../mlip/training.md), or from `mirap train`
(see [mirap's documentation](https://mushroomfire.github.io/mirap/)).

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-omat.txt.xz
potential = MIRAP("mirap-m-omat.txt.xz", device="cuda")
aluminium = build_crystal("fcc", 4.04, elements="Al", repeat=10)
result = potential.compute(aluminium, ("energy", "forces", "virial"))
descriptors = potential.descriptors(aluminium)  # (N, D)
```

| Parameter | Type | Meaning |
|---|---|---|
| `path` | str or path-like | the model file, plain or compressed as `.xz`, `.gz` or `.bz2` |
| `device` | str | `"cpu"`, or `"cuda"` to compute on the GPU: see [On the GPU](../gpu.md) |
| `precision` | str or `None` | on the GPU `"mixed"` (by default) or `"double"`; the processor computes in double precision only |

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str | the model file |
| `elements` | tuple of str | the elements of the model, in the order of the file |
| `cutoff` | float64 | the largest cutoff of the model in Å |
| `magnetic` | bool | whether the model takes the magnetic moments of the atoms |
| `moment_range` | dict or `None` | of a magnetic model, the largest moment of each element in its training data in μ<sub>B</sub>; `None` where the file does not tell |

| Method | Returns |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | as every calculator, with the `progress=` and `cancel=` of [Parallelism](../../structures/parallelism.md#progress-and-cancellation) |
| `descriptors(system, *, neighbors=None, progress=None, cancel=None)` | (N, D) descriptors of each atom, the input of the fitting net (mirap's `"fit"` level): the scaled invariants of each atom, then the features of each message layer; computed on the processor, also for a calculator on the GPU. [Choosing frames](../../mlip/selection.md) and the other analyses of descriptors take them |

## The model of a system

A system takes from a model of many elements the model of its own elements, as
mirap's `pair_style mirap/kk` of LAMMPS does: the tables of the other elements
are left out, which changes no result but the time and the memory. A model with
composition experts mixes them by the fractions of the elements of the system, as
mirap trained it: the same atoms in a box of another composition have other
energies. `MIRAP` builds the model when the first system comes and builds it again
only when a system has other elements or another composition; a molecular dynamics
run keeps its model from start to end. On [several processes](../processes.md), with
a GPU each or on the processor, each process computes the atoms of its brick and the
ghosts around it with the model of all the atoms, its experts mixed for the
composition of the whole box, and the run is that of one process, to the rounding of
the forces. The ghosts reach twice the sum of the cutoff and the cutoffs of the message layers,
or on GPUs, but for [MIRAP-X](#mirap-x), the cutoff alone:
the box must be thicker than that, and the skin, along each vector it is cut along.

The energies and forces are those of mirap in double precision, to rounding. In
mixed precision on the GPU, the energies of the atoms are within 1e-5 eV and the
forces within 1e-4 eV/Å of double precision. Both precisions give the same bits in
every run of the same atoms.

The virials of the atoms sum to the virial. With at most one message layer they are
mirap's and give the heat flux, so that [Green–Kubo](../../properties/green-kubo.md)
and [HNEMD](../../properties/hnemd.md) take the model; with more message layers they
do not, and those two refuse it. On the processor, a model with message layers gives the
virials of the atoms only when `atomic_virials` is asked for: with one layer they take more
time than the virial alone.

## Monte Carlo of swaps

The models without message layers, mirap's sizes S, M and L, also drive the
[Monte Carlo of swaps](../swap-monte-carlo.md#with-a-mirap-potential):
atoms of different elements trade places until the arrangement of an alloy is that of
equilibrium.

## Magnetic models

A magnetic model of mirap takes the moments of the atoms too, the column `magmoms`,
(N, 3) in Bohr magnetons, and also gives `mforces`, the field −∂E/∂**m** on each moment
in eV/μ<sub>B</sub>:

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP

potential = MIRAP("iron.txt")  # of `mirap export` from a magnetic model
iron = build_crystal("bcc", 2.8665, elements="Fe", repeat=4)
iron = iron.with_columns(magmoms=np.tile([0.0, 0.0, 2.2], (len(iron), 1)))
result = potential.compute(iron, ("energy", "forces", "mforces"))
```

The moments enter whole, with their directions and their sizes, which need not be those
of the ground state. The energy stays the same when all the moments turn together, the
lattice as it is, and when all of them change sign: the model has no spin-orbit coupling.

A moment larger than the `moment_range` of its element is not refused, though the model
has not learned it: compare the two, above all in a run where the sizes of the moments
are free. On the atoms of an element whose range is 0 `mforces` is a number that no
training data stands behind; the dynamics leaves atoms without a moment as they are.

In [spin-lattice dynamics](../spin-lattice.md) the moments of the atoms move in the field
of the model, on the processor or, with `device="cuda"`, all of it on the GPU. Magnetic
models run in one process. On the GPU the moments enter with at most 12 vector, 4 tensor,
6 angular and 8 geometric channels, to degree 3; mirap's own sizes, 8, 2, 4 and 4 to
degree 2, for which the kernels are made, run fastest.

## MIRAP-X

MIRAP-X adds equivariant message layers to the descriptor of MIRAP: more accurate, and
much slower. Its models run on the GPU alone, with the same calls. The model files of the released
ones are in [version 1.1 of MIRAP_models](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1);
that of a model of your own is written by [`train_mirap`](../../mlip/training.md) with `preset="X"`,
or by `mirap export model.pt mirap-x.txt`, with mirap 1.2.0 or newer:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.simulation import MolecularDynamics

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.1/mirap-x-omat.txt.xz
potential = MIRAP("mirap-x-omat.txt.xz", device="cuda")
nickel = build_crystal("fcc", 3.52, elements="Ni", repeat=12)
with MolecularDynamics(nickel, potential, timestep=0.001) as md:
    md.velocities(300, seed=1)
    md.run(1000, ensemble="nvt", temperature=300)
```

Energies, forces and virials are those of mirap in double precision, to rounding. The
kernels are made for the size of the released models, 64 channels to degree and order 4
with 4 heads; another size raises `InvalidParameter`. In place of a trade of memory for
time that you would have to choose, the kernels keep as many of their intermediate values as the
free memory of the GPU holds and compute the others again: a system that fills the GPU
runs at about three quarters of the speed of a small one, and gives the same results, to
rounding. Two runs of the same atoms agree to rounding too, not to the last bit.

The matrix products, two thirds of the time, run by cuBLAS where the process, the library path (the
CUDA toolkit) or the package `nvidia-cublas-cu12` gives it, and else by MDAPY's own
kernels, slower by a fifth. Variables of the environment, read when a model is
built:

| Variable | Default | Meaning |
|---|---|---|
| `MDAPY_MIRAP_KEEP` | `1` | the share of the intermediate values to keep, 0 to 1, as far as the free memory allows; `0` takes the least memory, for a GPU that other programs share |
| `MDAPY_MIRAP_BLAS` | `1` | `0`: MDAPY's own matrix products |
| `MDAPY_MIRAP_TF32` | `0` | `1`: in mixed precision, the products of cuBLAS in the TF32 format of the Ampere GPUs and later, 10 bits of mantissa: faster, less exact |

Processes of one dynamics or minimization that share a GPU divide its memory evenly for these
values. Parallel tempering, `neb` and path integrals on many processes do not: where they share a
GPU, set `MDAPY_MIRAP_KEEP` lower, or to `0`.

The virials of the atoms add up to the virial only, so that Green–Kubo and HNEMD refuse the
model; the Monte Carlo of swaps and `descriptors` do not take it either.

The kernels are made for one GPU. A run on [several processes](../processes.md) is that of
one, but each GPU computes all the layers of its ghosts too, which for the released models
(cutoffs of 6 Å and, in 4 layers, 5 Å) reach 52 Å to each side: it is faster than one GPU, or
holds more atoms, only where the bricks are much thicker than that.

## Errors

A magnetic model without the column `magmoms` raises `MissingProperty`; moments that are
not finite vectors, and a moment on an element that never had one in the training data
(0 in `moment_range`), raise `InvalidParameter`.

The atoms need an `element` column. Elements the model does not have raise
`InvalidParameter`. A malformed file, or one that does not decompress, raises
[`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError); a
missing one, `FileNotFoundError`. On the GPU an [`Overlay`](overlay.md) does not add
MIRAP.

!!! quote "Please cite"
    [Wu et al. (2026)](../../reference/references.md#wu2026mirap), and the paper of the model.

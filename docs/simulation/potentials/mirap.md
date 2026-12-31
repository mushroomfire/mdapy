# MIRAP

MIRAP, the Moment-Invariant Radial–Angular Potential, is the main machine-learned potential
of MDAPY. The separate program [mirap](https://github.com/mushroomfire/mirap) trains the
models, and `MIRAP(path)` reads the model file that it writes and computes all properties,
on the processor or on the GPU.

You do not always have to train a model. The universal models of mirap cover 89 elements and
come in five sizes. You can download them from
[MIRAP_models](https://github.com/mushroomfire/MIRAP_models), and [Pretrained
models](https://mushroomfire.github.io/mirap/latest/models/) in the documentation of mirap
says which one to choose. To train a model for your own material, use
[`train_mirap`](../../mlip/training.md) in MDAPY or `mirap train` (see [mirap's
documentation](https://mushroomfire.github.io/mirap/)).

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-omat.txt.xz
potential = MIRAP("mirap-m-omat.txt.xz", device="cuda")
aluminum = build_crystal("fcc", 4.04, elements="Al", repeat=10)
result = potential.compute(aluminum, ("energy", "forces", "virial"))
descriptors = potential.descriptors(aluminum)  # (N, D)
```

| Parameter | Type | Meaning |
|---|---|---|
| `path` | str or path-like | the model file, plain or compressed as `.xz`, `.gz` or `.bz2` |
| `device` | str | `"cpu"` (the default) or `"cuda"` for the [GPU](../gpu.md) |
| `precision` | str or `None` | `"mixed"` (the default on the GPU) or `"double"`. The processor always computes in double precision |

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str | the model file |
| `elements` | tuple of str | the elements of the model, in the order of the file |
| `cutoff` | float64 | the largest cutoff of the model in Å |
| `magnetic` | bool | whether the model needs the magnetic moments of the atoms |
| `moment_range` | dict or `None` | for a magnetic model, the largest moment of each element in its training data in μ<sub>B</sub>; `None` if the file does not contain it |

| Method | Returns |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | the results of [every calculator](calculators.md#results). `progress` and `cancel` are explained in [Parallelism](../../structures/parallelism.md#progress-and-cancellation) |
| `descriptors(system, *, neighbors=None, progress=None, cancel=None)` | the (N, D) descriptors of the atoms, which are the input of the fitting net (mirap's `"fit"` level): the scaled invariants of each atom, then the features of each message layer. They are always computed on the processor, even with `device="cuda"`. [Choosing frames](../../mlip/selection.md) and other analyses use them |

The first line of a model file tells which kind of model it contains: `mirap 4` for an
ordinary model, `mirap 5` for a [magnetic model](#magnetic-models) and `mirap 6` for a
[MIRAP-X model](#mirap-x).

## The model of a system

**Only the elements of your system count.** A model for 89 elements contains large tables,
but a system needs only those of its own elements. `MIRAP` leaves the others out, as mirap's
`pair_style mirap/kk` for LAMMPS does. This saves time and memory and does not change the
results.

**The composition can matter.** Some models have composition experts, which are mixed
according to the fractions of the elements in the system, in the same way as when mirap
trained the model. With such a model the energy of an atom depends on the composition of the
whole box, so the same group of atoms has a different energy in a box of another
composition.

`MIRAP` prepares the model when it computes the first system, and again only when a system
has other elements or another composition. During a molecular dynamics run the model
therefore stays the same. This is also true on [several
processes](../processes.md#how-the-box-is-split), where every process uses the elements and
the composition of the whole box.

**Accuracy.** In double precision the energies and forces agree with those of mirap to
rounding. In mixed precision on the GPU, the energies of the atoms differ from double
precision by less than 1e-5 eV and the forces by less than 1e-4 eV/Å. If you repeat a
calculation with the same atoms, you get exactly the same bits, in either precision.

**Heat flux.** To compute a thermal conductivity with
[Green–Kubo](../../properties/green-kubo.md) or [HNEMD](../../properties/hnemd.md), the
model must have at most one message layer. The virials of the atoms are then those of mirap,
from which the heat flux follows. With more message layers they still add up to the total
virial, but they no longer give the heat flux, so both methods refuse the model. On the
processor, a model with message layers computes the virials of the atoms only when you ask
for `atomic_virials`, because with one layer they take more time than the total virial
alone.

## Monte Carlo swaps of atoms { #monte-carlo-of-swaps }

[Monte Carlo swaps of atoms](../swap-monte-carlo.md#with-a-mirap-potential) exchange atoms
of different elements until the arrangement of an alloy is in equilibrium. They work with
models without message layers, which are the sizes S, M and L of mirap, but not with
magnetic models.

## Magnetic models

The energy of a magnetic model depends on the magnetic moments of the atoms as well as on
their positions. The system therefore needs the column `magmoms`, (N, 3) in Bohr magnetons.
You can then ask for `mforces`, the field −∂E/∂**m** on each moment in eV/μ<sub>B</sub>:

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

The model uses each moment as a vector, with its direction and its size, and the sizes need
not be those of the ground state. Spin-orbit coupling is not included, so the energy stays
the same when all moments turn together while the lattice stays as it is. The energy also
stays the same when all moments change sign.

**Moments outside the training data.** `moment_range` tells you how large the moments of
each element were in the training data. MDAPY does not refuse a larger moment, although the
model has not learned it. Compare the two yourself, above all in a run where the sizes of
the moments can change. If the range of an element is 0, the value of `mforces` on its atoms
is not supported by any training data. The dynamics does not change atoms without a moment.

**Dynamics.** In [spin-lattice MD](../spin-lattice.md) the moments move in the field of the
model. With `device="cuda"` the whole simulation runs on the GPU. A run with a magnetic
model uses one process.

**Limits on the GPU.** The part of the model that describes the moments may have at most 12
vector, 4 tensor, 6 angular and 8 geometric channels, up to degree 3. The sizes that mirap
uses by default are 8, 2, 4 and 4 channels up to degree 2. They run fastest because the GPU
code is optimized for them.

## MIRAP-X

MIRAP-X adds equivariant message layers to the descriptor of MIRAP. This makes it more
accurate but also much slower. Its models run only on the GPU, and you use them like any
other MIRAP model. You can download the released models from [version 1.1 of
MIRAP_models](https://github.com/mushroomfire/MIRAP_models/releases/tag/v1.1). You can train
a model of your own with [`train_mirap`](../../mlip/training.md) and `preset="X"`, which
writes the model file. If you train with mirap, write the file with
`mirap export model.pt mirap-x.txt`, which needs mirap 1.2.0 or newer.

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

In double precision the energies, forces and virials agree with those of mirap to rounding.
Two runs with the same atoms also agree to rounding, but not to the last bit. If you train a
MIRAP-X model with mirap, give it the size of the released ones: 64 channels, degree and
order 4, and 4 heads. MDAPY cannot compute other sizes.

**Memory.** To save time, MDAPY keeps as many intermediate values as fit into the free
memory of the GPU and computes the others again when it needs them. You do not have to set
anything for this. A system that fills the GPU runs at about three quarters of the speed of
a small one, and its results are the same to rounding.

**Matrix products.** They take two thirds of the time. On an NVIDIA GPU under Linux, the
library cuBLAS computes them if MDAPY finds it, either loaded in the process already, on the
library path (from the CUDA toolkit) or in the package `nvidia-cublas-cu12`. Otherwise, and
always under Windows, MDAPY uses its own kernels. On a V100 a run then takes only 1 to 3 %
longer, so you do not need to install cuBLAS. On an AMD GPU, MDAPY uses hipBLAS and rocBLAS
of the ROCm of the machine, for the other tiers of MIRAP too. These are part of a full ROCm
installation, and without them a run takes longer.

You can change both with environment variables, which MDAPY reads when it prepares a model:

| Variable | Default | Meaning |
|---|---|---|
| `MDAPY_MIRAP_KEEP` | `1` | the share of the intermediate values to keep, from 0 to 1, as far as the free memory allows. `0` needs the least memory, which helps when other programs use the same GPU |
| `MDAPY_MIRAP_BLAS` | `1` | `0` uses MDAPY's own matrix products instead of cuBLAS or, on AMD GPUs, rocBLAS |
| `MDAPY_MIRAP_TF32` | `0` | `1` lets cuBLAS compute the products in mixed precision in the TF32 format, which has 10 bits of mantissa. This is faster but less exact, and needs an Ampere GPU or a newer one. Without cuBLAS it has no effect |

**Several processes on one GPU.** The processes of one molecular dynamics run or
minimization divide the memory of the GPU evenly. Parallel tempering, `neb` and path
integrals on many processes do not. If their processes share a GPU, set `MDAPY_MIRAP_KEEP`
lower, or to `0`.

**What it does not support.** Green–Kubo and HNEMD refuse a MIRAP-X model, because the
virials of its atoms only add up to the total virial and do not give the heat flux. Monte
Carlo swaps of atoms and `descriptors` do not work with it either.

**Several GPUs.** A simulation can run on [several
processes](../processes.md#with-a-gpu-each) with a GPU each, and its results are the same to
rounding. Each GPU computes the layers only for the atoms in its part of the box. It needs
copies of the atoms around that part, called ghosts, up to the cutoff, which is 6 Å for the
released models, plus the skin. The GPUs exchange the features of the ghosts before each
layer. The intermediate values are also divided among the GPUs, so more of them fit into the
memory. With 16,384 atoms, a step took 1052 ms on one V100, 543 ms on two and 288 ms on four.
The [performance page](../../performance/gpu.md#mirap) also lists the memory in use.

## Errors

`MIRAP` raises
[`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError) when the
file is malformed or cannot be decompressed. It raises `InvalidParameter` for a MIRAP-X
model without `device="cuda"` and for a missing file, where the error is also a
`FileNotFoundError`.

`compute` raises `MissingProperty` when the system has no `element` column or, for a
magnetic model, no `magmoms` column. It raises `InvalidParameter` for:

- an element that the model does not have;
- moments that are not finite vectors;
- a moment on an element that never had one in the training data (0 in `moment_range`);
- a magnetic or MIRAP-X model that is too large for the GPU, as described above.

An [`Overlay`](overlay.md) can contain a MIRAP on the processor, but not on the GPU.

!!! quote "Please cite"
    [Wu et al. (2026)](../../reference/references.md#wu2026mirap), and the paper of the
    model.

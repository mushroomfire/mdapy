<!-- needs: torch -->
# Models of PyTorch

<p class="runs-on" markdown>**Runs on** the processor, on many processes · a GPU of PyTorch, the steps of the dynamics on the processor · LAMMPS has such models through `pair_style mliap` and the pair styles of each model</p>

`Torch(model)` computes the energies, forces and virials of a machine-learned
potential written in PyTorch: a model compiled ahead of time by AOTInductor into a
`.pt2` package, which runs without Python code of the model, or a
`torch.nn.Module`. It needs PyTorch, `pip install mdapy[torch]`, or the build of
[pytorch.org](https://pytorch.org) for your GPU.
The PyTorch of PyPI is built with CUDA 13 on Linux and no longer computes on a V100, which
needs a build with CUDA 12.6: `torch.cuda.get_arch_list()` must name `sm_70`.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import Torch
from mdapy.simulation import MolecularDynamics

potential = Torch("model.pt2")  # its elements and cutoff from the package
iron = build_crystal("bcc", 2.83, elements="Fe", repeat=10)
result = potential.compute(iron, ("energy", "forces", "virial"))
with MolecularDynamics(iron, potential, timestep=0.001) as md:
    md.velocities(300, seed=1)
    md.run(1000, ensemble="nvt", temperature=300)
```

| Parameter | Type | Meaning |
|---|---|---|
| `model` | str, path-like or `torch.nn.Module` | the `.pt2` package, or the module |
| `elements` | sequence of str or `None` | the elements of the types of the model, in their order, in place of those of the model |
| `cutoff` | float64 or `None` | the cutoff of the model in Å, in place of its own |
| `reach` | float64 or `None` | how far the energy of an atom depends on other atoms in Å, at least the cutoff: the cutoff and those of the message layers; by default that of the model, or the cutoff |
| `dtype` | str or `None` | `"float32"` or `"float64"`, the dtype of the vectors the model takes and of its results, in place of its own |
| `magnetic` | bool or `None` | whether the model takes the moments of the atoms, in place of its own; see [Magnetic models](#magnetic-models) |
| `device` | str or `None` | of a module, `"cpu"` (by default) or `"cuda"`; a package computes on the device it was compiled for |

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str or `None` | the package, `None` for a module |
| `elements` | tuple of str | the elements of the model |
| `cutoff` | float64 | the cutoff in Å |
| `reach` | float64 | how far the energy of an atom reaches, in Å |
| `dtype` | str | `"float32"` or `"float64"` |
| `magnetic` | bool | whether the model takes the moments of the atoms |
| `device` | str | `"cpu"` or `"cuda"` |
| `precision` | str | `"double"` for a model of float64, `"mixed"` for one of float32 |

| Method | Returns |
|---|---|
| `compute(system, properties, *, neighbors=None)` | as every calculator: the energy, the energies of the atoms, the forces, the virial and the virials of the atoms; of a magnetic model also `mforces` |

## The model

The model takes the pairs of atoms within its cutoff and gives the energy of each
atom and the derivative of their sum with the vector of each pair:

```text
energies, gradient = model(rij, i, j, types)
```

| Argument | Shape and dtype | Meaning |
|---|---|---|
| `rij` | (P, 3), the dtype of the model | the vector from atom `i` to the image of atom `j` of each pair, in Å |
| `i`, `j` | (P,) int64 | the atoms of each pair; every pair comes both ways |
| `types` | (N,) int64 | the index of the element of each atom in `elements` |
| `energies` | (N,) | the energy of each atom in eV |
| `gradient` | (P, 3) | the derivative of the sum of `energies` with each `rij`, in eV/Å |

The force on atom k is the sum of the `gradient` of its pairs as `i` less that of
its pairs as `j`, the virial is the sum of −`rij` ⊗ `gradient` over the pairs, and
half of the virial of each pair goes to each of its two atoms. These virials of the
atoms sum to the virial; they are not those of the heat flux of a many-body model,
and [Green–Kubo](../../properties/green-kubo.md) and
[HNEMD](../../properties/hnemd.md) do not take the calculator. A model of float32
takes `rij` in float32; the positions, the vectors before the model and every sum
after it are in float64.

A module gives its elements, cutoff, reach and dtype as attributes of these names,
or they are given to `Torch`. Its `forward` may compute the gradient with
`torch.autograd.grad`; with its tensors on the device of `rij`, it runs on the
processor and on the GPU alike:

```python
import torch
from mdapy.build import build_crystal
from mdapy.calculators import Torch


class Pairs(torch.nn.Module):
    elements = ("Cu",)
    cutoff = 5.0

    def forward(self, rij, i, j, types):
        rij = rij.detach().requires_grad_(True)
        r = torch.linalg.vector_norm(rij, dim=1)
        phi = 0.4 * (1 - r / self.cutoff) ** 3 * torch.exp(-r)
        energies = torch.zeros(len(types), dtype=rij.dtype, device=rij.device)
        energies = energies.index_add(0, i, phi / 2)
        (gradient,) = torch.autograd.grad(energies.sum(), [rij])
        return energies.detach(), gradient


potential = Torch(Pairs())
copper = build_crystal("fcc", 3.615, elements="Cu", repeat=3)
result = potential.compute(copper, ("energy", "forces"))
```

## Magnetic models

A magnetic model takes the moments of the atoms too, the column `magmoms` in Bohr
magnetons, and gives the derivative of the energy with them:

```text
energies, gradient, dm = model(rij, i, j, types, magmoms)
```

| Argument | Shape and dtype | Meaning |
|---|---|---|
| `magmoms` | (N, 3), the dtype of the model | the moment of each atom, in μ<sub>B</sub> |
| `dm` | (N, 3) | the derivative of the sum of `energies` with each moment, in eV/μ<sub>B</sub> |

The field on the moments, `mforces`, is −`dm`, the same field as that of
[`SpinHamiltonian`](../spin-lattice.md), and their `mforces` add up in an `Overlay`.
The sizes of the moments are free: the model sees each moment whole, its direction
and its size. A module says it is magnetic with an attribute `magnetic = True`, a
package with `magnetic` `"1"` in its metadata, or `Torch(..., magnetic=True)` says it
for either:

```python
import numpy as np
import torch
from mdapy.build import build_crystal
from mdapy.calculators import Torch


class Exchange(torch.nn.Module):
    elements = ("Fe",)
    cutoff = 3.0
    magnetic = True

    def forward(self, rij, i, j, types, magmoms):
        rij = rij.detach().requires_grad_(True)
        magmoms = magmoms.detach().requires_grad_(True)
        r = torch.linalg.vector_norm(rij, dim=1)
        coupling = 0.01 * (1 - r / self.cutoff) ** 2
        pair = -coupling * (magmoms[i] * magmoms[j]).sum(1)
        energies = torch.zeros(len(types), dtype=rij.dtype, device=rij.device)
        energies = energies.index_add(0, i, pair / 2)
        gradient, dm = torch.autograd.grad(energies.sum(), [rij, magmoms])
        return energies.detach(), gradient, dm


iron = build_crystal("bcc", 2.87, elements="Fe", repeat=3)
up = np.tile([0.0, 0.0, 2.2], (len(iron), 1))
iron = iron.with_columns(magmoms=up)
result = Torch(Exchange()).compute(iron, ("energy", "forces", "mforces"))
```

In [spin-lattice dynamics](../spin-lattice.md) the moments of a magnetic model move
in its field as in that of any calculator that gives `mforces`, with
`SpinLangevin(..., longitudinal=...)` for [moments of free sizes](../spin-lattice.md#moments-of-free-sizes)
and `precession=False` for [averages at a temperature](../spin-lattice.md#averages-without-precession),
as a Curie temperature.

## Packages

A package is a model exported by `torch.export` with any number of atoms and pairs
and compiled by AOTInductor, for the processor or for a GPU, with the elements and
the cutoff in its metadata, all as strings: `elements`, the symbols separated by
spaces; `cutoff` in Å; and if they are not the defaults, `reach` in Å, `dtype` and
`magnetic`. The package of a magnetic model is exported with `magmoms` as a fifth
input of the atoms.
AOTInductor does not differentiate the program it compiles: the exported program
gives the gradient itself, written out or traced through `torch.autograd.grad`
with `torch.fx.experimental.proxy_tensor.make_fx` before the export. Tools of the
models make their packages; by hand, for a pair potential with its gradient written out:

<!-- skip-test -->
```python
import torch
from torch.export import Dim


class Pairs(torch.nn.Module):
    cutoff = 5.0

    def forward(self, rij, i, j, types):
        r = torch.linalg.vector_norm(rij, dim=1)
        s = 1 - r / self.cutoff  # the pairs come within the cutoff
        phi = 0.4 * s**3 * torch.exp(-r)
        dphi = -0.4 * s**2 * (3 / self.cutoff + s) * torch.exp(-r)
        energies = torch.zeros(types.shape[0], dtype=rij.dtype, device=rij.device)
        energies = energies.index_add(0, i, phi / 2)
        gradient = (dphi / (2 * r)).unsqueeze(1) * rij  # d(sum of energies)/d(rij)
        return energies, gradient


# example inputs of any size: 6 pairs of 2 atoms
args = (
    torch.rand(6, 3, dtype=torch.float64) + 1.0,
    torch.tensor([0, 0, 0, 1, 1, 1]),
    torch.tensor([1, 1, 1, 0, 0, 0]),
    torch.zeros(2, dtype=torch.int64),
)
pairs, atoms = Dim("pairs", min=0), Dim("atoms", min=1)
program = torch.export.export(
    Pairs(), args, dynamic_shapes=({0: pairs}, {0: pairs}, {0: pairs}, {0: atoms})
)
torch._inductor.aoti_compile_and_package(
    program,
    package_path="model.pt2",
    inductor_configs={
        "aot_inductor.metadata": {"elements": "Cu", "cutoff": "5.0"},
        "cpp.dynamic_threads": True,  # the threads of the run, not of the compiler
    },
)
```

On the processor, PyTorch takes MDAPY's [number of threads](../../structures/parallelism.md#choosing-the-number-of-threads),
when the calculator is made and at each computation after the number changes.
The kernels of a package follow it if the package was compiled with
`"cpp.dynamic_threads": True`; without it, PyTorch may fix in the package the
number of threads of the machine that compiled it.

A package compiled for `cuda` computes on the GPU of PyTorch; the neighbor list
and the steps of the dynamics stay on the processor, and each step sends the
positions to the GPU and takes back the forces. The pairs of the list go to the
GPU when it is built, and stay there until the next build: the dynamics gives the
calculator its list with the skin, of which it takes the pairs within the cutoff
at each step.

## On several processes

On [several processes](../processes.md), each computes the atoms of its brick and
the ghosts around it whole, as [MIRAP](mirap.md) does: it takes the
ghosts within twice the `reach`, and the neighbors of those within twice the `reach`
less the cutoff. The run is that of one process, to the rounding of the forces. A model
with message layers must give its `reach`: with only its cutoff, the processes
miss the atoms its messages come from.

## Errors

The atoms need an `element` column. Elements the model does not have raise
`InvalidParameter`, as do a model without its elements or cutoff, a package given
another device than its own, `device="cuda"` where PyTorch finds no GPU, results
of the wrong shapes or number, and moments that are not finite. A magnetic model
raises `MissingProperty` for atoms without a `magmoms` column; a model that is not
magnetic, for `mforces`. A file that is not a package raises
[`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError);
a missing one, `FileNotFoundError`; without PyTorch, `ImportError`.

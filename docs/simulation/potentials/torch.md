<!-- needs: torch -->
# Models of PyTorch

<p class="runs-on" markdown>**Runs on** the processor, also with many processes, or on a GPU through PyTorch, where the processor still computes the time steps · LAMMPS runs such models with `pair_style mliap` or the pair style of each model</p>

`Torch(model)` lets you use a machine-learned potential that is written in PyTorch, with
energies, forces and virials like any other calculator. The model can be a
`torch.nn.Module`, or a `.pt2` package that AOTInductor, a compiler of PyTorch, has made
from it. A package runs without the Python code of the model.

You need PyTorch: `pip install mdapy[torch]`, or the build for your GPU from
[pytorch.org](https://pytorch.org). On Linux, the PyTorch of PyPI is built with CUDA 13 and
no longer works on a V100. That GPU needs a build with CUDA 12.6, for which
`torch.cuda.get_arch_list()` contains `sm_70`.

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
| `model` | str, path-like or `torch.nn.Module` | the `.pt2` package or the module |
| `elements` | sequence of str or `None` | the elements of the model, in the order in which it numbers them |
| `cutoff` | float64 or `None` | the cutoff of the model in Å |
| `reach` | float64 or `None` | how far away, in Å, other atoms can influence the energy of an atom: the cutoff plus the cutoffs of the message layers. The default is the cutoff |
| `dtype` | str or `None` | `"float32"` or `"float64"` (the default), the precision of the vectors that the model receives and of its results |
| `magnetic` | bool or `None` | whether the model needs the magnetic moments of the atoms (see [Magnetic models](#magnetic-models)) |
| `device` | str or `None` | for a module, `"cpu"` (the default) or `"cuda"`. A package always computes on the device it was compiled for |

A model normally states its own `elements`, `cutoff`, `reach`, `dtype` and `magnetic`, a
module as attributes with these names and a package in its [metadata](#packages). A value
that you pass to `Torch` replaces the one of the model.

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str or `None` | the package, or `None` for a module |
| `elements` | tuple of str | the elements of the model |
| `cutoff` | float64 | the cutoff in Å |
| `reach` | float64 | the reach in Å, as above |
| `dtype` | str | `"float32"` or `"float64"` |
| `magnetic` | bool | whether the model needs the magnetic moments of the atoms |
| `device` | str | `"cpu"` or `"cuda"` |
| `precision` | str | `"double"` for a model in float64, `"mixed"` for one in float32 |

| Method | Returns |
|---|---|
| `compute(system, properties, *, neighbors=None)` | the results of [every calculator](calculators.md#results): the energy, the energies of the atoms, the forces, the virial and the virials of the atoms; for a magnetic model also `mforces` |

## The model

MDAPY finds the pairs of atoms within the cutoff and passes them to the model. The model
returns the energy of each atom, and the derivative of the total energy with respect to the
vector of each pair:

```text
energies, gradient = model(rij, i, j, types)
```

| Argument | Shape and dtype | Meaning |
|---|---|---|
| `rij` | (P, 3), the dtype of the model | the vector from atom `i` to the image of atom `j` of each pair, in Å |
| `i`, `j` | (P,) int64 | the atoms of each pair. Every pair is there twice, once in each direction |
| `types` | (N,) int64 | the index of the element of each atom in `elements` |
| `energies` | (N,) | the energy of each atom in eV |
| `gradient` | (P, 3) | the derivative of the sum of `energies` with respect to each `rij`, in eV/Å |

MDAPY computes the forces and the virial from `gradient`. The force on atom k is the sum of
`gradient` over the pairs in which k is `i`, minus the sum over those in which it is `j`.
The virial is the sum of −`rij` ⊗ `gradient` over all pairs, and half of the virial of each
pair is added to each of its two atoms.

These virials of the atoms add up to the total virial, but for a many-body model they do not
give the heat flux. [Green–Kubo](../../properties/green-kubo.md) and
[HNEMD](../../properties/hnemd.md) therefore refuse a `Torch` calculator.

A model in float32 receives `rij` in float32. MDAPY itself keeps the positions, computes the
vectors and adds up the results in float64.

The `forward` of a module can compute the gradient with `torch.autograd.grad`. If it creates
its tensors on the device of `rij`, the same module runs on the processor and on the GPU:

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

A magnetic model also receives the magnetic moments of the atoms, from the column `magmoms`
in Bohr magnetons, and returns the derivative of the energy with respect to them:

```text
energies, gradient, dm = model(rij, i, j, types, magmoms)
```

| Argument | Shape and dtype | Meaning |
|---|---|---|
| `magmoms` | (N, 3), the dtype of the model | the moment of each atom, in μ<sub>B</sub> |
| `dm` | (N, 3) | the derivative of the sum of `energies` with respect to each moment, in eV/μ<sub>B</sub> |

The calculator then also computes `mforces`, the field on the moments, which is −`dm`.
[`SpinHamiltonian`](../spin-lattice.md) uses the same definition, so an
[`Overlay`](overlay.md) can add the fields of both. The model receives each moment as a
vector with its direction and its size, and the sizes can change.

To mark a model as magnetic, set the attribute `magnetic = True` in a module, or `magnetic`
to `"1"` in the metadata of a package. `Torch(..., magnetic=True)` works for both:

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

You can use a magnetic model for [spin-lattice MD](../spin-lattice.md) like any calculator
with `mforces`. Pass `SpinLangevin(..., longitudinal=...)` if the [sizes of the
moments](../spin-lattice.md#moments-of-free-sizes) should change too. For [averages at a
temperature](../spin-lattice.md#averages-without-precession), such as the magnetization from
which you find a Curie temperature, use `precession=False`.

## Packages

Many programs that train models can also write the package. To make one yourself, export the
model with `torch.export` for any number of atoms and pairs, and compile it with AOTInductor
for the processor or for a GPU. The metadata of the package tell MDAPY what it needs to
know. All values are strings:

- `elements`: the symbols, separated by spaces;
- `cutoff` in Å;
- `reach` in Å, `dtype` and `magnetic`, if they differ from the defaults.

For a magnetic model, export the program with `magmoms` as the fifth input.

AOTInductor cannot differentiate the program that it compiles, so the exported program must
compute the gradient itself. You can write the derivative out, or trace the model through
`torch.autograd.grad` with `torch.fx.experimental.proxy_tensor.make_fx` before the export.
This example is a pair potential with its gradient written out:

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

**Threads.** On the processor PyTorch uses the [number of threads of
MDAPY](../../structures/parallelism.md#choosing-the-number-of-threads), also when you change
it later. For a package this requires that you compile it with
`"cpp.dynamic_threads": True`, as above. Otherwise PyTorch may fix the number of threads to
that of the machine on which the package was compiled.

**On a GPU.** A model on the GPU computes only the forces there. The processor finds the
neighbors and moves the atoms. In each step MDAPY sends the positions to the GPU and gets
the forces back. The pairs are sent only when a new neighbor list is built. This list
contains a skin beyond the cutoff, so MDAPY selects the pairs within the cutoff in each step
before it calls the model.

## On several processes

On [several processes](../processes.md) each process computes the atoms of its part of the
box together with copies of the atoms around it, the ghosts, as for [MIRAP](mirap.md) on the
processor. The results are those of one process, to the rounding of the forces. The process
needs the ghosts within twice the `reach`, and it needs the neighbors of those atoms that
lie within twice the `reach` minus the cutoff.

A model with message layers must state its `reach`. If MDAPY knows only the cutoff, atoms
near the border of a domain miss neighbors, and their forces are wrong.

A [magnetic model](#magnetic-models) runs in one process only.

## Errors

`Torch` raises `ImportError` when PyTorch is not installed, `FileNotFoundError` for a
missing file, which is also an `InvalidParameter`, and
[`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError) for a
file that is not a package. It raises `InvalidParameter` for:

- a model without `elements` or `cutoff`, when you do not pass them either;
- a `device` other than the one a package was compiled for;
- `device="cuda"` when PyTorch finds no GPU.

`compute` raises `MissingProperty` when the system has no `element` column or, for a
magnetic model, no `magmoms` column. It raises `InvalidParameter` for:

- an element that the model does not have;
- moments that are not finite;
- `mforces` from a model that is not magnetic;
- a model that returns the wrong number of results or results of the wrong shape.

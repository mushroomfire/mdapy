# Calculators

A calculator computes the energy, the forces and the virial of a system. Every part of MDAPY
that needs forces accepts one: [minimization](../minimize.md), [molecular
dynamics](../running.md), the [elastic band](../neb.md), the
[properties](../../properties/index.md) and the tests of [machine-learned
models](../../mlip/index.md). All calculators have the same interface,
`mdapy.calculators.Calculator`, so you can replace one by another without changing the rest
of a script.

## Choosing a calculator

| Calculator | For | Reads | GPU | Page |
|---|---|---|:-:|---|
| **Classical potentials**, which give the same results as LAMMPS | | | | |
| `EAM` | metals and their alloys | LAMMPS `eam`, `eam/alloy`, `eam/fs` files | ✓ | [EAM](eam.md) |
| `MEAM` | metals, covalent crystals and their alloys | LAMMPS `meam` library and parameter files | ✓ | [MEAM](meam.md) |
| `ADP` | alloys whose bonds have a direction | LAMMPS `adp` files | ✓ | [ADP](adp.md) |
| `Tersoff`, `StillingerWeber` | silicon, carbon, germanium and other covalent crystals | LAMMPS `tersoff` and `sw` files | ✓ | [Tersoff](tersoff.md), [Stillinger–Weber](stillinger-weber.md) |
| `LennardJones`, `Morse`, `ZBL` | noble gases, simple models, and the repulsion of atoms that come very close | parameters | ✓ | [Pair potentials and ZBL](pair-potentials.md) |
| `UhlenbeckFord` | a soft repulsion whose free energy is known, the reference liquid of [free energies](../../properties/free-energy.md) | parameters | ✓ | [The Uhlenbeck–Ford model](pair-potentials.md#the-uhlenbeckford-model) |
| **Combined with others** | | | | |
| `Overlay` | the sum of several calculators, such as EAM and ZBL | calculators | ✓, without MIRAP | [Overlaid potentials](overlay.md) |
| `D3` | the van der Waals dispersion of Grimme's DFT-D3, added to a model or to DFT | parameters of the functional | ✓ | [DFT-D3 dispersion](d3.md) |
| `SpinHamiltonian` | magnetic moments on the atoms, with exchange, an easy axis and a magnetic field, added to the potential of the atoms | parameters | ✓ | [Spin-lattice MD](../spin-lattice.md) |
| **Machine-learned** | | | | |
| `MIRAP` | 89 elements with the universal models of mirap, or any material that a model was trained for | the model file of mirap | ✓ | [MIRAP](mirap.md) |
| `NEP` | any material that a model was trained for | `nep.txt` of GPUMD | ✓ | [NEP](nep.md) |
| `Torch` | any model written in PyTorch | a `.pt2` package of AOTInductor, or a `torch.nn.Module` | through PyTorch | [Models of PyTorch](torch.md) |
| `from_ase_calculator` | any model that has an ASE calculator | what the model reads | | [ASE calculators](ase-calculators.md) |
| **First principles** | | | | |
| `DFT` | the electrons of cells of up to a few hundred atoms | UPF pseudopotentials | GPU only | [The DFT calculator](../../dft/dft.md) |
| `OrbitalFreeDFT` | the electrons as a density without orbitals, for thousands of atoms of a few simple metals | local pseudopotentials | ✓ | [Orbital-free DFT](../../dft/orbital-free.md) |
| `VASP` | calculations with VASP, which MDAPY starts for each configuration | the inputs of VASP | | [The VASP calculator](vasp.md) |
| **Another engine** | | | | |
| `LAMMPS` | any interaction of LAMMPS. Molecular dynamics then runs in LAMMPS too | LAMMPS commands | through LAMMPS | [The LAMMPS calculator](lammps.md) |

To compute a potential of MDAPY on the GPU, create it with `device="cuda"`. See [On the
GPU](../gpu.md).

## An example

<!-- skip-test -->
```python
from mdapy.calculators import EAM
from mdapy.io import read

potential = EAM("CuNi.eam.alloy")
system = read("alloy.xyz")
result = potential.compute(system, ("energy", "forces", "virial"))
result.energy  # eV
result.forces  # (N, 3) eV/Å
result.stress  # (3, 3) GPa
system = result.attach(system)  # forces as a column, energy and virial in info
```

## The calculator interface

Every calculator has these members:

| Name | Type | Meaning |
|---|---|---|
| `cutoff` | float64 | the cutoff of the interaction in Å |
| `elements` | tuple of str or `None` | the elements that the calculator can compute, `None` for any |
| `implemented` | frozenset of str | the properties that `compute` can return |
| `compute(system, properties=("energy", "forces"), *, neighbors=None)` | `CalculatorResult` | computes at least the requested properties |

`properties` names what you want: `"energy"`, `"atomic_energies"`, `"forces"`, `"virial"`
and `"atomic_virials"`, which are also in `mdapy.calculators.PROPERTIES`. A calculator with
magnetic moments also has `"mforces"` (see [Spin-lattice MD](../spin-lattice.md)). The
result may contain more than you asked for.

`neighbors` saves time when several calculators or analyses use the same system. Build one
[`NeighborList`](../../structures/neighbor.md) with a cutoff of at least `calculator.cutoff`
and pass it to all of them. Without it, the calculator searches for the neighbors itself.
Some calculators always search themselves and ignore the list, such as potentials on the GPU
and `LAMMPS`.

`compute` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) for:

- a property that is unknown or that the calculator does not compute;
- a neighbor list that was built for other positions or another box, has a smaller cutoff,
  or contains only the nearest or the Voronoi neighbors.

It raises [`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty)
when the system lacks a column that the calculator needs.

## Results

`compute` returns a `CalculatorResult`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `energy` | float64 | eV | total energy |
| `atomic_energies` | (N,) float64 | eV | energy of each atom; their sum is `energy` |
| `forces` | (N, 3) float64 | eV/Å | force on each atom |
| `virial` | (3, 3) float64 | eV | virial, positive under compression |
| `atomic_virials` | (N, 3, 3) float64 | eV | virial of each atom; their sum is `virial` |
| `volume` | float64 | Å³ | volume of the box |
| `stress` | (3, 3) float64 | GPa | $\sigma = -W/V$, positive under tension. Raises `InvalidParameter` without a virial or a volume |
| `mforces` | (N, 3) float64 | eV/μ<sub>B</sub> | with magnetic moments, minus the derivative of the energy by the moment of each atom |
| `entropy_term` | float64 | eV | with electrons at a temperature, minus the temperature times their entropy, which `energy` contains |
| `per_atom` | dict | | other values of each atom, by column name |
| `info` | dict | | what the calculator stores with its results, such as the parameters of a DFT |

Values that were not computed are `None`. The arrays are read-only.

| Method | Returns |
|---|---|
| `attach(system)` | the system with the values of the atoms as columns, such as `forces`, `atomic_energies` and `atomic_virials`, and `energy`, `virial` and the other values in `info` |

The virial tells how the energy responds when the box and the positions are strained
together. For a homogeneous strain $\varepsilon$,

$$
W_{ab} = -\frac{\partial E}{\partial \varepsilon_{ab}} = \sum_i x_{i,a} F_{i,b},
$$

where $E$ is the total energy, $a$ and $b$ are the Cartesian directions x, y and z, and
$x_{i,a}$ and $F_{i,b}$ are the components of the position of atom $i$ and of the force on
it. The sum runs over all atoms, and this second form is valid only for systems without
periodic directions. In the table above, $\sigma$ is the stress and $V$ the volume of the
box.

To write a calculator of your own, see [Writing a calculator](writing.md).

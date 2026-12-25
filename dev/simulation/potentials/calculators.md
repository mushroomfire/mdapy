# Calculators

A calculator computes the energy, the forces and the virial of a system. Everything in
MDAPY that needs them takes one: [minimization](../minimize.md),
[molecular dynamics](../running.md), the [elastic band](../neb.md), every
[property](../../properties/index.md) and the measures of [models](../../mlip/index.md).
One interface, `mdapy.calculators.Calculator`, serves all of them, so a calculator of
any kind goes wherever another does.

## Choosing a calculator

| Calculator | For | Reads | GPU | Page |
|---|---|---|:-:|---|
| **Classical potentials**, computed as LAMMPS computes them | | | | |
| `EAM` | metals and their alloys | LAMMPS `eam`, `eam/alloy`, `eam/fs` files | ✓ | [EAM](eam.md) |
| `MEAM` | metals, covalent crystals and their alloys | LAMMPS `meam` library and parameter files | ✓ | [MEAM](meam.md) |
| `ADP` | alloys whose bonds have a direction | LAMMPS `adp` files | ✓ | [ADP](adp.md) |
| `Tersoff`, `StillingerWeber` | silicon, carbon, germanium and other covalent crystals | LAMMPS `tersoff` and `sw` files | ✓ | [Tersoff](tersoff.md), [Stillinger–Weber](stillinger-weber.md) |
| `LennardJones`, `Morse`, `ZBL` | noble gases, simple models, and the repulsion of close atoms | parameters | ✓ | [Pair potentials and ZBL](pair-potentials.md) |
| **Added together** | | | | |
| `Overlay` | the sum of several calculators, such as EAM and ZBL | calculators | ✓ | [Overlaid potentials](overlay.md) |
| `D3` | the dispersion of Grimme's DFT-D3, added to a model or a DFT | parameters of the functional | ✓ | [DFT-D3 dispersion](d3.md) |
| `SpinHamiltonian` | magnetic moments on the atoms: exchange, an easy axis and a magnetic field, added to the potential of the atoms | parameters | ✓ | [Spin-lattice dynamics](../spin-lattice.md) |
| **Machine-learned** | | | | |
| `MIRAP` | 89 elements with mirap's universal models, or any material a model was trained for | the model file of mirap | ✓ | [MIRAP](mirap.md) |
| `NEP` | any material a model was trained for | `nep.txt` of GPUMD | ✓ | [NEP](nep.md) |
| `Torch` | any model written in PyTorch | a `.pt2` package of AOTInductor, or a `torch.nn.Module` | of PyTorch | [Models of PyTorch](torch.md) |
| `from_ase_calculator` | any model with an ASE calculator | the model's own | | [ASE calculators](ase-calculators.md) |
| **First principles** | | | | |
| `DFT` | the electrons of cells of up to a few hundred atoms | UPF pseudopotentials | only | [The DFT calculator](../../dft/dft.md) |
| `VASP` | VASP run for each calculation | VASP's inputs | | [The VASP calculator](vasp.md) |
| **Another engine** | | | | |
| `LAMMPS` | any interaction of LAMMPS; the dynamics then run in LAMMPS | LAMMPS commands | in LAMMPS | [The LAMMPS calculator](lammps.md) |

A potential of MDAPY goes to the GPU with `device="cuda"`: see [On the GPU](../gpu.md).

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
| `cutoff` | float64 | interaction cutoff in Å |
| `elements` | tuple of str or `None` | the elements the calculator handles, `None` for any |
| `implemented` | frozenset of str | the properties `compute` can return |
| `compute(system, properties=("energy", "forces"), *, neighbors=None)` | `CalculatorResult` | at least the requested properties |

`properties` is any of `"energy"`, `"atomic_energies"`, `"forces"`,
`"virial"` and `"atomic_virials"` (`mdapy.calculators.PROPERTIES`); a
calculator may compute more than requested. One of magnetic moments also gives
`"mforces"`: see [Spin-lattice dynamics](../spin-lattice.md). `neighbors` is a
[`NeighborList`](../../structures/neighbor.md) of the same system built with a cutoff of at
least `calculator.cutoff`, so that several calculators and analyses share
one search; it is built when not given.

`compute` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) for
an unknown or unimplemented property, and for a neighbor list built for
other positions or another box, with a smaller cutoff, or of nearest
neighbors;
[`MissingProperty`](../../reference/api/utilities.md#mdapy.errors.MissingProperty) when
the system lacks a column the calculator needs.

## Results

A `CalculatorResult` holds:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `energy` | float64 | eV | total energy |
| `atomic_energies` | (N,) float64 | eV | they sum to `energy` |
| `forces` | (N, 3) float64 | eV/Å | |
| `virial` | (3, 3) float64 | eV | positive under compression |
| `atomic_virials` | (N, 3, 3) float64 | eV | they sum to `virial` |
| `volume` | float64 | Å³ | of the box |
| `stress` | (3, 3) float64 | GPa | $\sigma = -W/V$, positive under tension; `InvalidParameter` without a virial or a volume |

Values that were not computed are `None`; the arrays are read-only.

| Method | Returns |
|---|---|
| `attach(system)` | the system with `forces`, `atomic_energies` and `atomic_virials` as columns and `energy` and `virial` in `info` |

The virial is the response of the energy to a homogeneous strain
$\varepsilon$ of the box and the positions,

$$
W_{ab} = -\frac{\partial E}{\partial \varepsilon_{ab}} = \sum_i x_{i,a} F_{i,b},
$$

where $E$ is the total energy, $a$ and $b$ are the Cartesian directions x, y
and z, and $x_{i,a}$ and $F_{i,b}$ are the components of the position and the
force of atom $i$, the sum running over the atoms; the second form holds for
systems without periodic directions. In the table above, $\sigma$ is the
stress and $V$ the volume of the box.

To write a calculator of your own, see [Writing a calculator](writing.md).

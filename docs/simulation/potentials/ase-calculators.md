# ASE calculators

ASE has its own interface for calculators, and MDAPY can translate in both directions. With
`from_ase_calculator` you use a calculator of ASE in MDAPY, for example in
[`minimize`](../minimize.md), [defect energies](../../properties/defect-energies.md) and
[elastic constants](../../properties/elastic-constants.md). Many machine-learned potentials
come with such a calculator. With `to_ase_calculator` you use a calculator of MDAPY, such as
`EAM` or `MIRAP`, in the optimizers, filters and molecular dynamics of ASE.

Both functions are in `mdapy.interop` and need ASE (`pip install "mdapy[ase]"`). The example
relaxes copper once in each direction:

```python
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.interop import from_ase_calculator, to_ase_calculator
from mdapy.simulation import minimize

# an mdapy potential in ASE
atoms = bulk("Cu", "fcc", a=3.5, cubic=True)
atoms.calc = to_ase_calculator(EAM.zhou(["Cu"]))
BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=1e-4)
atoms.cell.lengths()  # [3.615, 3.615, 3.615]

# an ASE calculator in mdapy
copper = build_crystal("fcc", 3.5, elements="Cu", repeat=(2, 2, 2))
relaxed = minimize(copper, from_ase_calculator(EMT()), cell="isotropic")
relaxed.system.box.lengths / 2  # [3.590, 3.590, 3.590], the lattice of EMT
```

The two lattice constants differ because the potentials differ: 3.615 Å is the value of the
EAM, and 3.590 Å the value of EMT.

A machine-learned potential is used in the same way, here with the calculator that
[mirap](https://github.com/mushroomfire/mirap) has for ASE. On a GPU you do not need ASE for
this model, because MDAPY's own [`MIRAP`](mirap.md#mirap-x) calculator computes it there
from the exported file
[`mirap-x-omat.txt.xz`](https://github.com/mushroomfire/MIRAP_models/releases/download/v1.1/mirap-x-omat.txt.xz):

<!-- skip-test -->
```python
from mirap.calculator import MIRAPCalculator

potential = from_ase_calculator(MIRAPCalculator("mirap-x-omat.pt", device="cuda"))
potential.compute(system, ("energy", "forces", "virial"))
```

## Parameters

| Function | Argument | Returns |
|---|---|---|
| `to_ase_calculator(calculator)` | any MDAPY `Calculator` | an ASE calculator |
| `from_ase_calculator(calculator)` | any ASE calculator | an MDAPY `Calculator` |

## Results

The table lists the properties of both sides that correspond to each other. Each translated
calculator offers the properties that the original one computes:

| ASE property | Unit | MDAPY property | Unit |
|---|---|---|---|
| `energy`, `free_energy` | eV | `energy` | eV |
| `energies` | eV | `atomic_energies` | eV |
| `forces` | eV/Å | `forces` | eV/Å |
| `stress` | eV/Å³ | `virial`, $W = -\sigma V$ | eV |
| `stresses` | eV/Å³ | `atomic_virials`, $-\sigma_i V$ | eV |

Here $\sigma$ is the stress in ASE, $\sigma_i$ is the stress of atom $i$, $W$ is the virial
and $V$ is the volume of the box. ASE stores a stress in the order xx, yy, zz, yz, xz, xy,
positive under tension.

**The energy.** The forces are the derivatives of the free energy. If a calculator of ASE
computes `free_energy`, MDAPY therefore uses it as the energy. In the other direction,
`energy` and `free_energy` are both the energy of the MDAPY calculator.

**Conversion.** Each computation converts the atoms with
[`from_ase`](../../structures/interop/ase.md) or
[`to_ase`](../../structures/interop/ase.md). A calculator of ASE searches for its neighbors
itself. In MDAPY its `cutoff` is therefore 0, and it ignores a neighbor list that you pass.

**Magnetic moments.** A calculator of ASE gets the `magmoms` column of the system as the
initial moments.

**Held atoms.** In MDAPY, a calculator of ASE returns the full forces, also on atoms that a
`movable` column holds, as every calculator of MDAPY does.

**When ASE computes again.** ASE keeps the last results as long as the atoms are the same. A
calculator of MDAPY in ASE computes again when any array of the atoms changes that it may
read, also the moments `magmoms`.

## Errors

In ASE, a property that the MDAPY calculator does not compute raises
`PropertyNotImplementedError` of ASE. In MDAPY, a property that the ASE calculator does not
compute raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter).

## See also

- [The calculator interface](calculators.md).
- [ASE calculators](https://wiki.fysik.dtu.dk/ase/ase/calculators/calculators.html).

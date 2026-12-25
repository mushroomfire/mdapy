# Charged cells

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md#charged-cells)</p>

A point defect of a semiconductor or an insulator holds electrons it took from the
crystal or gave to it: the vacancy of diamond is found neutral and with one electron
more, the nitrogen-vacancy centre neutral and negative. `DFT(charge=q)` computes a cell
with that charge, for the energies, the relaxed structures and the barriers of each
charge state.

## The charge

`charge` is in elementary charges, positive with electrons removed: the cell holds the
valence electrons of its atoms less the charge, so `charge=-1` adds an electron and
`charge=1` takes one away. It need not be a whole number. A periodic cell with a net
charge has no finite energy, so a uniform background of the opposite charge fills the
cell and makes it neutral, as in every plane-wave program. The vacancy of diamond with
one electron more, in the cubic cell of 64 sites, started with a moment on each of the
four atoms around it:

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import render

diamond = build_crystal("diamond", 3.567, elements="C", repeat=(2, 2, 2))  # 64 atoms
distance = np.linalg.norm(diamond["positions"] - 3.567, axis=1)  # from the middle atom
vacancy = diamond.filter(distance > 0.1)  # 63 atoms
near = distance[distance > 0.1] < 1.6  # its four neighbors
dft = DFT(
    800.0, kpoints=(1, 1, 1), sigma=0.05, charge=-1, magmoms=np.where(near, 1.0, 0.0)
)
result = dft.compute(vacancy)
result.energy  # -10288.408 eV
np.linalg.norm(result.forces, axis=1).max()  # 2.82 eV/Å, on the four neighbors
dft.last["charge"], dft.last["electrons"]  # -1.0, 253.0
dft.last["magnetization"]  # 3.0 Bohr magnetons: the quartet of V⁻
m = electronic_structure(vacancy, dft).magnetization()  # μB/Å³
render(
    vacancy,
    "images/charged-vacancy.png",
    radius=0.25,
    mesh=m.isosurface(0.06),
    mesh_color="#d32b48",
)
```

![Spin density of the negative vacancy of diamond](images/charged-vacancy.png){ width="60%" }

*Where the magnetization of the vacancy of diamond with one electron more is
0.06 μB/Å³: the three unpaired electrons of its quartet sit in the dangling bonds of the
four atoms around the empty site, in the middle of the cell.*

The result is used like that of a neutral cell: [`minimize`](../simulation/minimize.md)
relaxes the atoms, [`neb`](../simulation/neb.md) and [`dimer`](../simulation/dimer.md)
find the barriers of a hop in that charge state, and the labels of a training set hold
the energy and the forces. `last["charge"]` and `last["electrons"]`, the parameters in the
[log](logs.md) and the file that `save` writes record the charge. A spin state is chosen
as in a neutral cell, by the [first moments](magnetism.md), or held with
[`total_magnetization`](fixed-moment.md): `DFT(charge=q, total_magnetization=M)` gives
(N − q + M) / 2 electrons of spin up and (N − q − M) / 2 of spin down, N the valence
electrons of the atoms, such as 16 and 13 for the quartet of V⁻ here.

## What the energy is

The energy is that of the ions, the electrons and the background together, with nothing
added or taken away:

- the Hartree energy leaves out its term of G = 0, as in a neutral cell: the three
  charges together have none;
- the electrons feel the part of the local pseudopotentials that is not Coulomb's
  (its mean over the cell, the "alpha Z" term) in proportion to their true number, and
  the background does not feel it;
- the Ewald energy is that of the ions in a background of their own charge, the same as
  in the neutral cell.

This is the convention of Quantum ESPRESSO's `tot_charge`. The
zero of the potential is the same as for the levels and the Fermi level
(`electrostatic_potential` of the [electronic structure](fields.md)): the Hartree
potential averages to zero. A program with another zero gives an energy that differs by
the charge times a constant, so raw energies of charged cells compare between programs
only when their conventions agree; between charge states computed here, the same
cutoffs, k-points and cell make them comparable in the way a formation energy needs.

**No correction for the size of the cell.** The charge interacts with its periodic
images and with the background. For a charge q that is well localized, in a cube of
side L and without screening, the energy differs from that of the single charge by
−αq²/(2L) with α = 2.8373, and by a term in L⁻³ after it
([Makov and Payne 1995](../reference/references.md#makov1995)); in a crystal the
dielectric constant divides the first term. MDAPY gives the energy of the cell as it is:
a formation energy or a charge transition level needs the correction and the alignment
of the potential, which [`finite_size_correction`](../properties/charged-defects.md)
gives. To compare states of one charge in one cell, such as the two ends and the saddle
point of a hop, the first term is the same for all and drops out.

## Forces and stress

The forces and the virial are the derivatives of that energy at the charge of the cell,
and agree with differences of the energy. The forces need no correction.

The stress needs care. As the cell is strained the density of the background follows
its volume, and the zero of the potential, a convention, moves with it. The pressure of
a charged cell is therefore the derivative of an energy that depends on that convention,
and it is not the pressure of a defect that exchanges electrons with the crystal around
it ([Bruneval et al. 2015](../reference/references.md#bruneval2015)): for that the
change of the level of the electrons with the strain enters as well, which is not added
here. In practice: relax the atoms of a charged defect in the cell of the perfect
crystal, at fixed volume and shape, and do not relax the cell or take a relaxation
volume from the stress of a charged cell. Elastic constants and phonons by finite
displacements of a charged cell run, as they only call the calculator; those that strain
the cell carry the same caveat.

## Relaxing a defect with spin

A defect may have several spin states close in energy, and the one with the lowest
energy may change as the atoms move: the quartet of V⁻ turns into the doublet along a
relaxation of a small cell. Near such a crossing the field has more than one solution for
the same atoms. A relaxation with `restart=True` follows the state it is in until that is
a solution no more, also where another state has become the lower one. It then goes to another
state, and energy and forces jump: the field converges there by itself, or does not converge
and starts again from the free atoms. The calculator warns of either, once, where the
electrons and the settings are the same and the total moment changes by more than one Bohr
magneton and a tenth of the absolute magnetization, and the log has a line each time. No
warning can tell that a state has only ceased to be the lowest.

A computation without `restart` is no sure reference either: from one set of first moments it
may end above the lowest state too. In a cell of diamond with 7 atoms and V⁻, along the path
from the quartet to the doublet, such computations from equal moments of the four neighbors
ended up to 0.06 eV above the lowest state found. Following the doublet back with `restart`
gave energies up to 0.17 eV higher still. So compute the last structure without `restart`
from several first moments, those given and those with the moment of one neighbor reversed,
and keep the lowest. Of these five starts one found the lowest state at each point of that
path:

<!-- skip-test -->
```python
# relaxed: the last structure of the relaxation
trials = {}
for turned in (None, 3, 4, 5, 6):  # the four neighbors of the vacancy
    moments = [0.0] * 3 + [1.0] * 4
    if turned is not None:
        moments[turned] = -1.0
    dft = DFT(800.0, kpoints=(1, 1, 1), sigma=0.1, charge=-1, magmoms=moments)
    trials[turned] = dft.compute(relaxed).energy, dft.last["magnetization"]
lowest = min(trials, key=lambda turned: trials[turned][0])
print(lowest, trials[lowest])
```

Atoms 3 to 6 are the neighbors of the vacancy. To stay on
one spin state, which is what a barrier or a relaxation of that state means, hold its
moment: `DFT(..., total_magnetization=3)` ([Fixed total moment](fixed-moment.md)), which
has no crossing and converges on every step. For a nudged elastic band with `restart=True`
give each image a calculator of its own, since one calculator that goes from image to image
finds the atoms too far from the last and starts cold.

## What is refused

Each with `InvalidParameter` and its reason:

- `dipole_correction` with a charge: a charged slab in a uniform background has a field
  of its own across the vacuum, which the sawtooth of a dipole does not describe.
- `ElectronicStructure.dielectric()` and `phonons()`: the response of the electrons of
  a charged cell is that of the cell with its background, not that of the defect;
  `electron_phonon()`, which takes the same response, and `electronic_stopping`.
- `ElectronicStructure.work_function()`: with the background the potential has no flat
  level in the vacuum.
- `DFT(start=...)` from the file of a ground state of another charge: its density holds
  other electrons. With `restart`, a computation after a change of `charge` starts anew.
- A charge that leaves no electrons.

The self-consistent field takes a charge with everything else: PBE, LDA, r2SCAN and
HSE06 (the screened exchange has no divergence at G = 0, so nothing in it depends on the charge); no spin, collinear and
noncollinear spin, spin-orbit coupling and spin spirals; norm-conserving, ultrasoft and
PAW pseudopotentials; symmetry; DFT+U; constrained moments; an electron temperature;
mixed precision; several GPUs. With `smearing="fixed"` and no spin, an odd number of
electrons does not fill whole bands: give `magmoms`, or a smearing.

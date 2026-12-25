# Charged cells

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#charged-cells)</p>

A point defect in a semiconductor or an insulator can capture electrons from the crystal
or give electrons to it. The vacancy of diamond, for example, exists neutral and with one
additional electron, and so does the nitrogen-vacancy center. With `DFT(charge=q)` you
compute such a charge state: its energy, its relaxed structure and its barriers.

## The charge

`charge` is given in elementary charges and is positive when electrons are removed. The
cell contains the valence electrons of its atoms minus the charge, so `charge=-1` adds an
electron and `charge=1` takes one away. The charge need not be a whole number.

A periodic cell with a net charge has no finite energy. As in every plane-wave program, a
uniform background of the opposite charge therefore fills the cell and makes it neutral.

The example computes the vacancy of diamond with one additional electron, in the cubic
cell of 64 sites. The four atoms around the vacancy get a starting moment:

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

*Surface on which the magnetization is 0.06 μB/Å³, for the vacancy of diamond with one
additional electron. The three unpaired electrons sit in the dangling bonds of the four
atoms around the empty site in the middle of the cell.*

You can use the calculator as for a neutral cell. [`minimize`](../simulation/minimize.md)
relaxes the atoms, and [`neb`](../simulation/neb.md) and [`dimer`](../simulation/dimer.md)
find the barriers of a hop in this charge state. Labels of a training set contain the
energy and the forces. The charge is recorded in `last["charge"]` and `last["electrons"]`,
in the parameters of the [log](logs.md) and in the file that `save` writes.

You choose the spin state as in a neutral cell, by the [starting moments](magnetism.md),
or hold it with [`total_magnetization`](fixed-moment.md).
`DFT(charge=q, total_magnetization=M)` has (N − q + M) / 2 electrons with spin up and (N −
q − M) / 2 with spin down, where N is the number of valence electrons of the atoms. Of the
253 electrons of the quartet above, 128 have spin up and 125 spin down.

## What the energy is

The energy is the energy of the ions, the electrons and the background together, and MDAPY
adds no correction to it. The parts are treated as follows:

- The Hartree energy leaves out its term at G = 0, as in a neutral cell, because the three
  charges together have no such term.
- The part of the local pseudopotentials that is not a Coulomb potential acts on the
  electrons through its mean over the cell, the "alpha Z" term. This term is proportional
  to the true number of electrons, and the background does not feel it.
- The Ewald energy is the energy of the ions in a background of their own charge, the same
  as in the neutral cell.

This is the convention of Quantum ESPRESSO's `tot_charge`.

**The zero of the potential.** The mean of the Hartree potential over the cell is zero.
The energy, the levels, the Fermi level and the `electrostatic_potential` of the
[electronic structure](fields.md) all use this zero. A program with another zero gives an
energy that differs by the charge times a constant. You can therefore compare energies of
charged cells between programs only if their conventions agree. Charge states that MDAPY
computes with the same cutoffs, k-points and cell can be compared with each other, as a
formation energy requires.

**The size of the cell.** The charge interacts with its periodic images and with the
background. For a well localized charge q in a cube of side L without screening, the
energy differs from that of a single charge by −αq²/(2L) with α = 2.8373, followed by a
term in L⁻³ ([Makov and Payne 1995](../reference/references.md#makov1995)). In a crystal,
the dielectric constant divides the first term.

`DFT` returns the energy without a correction for this. A formation energy or a charge
transition level needs the correction and the alignment of the potential, and
[`finite_size_correction`](../properties/charged-defects.md) computes both. The correction
matters less if you compare states with the same charge in the same cell, such as the two
ends and the saddle point of a hop: the first term is then the same for all and cancels.

## Forces and stress

The forces and the virial are the derivatives of the energy at the charge of the cell,
and agree with differences of the energy. The forces need no correction.

The stress of a charged cell is not the stress of the defect. When the cell is strained,
the density of the background changes with the volume, and with it the zero of the
potential, which is a convention. The pressure therefore depends on that convention. A
real defect exchanges electrons with the crystal around it, and its pressure also contains
the change of the level of those electrons with the strain ([Bruneval et al.
2015](../reference/references.md#bruneval2015)), which `DFT` does not add.

In practice:

- Relax the atoms of a charged defect in the cell of the perfect crystal, at fixed volume
  and shape.
- Do not relax the cell, and do not derive a relaxation volume from the stress of a
  charged cell.
- Elastic constants and phonons by finite displacements run for a charged cell, because
  they only call the calculator. Those that strain the cell have the same problem as the
  stress.

## Relaxing a defect with spin

A defect may have several spin states close in energy, and the lowest one may change as
the atoms move. In a small cell, for example, the quartet of V⁻ turns into the doublet
during a relaxation. Near such a crossing, the self-consistent equations have several
solutions for the same atoms.

**What `restart=True` does.** A relaxation with `restart=True` follows its present state for
as long as this state is a solution, even after another state has become lower. Then it
goes to another state, and the energy and the forces jump. The calculation either converges
there by itself, or it does not converge and starts again from free atoms. The calculator
warns when

- it had to start again from free atoms;
- the total moment changes by more than 1 Bohr magneton and by more than a tenth of the
  absolute magnetization, while the elements and the settings stay the same.

Each calculator warns only once, but its log has a line each time. There is no warning when
the present state is merely no longer the lowest.

**Finding the lowest state.** A calculation without `restart` is not a safe reference
either, because it may also end above the lowest state. We tested this on a diamond cell of
7 atoms with V⁻, along the path from the quartet to the doublet. Calculations that started
from equal moments on the four neighbors of the vacancy ended up to 0.06 eV above the
lowest state found. When `restart` followed the doublet back along the path, the energies
were up to another 0.17 eV higher.

Therefore, compute the last structure of a relaxation several times without `restart`, each
time from other starting moments, and keep the lowest energy. Use the moments you set at
first, and then the same moments with one neighbor reversed. In the cell of 7 atoms, atoms
3 to 6 are the neighbors of the vacancy, which makes five starts. At each point of the path,
one of the five found the lowest state:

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

**Staying in one spin state.** A barrier, or the relaxation of a particular spin state,
needs one spin state from beginning to end. Hold its moment for that, with `DFT(...,
total_magnetization=3)` ([Fixed total moment](fixed-moment.md)). The calculation can then no
longer change to a state of another moment, which removes this cause of jumps and of failed
convergence. States with the same moment but other occupied orbitals can still cross.

For a nudged elastic band with `restart=True`, give each image its own calculator. A
single calculator that goes from image to image finds the atoms too far from their last
positions and starts from free atoms each time.

## What is refused

The following raise `InvalidParameter`:

- `dipole_correction` together with a charge. A charged slab in a uniform background has a
  field across the vacuum that the sawtooth potential of a dipole does not describe.
- `dielectric()`, `dielectric_function()`, `phonons()` and `electron_phonon()` of an
  `ElectronicStructure`, `DFT(hessian=True)`, and `electronic_stopping`. They would
  describe the electrons of the cell with its background, not those of the defect.
- `work_function()` of an `ElectronicStructure`, because with the background the potential
  has no flat level in the vacuum.
- `DFT(start=...)` with the file of a ground state of another charge, whose density
  contains another number of electrons. If you change `charge` with `restart=True`, the
  next calculation starts from free atoms.
- A charge that leaves no electrons.

## What works with a charge

The energy, the forces and the virial of a charged cell are available with:

- the functionals LDA, PBE, r2SCAN and HSE06, whose screened exchange does not diverge at
  G = 0 and so contains no term that depends on the charge;
- no spin, collinear and noncollinear spins, spin-orbit coupling and spin spirals;
- norm-conserving, ultrasoft and PAW pseudopotentials;
- symmetry, DFT+U, constrained moments, an electron temperature, mixed precision and
  several GPUs.

With `smearing="fixed"` and no spin, an odd number of electrons does not fill whole bands.
Give `magmoms` or use a smearing.

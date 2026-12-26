# Fixed total moment

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#a-fixed-total-moment)</p>

With `total_magnetization`, you hold the magnetic moment of the cell at a value M, in Bohr
magnetons, and compute the energy, the forces and the virial at that moment. There are two
main uses:

- **Magnetic metals.** You obtain the energy at moments that a free calculation does not
  reach. This is the fixed-spin-moment curve E(M), to which the Landau coefficients of a
  model of longitudinal fluctuations are fitted.
- **Point defects in semiconductors.** You fix the spin state S<sub>z</sub>, so that every
  configuration of a set of labels is computed in the same state.

The spins are collinear. Of the N electrons of the cell, (N + M) / 2 have spin up and (N −
M) / 2 have spin down. In a [cell with a charge](charged-cells.md) q, N is the number of
valence electrons of the atoms minus q.

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of bcc iron, one atom, periodic along a, b and c
dft = DFT(800.0, total_magnetization=1.5)
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"])  # 1.5
print(dft.last["fermi_levels"])  # of spin up and of spin down, eV
```

`magmoms` still sets the starting moments and with them the pattern of signs. Without
`magmoms`, the total moment is first spread evenly over the atoms.

A moment of zero is computed like any other, with two collinear spins that have the same
number of electrons, so that its energy can be compared with the energies of other
moments. If the state has zero total moment but broken spin symmetry, such as an
antiferromagnet or two radicals far apart, give `magmoms` of opposite signs.

## The two Fermi levels

Each spin fills its bands up to its own Fermi level, μ↑ or μ↓. Both spins use the same
`smearing` and `sigma` (or `electron_temperature`), and each contributes its own smearing
term to the free energy F. `last["fermi_levels"]` contains the two levels in eV. They are
the derivatives of the free energy with respect to the number of electrons of each spin,
so that at a fixed number of electrons

dF/dM = (μ↑ − μ↓) / 2,

in eV per Bohr magneton. Half the difference of the levels is the field B that would hold
the moment by a term −B M in the energy. The fields that [constrained
moments](constraints.md) return, `constraint_fields`, have the opposite sign, because they
are minus the derivative of the energy. Along the curve E(M) this means:

- Below the moment of the free calculation, the energy falls as the moment grows, and μ↑
  lies below μ↓.
- At the moment of the free calculation, the two levels are equal.
- Above it, μ↑ lies above μ↓.

If a spin has a gap that is wide compared with the smearing, as at a defect in an
insulator or in a molecule, any level inside the gap gives the same number of electrons.
The level in `last` is then only one of them, and the derivative with respect to the
moment jumps at this moment.

**One number for both spins.** `last["fermi"]` remains a single number. With a smearing it
is the mean (μ↑ + μ↓) / 2, which is the derivative of the free energy with respect to the
number of electrons at the fixed moment. With `smearing="fixed"` it is the highest
occupied level of either spin. The energies of [bands and densities of
states](electronic-structure.md) are relative to it.

**Fixed occupations.** With `smearing="fixed"`, the electrons of each spin fill whole
bands, so (N + M) / 2 and (N − M) / 2 must be whole numbers. This suits molecules and
defects with a gap in both spins, such as the triplet of the oxygen molecule with seven
bands of spin up and five of spin down. `last["fermi_levels"]` then contains the highest
occupied band of each spin. A spin without electrons, such as spin down of a hydrogen
atom, has no level, and its entry is NaN.

By default, the number of bands is the number that the spin with more electrons needs. The
log lists `total_magnetization` among the parameters, and the last line of each
calculation shows both levels.

## The energy of iron against its moment

The example computes the curve E(M) of bcc iron and the difference of the two levels along
it:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.visualization import plot

# bcc iron, one atom
a = 2.83  # Å
cell = a / 2 * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
iron = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])

free = DFT(800.0, kpoints=(14, 14, 14), smearing="marzari-vanderbilt", sigma=0.1,
           magmoms=[2.5])  # fmt: skip
lowest = free.compute(iron).energy
moment = free.last["magnetization"]

moments = np.linspace(0.0, 3.2, 17)
energies, splitting = [], []
dft = DFT(800.0, kpoints=(14, 14, 14), smearing="marzari-vanderbilt", sigma=0.1,
          restart=True)  # fmt: skip
for value in moments:
    dft.total_magnetization = float(value)  # each field starts from the last
    energies.append(dft.compute(iron).energy)
    up, down = dft.last["fermi_levels"]
    splitting.append(up - down)

with plot.style():
    fig, (top, bottom) = plot.figure("single", nrows=2, sharex=True)
    top.plot(moments, 1e3 * (np.array(energies) - lowest), "o-")
    top.plot([moment], [0.0], "s")
    top.set_ylabel("energy (meV per atom)")
    bottom.plot(moments, splitting, "o-")
    # twice the derivative of the energy, by differences of the points
    bottom.plot(moments, 2 * np.gradient(energies, moments), "--")
    bottom.axhline(0.0, color="0.6", linewidth=0.5)
    bottom.set_xlabel("moment (Bohr magnetons per atom)")
    bottom.set_ylabel("μ↑ − μ↓ (eV)")
    plot.save(fig, "images/fixed-moment-iron", formats=("png",))
```

![The energy of bcc iron against its moment](images/fixed-moment-iron.png)

*Top: energy of bcc iron with PBE at each fixed moment, relative to the free ferromagnet
(square). Bottom: difference of the Fermi levels of spin up and spin down (circles), and
twice the slope of the curve above from differences of its points (dashed). The levels cross
where the energy is lowest.*

With `restart=True`, the bands and the density are kept when `total_magnetization`
changes, so each point of a scan starts from the one before.

## Spin states of point defects

The charge state of a defect in a semiconductor determines its possible spins: S = ½ for
the neutral substitutional nitrogen of diamond, S = 1 for the negative nitrogen-vacancy
center. A free calculation finds one of the states, but not necessarily the same one for
each configuration of a relaxation, a path of a jump or a set of labels. With
`total_magnetization` = 2 S<sub>z</sub>, every configuration is computed in the same
state, and you can compare states at the same structure:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of diamond with a nitrogen-vacancy center and one electron more
states = {}
for name, moment in (("triplet", 2.0), ("singlet", 0.0)):
    dft = DFT(600.0, kpoints=(1, 1, 1), smearing="fixed", total_magnetization=moment)
    states[name] = dft.compute(cell).energy
```

The state with the highest S<sub>z</sub> of a multiplet is a single determinant, which a
self-consistent calculation describes well. A state with a lower S<sub>z</sub> held in
this way is in general a mixture of multiplets, so interpret its energy with care.

To compute the state after light has moved an electron to another level of the defect, see
[Excited states](excited-states.md). Its orbitals are counted from the state that is held
here.

## What it does not take

The following cannot be combined with `total_magnetization` and raise `InvalidParameter`:

- Noncollinear `magmoms`, `spin_orbit` and `spin_spiral`, because spinors are not divided
  into electrons of spin up and spin down.
- `constrain_moments` and `relax_moments`, because the [constraint of the
  atoms](constraints.md) already sets the moments in the spheres, whose sum is nearly the
  moment of the cell.
- The [dielectric response](dielectric.md), [phonons by perturbation theory](dfpt.md), the
  [force theorem](magnetic-anisotropy.md) of the magnetic anisotropy, the [error of the
  mesh](convergence.md), [`thermal`](bands.md#electrons-at-a-temperature) and
  [`hot_electrons`](hot-electrons.md) with both of its methods, because they fill the bands
  up to one Fermi level. Phonons by finite displacements work with a fixed moment.

A moment larger than the number of electrons also raises `InvalidParameter`, as does a
moment that leaves a fraction of an electron in a spin with `smearing="fixed"`.

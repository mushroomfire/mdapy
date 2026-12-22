# Fixed total moment

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md#a-fixed-total-moment)</p>

With `total_magnetization`, the magnetic moment of the cell is held at a value M, in Bohr
magnetons. The spins are collinear, and of the N electrons (N + M) / 2 have spin up and
(N − M) / 2 spin down. The energy, the forces and the virial are those of the cell at that
moment:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of bcc iron, one atom, periodic along a, b and c
dft = DFT(800.0, total_magnetization=1.5)
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"])  # 1.5
print(dft.last["fermi_levels"])  # of spin up and of spin down, eV
```

It serves two purposes. In a magnetic metal, the energy at moments the free field does not
reach: the fixed-spin-moment curve E(M), from which the Landau coefficients of a model of
longitudinal fluctuations are fitted. And at a point defect of a semiconductor, the spin
state: the same S<sub>z</sub> in every configuration, so that a label is the same state for
the same structure.

`magmoms` still give the first moments, and with them the pattern of signs. Without them
the moment starts spread evenly over the atoms; a moment of zero is then the computation
without spin, both spins alike. For a state of zero moment with the symmetry of the spins
broken, such as an antiferromagnet or two radicals far apart, give `magmoms` of opposite
signs.

!!! note "Energies between spin states in a cell with vacuum"

    The computation without spin and the one with two spins count the gradient corrections
    of a GGA down to different densities, which matters only where the density is as thin
    as far from a molecule or a surface: an oxygen molecule in a box of 5 Å comes out
    0.2 mHa (6 meV) apart between the two at the same moment of zero, and a crystal not at
    all. To compare a state of zero moment of a molecule or a slab with states of other
    moments, give it `magmoms` of zeros, which runs two spins like the others.

## The two Fermi levels

Each spin fills its bands up to its own Fermi level, μ↑ and μ↓, with the same `smearing`
and `sigma` (or `electron_temperature`), and each has its own term of the smearing in the
free energy F. `last["fermi_levels"]` gives the two, in eV. They are the derivatives of the
free energy by the electrons of each spin, so that at a fixed number of electrons

dF/dM = (μ↑ − μ↓) / 2,

in eV per Bohr magneton: half the difference of the levels is the field that would hold the
moment, with the other sign. Below the moment of the free field the energy falls with the
moment and μ↑ lies below μ↓; at that moment the two levels are equal, the fixed field is
the free one, and above it μ↑ lies above μ↓.

Where a spin has a gap and the smearing is narrow against it, as at a defect of an
insulator or in a molecule, any level inside the gap holds its electrons: the level given
is one of them, and the derivative by the moment jumps there.

`last["fermi"]` stays one number. With a smearing it is the mean (μ↑ + μ↓) / 2, the
derivative of the free energy by the number of electrons at the fixed moment. With
`smearing="fixed"` it is the highest level that holds electrons, of either spin; the
energies of [bands and densities of states](electronic-structure.md) are relative to it.

With `smearing="fixed"`, the electrons of each spin fill whole bands: (N + M) / 2 and
(N − M) / 2 must be whole numbers, and the levels of `last["fermi_levels"]` are the highest
band of each spin that holds electrons. A molecule or a defect with a gap in both spins
takes this, such as the triplet of the oxygen molecule with seven bands of spin up and
five of spin down. A spin without electrons, as spin down of a hydrogen atom, has empty
bands and no level: its entry is NaN.

By default the bands are as many as the spin with more electrons needs. The log holds
`total_magnetization` among the parameters, and the last line of each computation both
levels.

## The energy of iron against its moment

The curve E(M) of bcc iron, and the difference of the levels along it:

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

*Above, the energy of bcc iron with PBE held at each moment, relative to the free
ferromagnet (the square, at its moment). Below, the difference of the Fermi levels of
spin up and down (circles) and twice the slope of the curve above by differences of its
points (dashed): the levels cross where the energy is lowest.*

`restart=True` keeps the bands and the density while `total_magnetization` changes, so
that each point of a scan starts from the one before.

## Spin states of point defects

A defect in a semiconductor carries a spin set by its charge state: S = ½ for the neutral
substitutional nitrogen of diamond, S = 1 for the negative nitrogen-vacancy centre. A free
field finds one of the states, and which one may change from a configuration to the next
along a relaxation, a path of a jump or the frames of a set of labels. With
`total_magnetization` = 2 S<sub>z</sub> every configuration is computed in the same state,
and states are compared at the same structure:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of diamond with a nitrogen-vacancy centre and one electron more
states = {}
for name, moment in (("triplet", 2.0), ("singlet", 0.0)):
    dft = DFT(600.0, kpoints=(1, 1, 1), smearing="fixed", total_magnetization=moment)
    states[name] = dft.compute(cell).energy
```

The state of the highest S<sub>z</sub> of a multiplet is one determinant, which the field
describes; a state of lower S<sub>z</sub> held this way is in general a mixture of
multiplets, to be read as such.

## What it does not take

- Noncollinear `magmoms`, `spin_orbit` and `spin_spiral`: spinors have no electrons of
  spin up and down to count. A moment of the cell along an axis would need a field found
  self-consistently, which is not done.
- `constrain_moments` and `relax_moments`: the [constraint of the atoms](constraints.md)
  already sets the moments its spheres hold, whose sum is nearly the moment of the cell.
- The [dielectric response and phonons by perturbation theory](dfpt.md), the
  [force theorem](magnetic-anisotropy.md) of the magnetic anisotropy, the
  [error of the mesh](convergence.md) and the properties of
  [hot electrons](hot-electrons.md): they fill the bands with one Fermi level. Phonons by
  finite displacements take a fixed moment as any calculator.

Each raises `InvalidParameter` and says so, as a moment larger than the electrons does,
or with `smearing="fixed"` one that leaves a fraction of an electron of a spin.

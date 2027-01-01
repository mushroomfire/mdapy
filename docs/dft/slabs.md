# Slabs, dipoles and work functions

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

To compute a surface, use a slab: a cell with vacuum along one of its vectors. This page
explains the correction that a slab with two different surfaces needs, and how to compute
the work function of each surface.

## Slabs and the dipole correction

A slab whose two surfaces differ, such as one with molecules adsorbed on one side, carries
a dipole. Its periodic images then create an artificial electric field in the vacuum and
across the slab. Set `dipole_correction` to the cell vector that crosses the vacuum, and
the [DFT](dft.md) calculator cancels this field with a sawtooth potential ([Neugebauer and
Scheffler 1992](../reference/references.md#neugebauer1992), [Bengtsson
1999](../reference/references.md#bengtsson1999)), as `dipfield` does in Quantum ESPRESSO:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# slab: a System periodic along all three vectors, with vacuum along z

dft = DFT(500.0, kpoints=(8, 8, 1), dipole_correction="z")
result = dft.compute(slab, ("energy", "forces", "virial"))
dft.last["dipole"]  # e·Å, across the vacuum
```

With the correction, the potential is flat on both sides of the slab, and the
[work functions](#work-functions) of the two surfaces differ by the step of the dipole
layer. A slab with two identical surfaces has no dipole, and the correction changes nothing.

**Leave at least 5 Å of vacuum.** The sawtooth rises with the slope that cancels the
field, and falls back in a narrow region in the middle of the widest gap between the atoms
along the vector. This region is a tenth of the cell wide, or a third of the gap if that
is less. The density of the surfaces must not reach it, so the calculator raises
`InvalidParameter` for a gap below 5 Å.

**Energy, forces and stress.** The dipole and its sawtooth are updated with the density in
each step of the self-consistent calculation, like the Hartree potential. The energy
includes the energy of the correcting field, 2πp²/Ω for a dipole p in a cell of volume Ω.
The forces include the force of the field on the ions. The virial includes the change of
the field energy with the strain, whereas Quantum ESPRESSO computes no stress with the
correction.

A [charged cell](charged-cells.md) cannot have a dipole correction.

## Work functions

The work function is the energy that an electron needs to leave the crystal through a
surface. It is the difference between the vacuum level, the electrostatic potential energy
of an electron in the vacuum far from the surface, and the Fermi level.

`work_function` is a method of an [`ElectronicStructure`](electronic-structure.md). It
returns two values, first for the upper surface of the slab, which faces the vacuum along
the box vector, then for the lower one. If the two surfaces differ, compute the slab with
the [dipole correction](#slabs-and-the-dipole-correction). The potential is then flat on
both sides of the slab, with one vacuum level on each side:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import plot

# aluminium (111), four layers stacked ABCA, oxygen in the fcc hollows of the top
a, layer = 4.04 / np.sqrt(2), 4.04 / np.sqrt(3)
box = mdapy.Box(
    [[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 3 * layer + 0.7 + 16.0]]
)
sites = [[0, 0, 0], [1 / 3, 1 / 3, 0], [2 / 3, 2 / 3, 0], [0, 0, 0], [1 / 3, 1 / 3, 0]]
heights = np.array([0, 1, 2, 3, 3]) * layer + [0, 0, 0, 0, 0.7] + 2.0
slab = mdapy.System(np.array(sites) @ box.matrix + np.outer(heights, [0, 0, 1]), box,
                    elements=["Al"] * 4 + ["O"])  # fmt: skip

options = dict(kpoints=(12, 12, 1), smearing="marzari-vanderbilt", sigma=0.1)
structure = electronic_structure(slab, DFT(600.0, **options, dipole_correction="z"))
w = structure.work_function()  # [4.68, 4.04] eV: the oxygen side, then the clean side
z, v = structure.electrostatic_potential().planar_average()  # Å, eV
plain = electronic_structure(slab, DFT(600.0, **options))
z, v0 = plain.electrostatic_potential().planar_average()
plain.work_function()  # [4.33, 4.33] eV: the middle of the vacuum
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(z, v - structure.fermi, label="with the dipole correction")
    ax.plot(z, v0 - plain.fermi, ls="--", label="without")
    ax.set_ylim(-3, 6)
    ax.text(11.3, w[0] + 0.3, f"oxygen side: {w[0]:.2f} eV", fontsize="x-small")
    ax.text(
        23.2, w[1] - 0.6, f"clean side: {w[1]:.2f} eV", fontsize="x-small", ha="right"
    )
    plot.save(fig, "images/electronic-work-function", formats=("png",))
```

![Electrostatic potential across a slab](images/electronic-work-function.png)

*Electrostatic potential energy of an electron, averaged over planes and relative to the
Fermi level, for four layers of aluminum (111) with oxygen on top. With the dipole
correction, the potential in the vacuum is flat on both sides of the jump, at 4.68 eV on
the oxygen side and 4.04 eV on the clean side. Without the correction, an artificial field
tilts the potential, and the middle of the vacuum gives 4.33 eV for both surfaces.*

Where the vacuum levels are read depends on the correction:

- **With the dipole correction**, they are the planar averages of the potential directly
  before and after the jump of the sawtooth. The `axis` is the one of the correction, and
  another `axis` raises `InvalidParameter`.
- **Without it**, `axis` (z by default) is the box vector across the vacuum. The vacuum
  level is the planar average in the middle of the widest gap between the atoms, the same
  for both surfaces. This is right for a slab with two identical surfaces, whose potential
  is flat there.

A cell with a charge has no level in the vacuum, so `work_function` raises
`InvalidParameter`.

The electrons that leave the surface also make the [images of a scanning tunneling
microscope](stm.md), which the same slab gives.

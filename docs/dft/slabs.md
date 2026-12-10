# Slabs, dipoles and work functions

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · under development: see [How it was checked](verification.md)</p>

A slab is a cell with vacuum along one of its vectors. The [DFT](dft.md) corrects the field of the dipole across the vacuum, and its electronic structure gives the work functions of the two surfaces.

## Slabs and the dipole correction

A slab whose two surfaces differ, such as one with molecules adsorbed on one side, carries
a dipole across the vacuum. Its periodic images then put a false field in the vacuum and
across the slab. With `dipole_correction` along the cell vector across the vacuum, a
sawtooth potential cancels that field
([Neugebauer and Scheffler 1992](../reference/references.md#neugebauer1992),
[Bengtsson 1999](../reference/references.md#bengtsson1999)), as Quantum ESPRESSO's
`dipfield` does:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# slab: a System periodic along x and y, with vacuum along z

dft = DFT(500.0, kpoints=(8, 8, 1), dipole_correction="z")
result = dft.compute(slab, ("energy", "forces", "virial"))
dft.last["dipole"]  # e·Å, across the vacuum
```

The sawtooth rises with a slope that cancels the field everywhere but in a narrow region in
the middle of the widest gap between the atoms along that vector, where it falls back:
a tenth of the cell, or a third of the gap when that is less. The gap must be at least
5 Å, so that the density of the surfaces does not reach the jump. Each density of the
self-consistent field has its own dipole and its own sawtooth, as the Hartree potential
does. The energy holds that of the correcting field, 2πp²/Ω for a dipole p in a cell of
volume Ω; the forces hold its push on the ions; the virial holds the change of that
energy with the strain, where Quantum ESPRESSO gives no stress with the correction. The potential is then flat on
both sides of the slab, and the work functions of its two surfaces
([`work_function`](#work-functions)) differ by the step of
the dipole layer. A slab alike on both sides has no dipole, and the correction changes
nothing.

## Work functions

The work function of a surface is the energy from the Fermi level up
to the vacuum level, the electrostatic potential energy of an electron in the vacuum far
from it. A slab whose two surfaces differ needs the calculator's
[dipole correction](#slabs-and-the-dipole-correction), across its
vacuum; the potential is then flat on both sides of the slab, at two vacuum levels:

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

*The electrostatic potential energy of an electron averaged over the planes of four
layers of aluminium (111) with oxygen on top, from the Fermi level. With the dipole
correction the vacuum is flat on both sides of the jump of the sawtooth, at 4.68 eV above
the oxygen and 4.04 eV below the clean side. Without it a false field slopes across the
vacuum, and its middle gives 4.33 eV for both.*

`work_function` gives the work function of the upper surface of the slab in the cell,
which faces the vacuum along the box vector, and of the lower one. With the dipole
correction the vacuum levels are the planar averages next to the jump of its sawtooth,
on either side of it, and `axis` is that of the correction. Without it, `axis` (z by
default) is the box vector across the vacuum, and the vacuum level is the planar average
in the middle of the widest gap between the atoms, the same for both surfaces: right for
a slab alike on both sides, whose potential is flat there.

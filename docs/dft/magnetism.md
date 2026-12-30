# Magnetic states and first moments

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

To compute a magnetic material, give the atoms starting moments. The calculation then
finds a magnetic state, and which one it finds depends on these moments. This page
explains how to choose them. The magnetism chapter has eight pages:

| What you want to do | What you use | Page |
|---|---|---|
| find the magnetic state of a cell, with moments up or down | `magmoms` as numbers | this page |
| fix the size or the direction of each moment and compute the energy of that state | `constrain_moments` | [Constrained moments](constraints.md) |
| fix the moment of the whole cell, with a Fermi level for each spin | `total_magnetization` | [Fixed total moment](fixed-moment.md) |
| let the moments point in any direction, as in canted and triangular orders, or include spin-orbit coupling | `magmoms` as vectors, `spin_orbit` | [Noncollinear magnetism and spin-orbit coupling](noncollinear.md) |
| compute a spiral, in which the moments turn from cell to cell | `spin_spiral` | [Spin spirals](spin-spirals.md) |
| compute the exchange interactions of a ferromagnet, its spin waves and its Curie temperature | `exchange` | [Exchange interactions](exchange.md) |
| compute the Dzyaloshinskii–Moriya interaction of a crystal without inversion symmetry | `spiralization` | [Dzyaloshinskii–Moriya interaction](dmi.md) |
| find the easy axis and the energy it takes to turn the magnetization | `structure.magnetic_anisotropy` | [Magnetic anisotropy](magnetic-anisotropy.md) |

For iron, use a PAW pseudopotential. The norm-conserving one of PseudoDojo makes the
moment too large, as [Iron with moments](functionals.md#iron-with-moments) shows.

## The first moments and the magnetic state

A magnetic cell has more than one self-consistent state. The states differ in the sizes
and the signs of the moments, and one of them always has no moments at all. `magmoms` sets
the moments that the atoms start with, and their signs and sizes decide which state the
calculation ends in. Give each atom roughly the moment you expect it to have, with the
right sign:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of Co2CrNi, periodic along a, b and c
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6})
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"], dft.last["absolute_magnetization"])
print(dft.last["magnetic_moments"], dft.last["held_steps"])
```

MDAPY protects the starting moments while the density is still far from right. In the
first steps it keeps the magnetization at `magmoms` and mixes only the total density. This
lasts until the Hartree energy of the residual of the total density is below 0.27 eV per
atom, but for 12 steps at most. `last["held_steps"]` counts these steps, and the log marks
where they begin and end.

This is necessary because the first step uses the potential of superposed free atoms. In
that potential the bands do not carry the moments they were given, however accurately they
are solved. Take the cell of Co2CrNi above, which starts with 3.6 Bohr magnetons on Co and
Ni together (1.5 on each Co, 0.6 on Ni) and −1 on Cr. The first step returns 0.6 and −0.5,
the second 2.2 and −0.1. As the density settles, the steps return 2.0 and −1.2, on the way
to the ferrimagnetic state with 2.1 and −2.2 that the cell converges to. If the
magnetization were mixed from the first step on, the starting moments would be lost before
the density is right. The calculation would then end in a state with smaller moments or
none, tens of meV per atom too high.

A calculation that starts from a ground state (`restart` or `start`) keeps nothing fixed,
because it already has the magnetization of that state.

To look at the moments, [draw them as
arrows](../analysis/visualization/vibrations-and-moments.md#magnetic-structures).

### Recognizing a wrong state

Three things tell you that a calculation may have ended in the wrong state:

- **The moments are gone.** MDAPY warns if the moments have vanished at the end, and
  `last["moments_lost"]` is `True`. This means that the absolute magnetization is below
  0.05 Bohr magnetons for each atom that started with a moment. The cell is then in the
  state without spin. For a material that is not magnetic this is the ground state. For a
  magnetic one it is a stationary state above the ground state.
- **The moments differ between similar cells.** `last["magnetic_moments"]` contains the
  moment of each atom, and the log shows the magnetization and the absolute magnetization
  in every step. Each label also has `info["magnetization"]` and
  `info["absolute_magnetization"]`, which are written to the file. Start all cells of a
  training set from the same kind of moments, and compare these values between the labels.
- **Another pattern of signs is lower.** Two patterns of signs are two different states,
  whatever the sizes of the moments. If you do not know the magnetic order, as for
  neighboring atoms of chromium, manganese or fcc iron, compute several patterns and keep
  the one with the lowest energy:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

patterns = {
    "ferrimagnetic": {"Cr": -1.0, "Co": 1.5, "Ni": 0.6},
    "ferromagnetic": {"Cr": 1.0, "Co": 1.5, "Ni": 0.6},
}
states = {}
for name, magmoms in patterns.items():
    dft = DFT(600.0, magmoms=magmoms)
    states[name] = (dft.compute(cell).energy, dft.last["magnetic_moments"])
lowest = min(states, key=lambda name: states[name][0])
```

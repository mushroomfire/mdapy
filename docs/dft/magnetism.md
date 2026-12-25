# Magnetic states and first moments

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

The DFT computes magnets with spin, from the moments the atoms start with. This chapter
has eight pages:

| To | Give | Page |
|---|---|---|
| find the magnetic state of a cell, with moments up or down | `magmoms` of numbers | this page |
| hold each moment at a size, or a direction, and get the energy of that state | `constrain_moments` | [Constrained moments](constraints.md) |
| hold the moment of the whole cell, with a Fermi level for each spin | `total_magnetization` | [Fixed total moment](fixed-moment.md) |
| let the moments turn: spirals, canted and triangular orders, spin-orbit coupling | `magmoms` of vectors, `spin_orbit` | [Noncollinear magnetism and spin-orbit coupling](noncollinear.md) |
| turn the moments from cell to cell by a wave vector | `spin_spiral` | [Spin spirals](spin-spirals.md) |
| get the exchange interactions of a ferromagnet, its spin waves and Curie temperature | `exchange` | [Exchange interactions](exchange.md) |
| get the Dzyaloshinskii–Moriya interaction of a crystal without inversion | `spiralization` | [Dzyaloshinskii–Moriya interaction](dmi.md) |
| find the easy axis and the energy of turning the magnetization | `structure.magnetic_anisotropy` | [Magnetic anisotropy](magnetic-anisotropy.md) |

For iron, take a PAW pseudopotential: the norm-conserving one of PseudoDojo gives it too
large a moment ([Iron with moments](functionals.md#iron-with-moments)).

## The first moments and the magnetic state

A magnet has more than one self-consistent state: moments of other sizes and signs, and
always the state without moments. `magmoms` chooses among them, by the signs and the sizes
of the moments the atoms start with. Give each atom about the moment it is expected to
carry, with its sign:

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: a System of Co2CrNi, periodic along a, b and c
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6})
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"], dft.last["absolute_magnetization"])
print(dft.last["magnetic_moments"], dft.last["held_steps"])
```

For the first steps the magnetization stays that of `magmoms`, and the total density alone
is mixed: until the Hartree energy of the residual of the total density is below 0.27 eV
per atom, 12 steps at most. `last["held_steps"]` counts these steps, and the log marks
where they begin and end. In the potential of superposed free atoms, which the first
step has, the bands do not carry the moments they are given, however tightly they are
solved. In a cell of Co2CrNi started as above, with 3.6 Bohr magnetons on its Co and Ni together
(1.5 on each Co, 0.6 on Ni) and −1 on Cr, the first step returns 0.6 and −0.5, the second 2.2 and −0.1, and the steps after,
as the density settles, 2.0 and −1.2: near the 2.1 and −2.2 of the ferrimagnet the cell
converges to. A magnetization mixed from the first steps has lost its start before the
density is right, and the run ends where those steps left it, in a state of smaller
moments or none, tens of meV per atom too high. A computation from a ground state
(`restart`, `start`) holds nothing: its magnetization is that of its state.

What tells a wrong state:

- A computation whose moments are gone at its end warns, and `last["moments_lost"]` is
  `True`: the absolute magnetization is below 0.05 Bohr magnetons for each atom that
  started with a moment. That is the state without spin, the ground state of a cell that
  is not magnetic and otherwise a stationary state above it.
- `last["magnetic_moments"]` gives the moment of each atom, and the log the magnetization
  and the absolute magnetization of every step. With each label, `info["magnetization"]`
  and `info["absolute_magnetization"]` go into the file: compare them across the labels of
  a set, and start the cells of a set alike.
- Two patterns of signs are two states, whatever the sizes. Where the order is not known,
  as for atoms of chromium, manganese or fcc iron that neighbour each other, compute the
  patterns and keep the lowest:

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

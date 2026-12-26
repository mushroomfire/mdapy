# Force constants

Force constants tell how the force on one atom changes when another atom moves.
[Phonons](phonons.md) and the [thermal conductivity](thermal-conductivity.md) follow from
them. `phonons` computes them for you when MDAPY can call the calculator itself. The
functions on this page split the work into steps, so that you can compute the forces with
any program:

1. `displaced_supercells` makes supercells with displaced atoms.
2. You compute the forces on their atoms, with a calculator or with a DFT code.
3. `force_constants` fits the force constants to these forces. It can fit those of third
   order too, which describe the lowest anharmonic terms.

The result, a `ForceConstants`, gives you the phonons. It can also read and write the file
`FORCE_CONSTANTS` of [phonopy](https://phonopy.github.io/phonopy/).

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu"])
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)

moved = displaced_supercells(cell, supercell=4)  # one supercell for fcc
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames)
constants.parameters, constants.error  # 17 free force constants, their error
constants.phonons().frequencies([0.5, 0.5, 0.5])  # THz at X
```

For DFT, whose forces contain some noise, it is usual to displace all atoms at random. Each
pattern is used twice, with the displacements forward and back:

```python
moved = displaced_supercells(
    cell, supercell=4, method="random", displacement=0.03, count=2, seed=1
)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames)
```

With VASP, write the supercells as POSCAR files and read the forces from the OUTCAR files.
VASP groups the atoms by element and may change their order, but `force_constants` finds out
which atom is which:

<!-- skip-test -->
```python
import mdapy as mp

moved = displaced_supercells(cell, supercell=4, method="random", count=2, seed=1)
for k, supercell in enumerate(moved):
    mp.io.write(f"POSCAR-{k:03d}", supercell)
# ... VASP computes each, in its own folder ...
frames = [mp.io.read(f"{k:03d}/OUTCAR", frame=-1) for k in range(len(moved))]
dft = force_constants(cell, frames)
dft.phonons().band_structure("auto")
dft.write("FORCE_CONSTANTS")  # for phonopy
```

## Parameters

`force_constants(cell, frames, *, cutoff=None, cutoff_third=None, symmetry=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cell` | `System` | | | the relaxed cell of the crystal, periodic in every direction, or the cell of a [sheet](sheets.md) |
| `frames` | sequence of `System` | | | supercells of the cell with displaced atoms and a `forces` column in eV/Å. The atoms may be in any order |
| `cutoff` | float64 or `None` | `None` | Å | fit only pairs of atoms up to this distance, see [below](#within-a-cutoff). By default all pairs in the supercell are fitted |
| `cutoff_third` | float64 or `None` | `None` | Å | fit [third order](#third-order) force constants too, for groups of three atoms that are all within this distance of each other |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry operations of the crystal, found by [spglib](../analysis/space-group.md), in the fit. `None` means `True` |

`displaced_supercells(cell, *, supercell, method="finite", displacement=0.01, count=1, seed=None, symmetry=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cell` | `System` | | | the relaxed cell of the crystal, as for `force_constants` |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | how often to repeat the cell along its vectors, or the integer matrix of the supercell, as in [`phonons`](phonons.md#parameters) |
| `method` | str | `"finite"` | | `"finite"`: one atom is displaced in each supercell, as `phonons` does. `"random"`: every atom is displaced in a random direction |
| `displacement` | float64 | 0.01 | Å | how far each displaced atom moves |
| `count` | int32 | 1 | | the number of random patterns. Each one gives two supercells, with the displacements forward and back |
| `seed` | int64 or `None` | `None` | | the seed of the random directions. With `None` they are different each time |
| `symmetry` | bool or `None` | `None` | | for `"finite"`: whether to use the symmetry of the crystal to save supercells, as in `phonons`. `None` means `True` |

### How many supercells

With `"finite"`, `displaced_supercells` returns exactly as many as are needed, which is one
for fcc and bcc, two for hcp, three for L1<sub>2</sub>, and six for each atom of the cell
without symmetry. If your calculation has magnetic moments, give them to the cell as a
column `magmoms`, because they lower the symmetry, as in [`phonons`](phonons.md).

With `"random"` you choose `count`. For fcc, one pattern is enough. Without symmetry, a cell
of n atoms needs at least 3n patterns. If the frames are too few to determine all force
constants, `force_constants` raises `InvalidParameter` and says how many of them they
determine.

You can also use frames of molecular dynamics at a constant volume. You then get the force
constants that describe the forces best at the temperature of the frames, as
[`phonons_from_frames`](thermal-phonons.md#from-frames-of-any-dynamics) does. Pass the cell
at the volume of the frames.

### Within a cutoff

Without `cutoff`, the fit includes every pair of atoms in the supercell with its periodic
boundaries, and uses the symmetry operations that map the supercell onto itself. With
`cutoff`, it includes only pairs up to this distance, and sets the force constants of all
others to zero. It can then use all symmetry operations of the crystal, even if the
supercell has fewer, such as 4 × 4 × 3 cells of fcc. This leaves fewer free force constants:

```python
near = force_constants(cell, frames, cutoff=5.0)
near.cutoff, near.parameters  # 5.0 Å, 9 free force constants
```

The cutoff can be at most half the shortest vector of the supercell, less 0.001 Å. If you
type the distance of a shell of neighbors, the whole shell is included.

**How to choose it.** In a many-body potential such as EAM or NEP, atoms interact through
the atoms between them up to twice the cutoff of the potential, and a short `cutoff` loses
this part. An example is copper with `EAM.zhou` in 6 × 6 × 6 primitive cells. Compared with
a fit without a cutoff, the frequencies change by up to 0.3 THz at 2.6 Å, 0.11 THz at 4.6 Å,
0.04 THz at 5.8 Å and 0.005 THz at 7.0 Å. The `error` of the fit does not show this, because
beyond some cutoff, here 4.6 Å, most of it comes from the anharmonic forces. Compare the
frequencies at two cutoffs instead.

### Third order

With `cutoff_third`, the force constants of third order are fitted together with those of
second order:

```python
both = force_constants(cell, frames, cutoff_third=3.0)  # the random patterns above
both.third.shape  # (1, 64, 64, 3, 3, 3)
both.parameters, both.parameters_third  # 17 and 10
```

Third order needs supercells in which all atoms are displaced at random. If only one atom
moves, the forces contain only the third derivatives with respect to this atom, and
`force_constants` refuses such frames. Use the pairs of forward and back displacements that
`displaced_supercells` makes. The second order part of the force changes its sign between
the two and the third order part does not, so neither disturbs the other.

**Displacement.** The errors of both orders grow with the square of the displacement. Use
0.01 Å for a calculator without noise, and about 0.03 Å for the forces of DFT.

**Cutoff.** For copper with the random patterns above, `error` is 4 % with second order
alone. It falls to 0.7 % with the third order of the nearest neighbors, and to 0.2 % with
all within 5 Å. Interactions beyond the nearest neighbors therefore matter, so increase
`cutoff_third` until your result no longer changes.

## Results

`displaced_supercells` returns a list of `System` with the columns of the cell. They consist
of one cell after the other, each with its atoms in the order of `cell`.

`force_constants` returns a `ForceConstants`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `cell` | `System` | the cell of the crystal |
| `supercell` | (3, 3) int64 | the matrix of the supercell, read-only |
| `second` | (n, nS, 3, 3) float64 | the second order force constants $\Phi$ in eV/Å² between each atom of the cell and each atom of the supercell, read-only. The supercell holds S cells, each with its atoms in the order of `cell`, and the first of them is the cell itself, as in the `force_constants` of `Phonons` |
| `cutoff` | float64 or `None` | the `cutoff` of the fit in Å. `None` if all pairs were fitted, or if the force constants do not come from a fit |
| `parameters` | int64 or `None` | how many free force constants the fit had, after symmetry and the sum rule. `None` without a fit |
| `third` | (n, nS, nS, 3, 3, 3) float64 or `None` | the third order force constants $\Psi$ in eV/Å³ between each atom of the cell and two atoms of the supercell, in the order of `second`, read-only. `None` if there are none |
| `cutoff_third` | float64 or `None` | the `cutoff_third` of the fit in Å, or `None` |
| `parameters_third` | int64 or `None` | how many free third order force constants the fit had, or `None` |
| `error` | float64 or `None` | the relative error of the forces in the fit. `None` without a fit |
| `phonons()` | `Phonons` | the [phonons](phonons.md#results) of the second order force constants |
| `write(path, *, full=False)` | | writes the second order force constants to a `FORCE_CONSTANTS` file of phonopy |

**How to read `error`.** It is the size of the forces that the force constants do not
explain, divided by the size of all forces. The unexplained part consists of the anharmonic
forces and the noise of the calculator. In the examples above it is below 1 % with one atom moved by 0.01 Å, and 4 %
with random displacements of 0.03 Å. A second order fit with an error of a few percent can
still have good force constants, because the cubic part of the forces is the same forward
and back and cancels in the fit, though not in the error.

**Comparison with `phonons`.** With the supercells of `"finite"`, you get the same force
constants as with `phonons` in crystals such as fcc and bcc, in which symmetry turns the
axes x, y and z onto each other. In others the two differ by the error of the finite
differences. For hcp and L1<sub>2</sub> with 0.01 Å this is about 1e-4 THz.

**Force constants from arrays.** `ForceConstants(cell, supercell, second, third=None)` makes
the object from arrays that you already have, such as the `force_constants` of `Phonons`.
Third order force constants take a lot of memory, for example 57 MB for a cell of four atoms
in a supercell of 256. MDAPY refuses arrays of more than 2 GB.

## phonopy's FORCE_CONSTANTS

`write` writes the second order force constants to a file that phonopy can read, and
`read_force_constants(path, cell, supercell)` reads such a file:

```python
from mdapy.properties.phonons import read_force_constants

constants.write("FORCE_CONSTANTS")  # phonopy reads it
back = read_force_constants("FORCE_CONSTANTS", cell, 4)
back.phonons().frequencies([0.5, 0.5, 0.5])
```

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `path` | str or path-like | | | the file, with the force constants in eV/Å² |
| `cell` | `System` | | | the unit cell of the phonopy calculation, with its atoms in the same order |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | the supercell. If you repeated the cell along its vectors, as with `--dim 4 4 4`, give the same numbers. A full matrix must be the transpose of phonopy's, whose columns are the vectors of the supercell |
| `full` | bool | `False` | | for `write`: whether to write the rows of all atoms of the supercell, and not only those of the cell |

**Writing.** By default `write` writes only the rows of the atoms of the cell. phonopy can
read this compact form when its primitive cell is your cell, as with `--pa P`. With
`full=True` phonopy can read the file whatever its primitive cell is.

**Reading.** `read_force_constants` reads both forms. It also reads compact files whose
primitive cell is smaller than your cell, for example that of the cubic cell of fcc, and
finds the missing rows from the translations of the crystal. The force constants must be in
eV/Å², as phonopy writes them from VASP. If they come from another code, such as Quantum
ESPRESSO in Ry/bohr², convert them first.

**Format.** The first line contains the number of rows and the number of columns, or one
number if they are equal. Then follow blocks of four lines, one for each pair of atoms. The
first line of a block names the two atoms, counted from 1, and the other three contain the 3
× 3 force constants. When reading, MDAPY uses only the first of the two atoms, as phonopy
does, because the second follows from the order of the blocks. The atoms are in the order of
phonopy, which lists all copies of the first atom of the cell, then all copies of the
second, and so on. Among the copies, the cell moves fastest along its first vector.

## Errors

`force_constants` raises `InvalidParameter` when

- the box is neither periodic in every direction nor that of a sheet;
- the cell has no atoms, or there are no frames;
- the box of a frame is not the supercell, a frame has no forces, or its atoms do not match
  those of the supercell in place, element and type;
- the frames do not determine all free force constants;
- `cutoff` or `cutoff_third` is not positive, or longer than the limit given
  [above](#within-a-cutoff). The message says how long it may be;
- the fit or the third order force constants would take more than 2 GB. This happens for a
  cell with many atoms, little symmetry and a large supercell. You can then use
  [`phonons`](phonons.md), which does not need a fit.

`displaced_supercells` raises `InvalidParameter` when the box is not of the kinds above or
has no atoms, when `supercell` is not valid, `method` is unknown, `displacement` is not
positive, or `count` is not a positive integer.

`ForceConstants` raises `InvalidParameter` when the box or the supercell is not valid, or
when an array has the wrong shape, contains values that are not finite, or is larger than 2
GB in third order. Its `phonons()` raises it when an atom has neither element nor mass.

`read_force_constants` raises `FileFormatError` when the file is not in the format or names
an atom that the supercell does not have. It raises `InvalidParameter` when the file is for
another number of atoms, or when the force constants of an atom of the cell are missing and
do not follow from a translation of the crystal.

## Definition

The atoms of the supercell are displaced by $\mathbf u_j$ from their places. The force on
atom $i$ is then, up to second order in the displacements,

$$
F_{i\alpha} = -\sum_{j\beta} \Phi_{i\alpha, j\beta}\, u_{j\beta}
- \frac12 \sum_{j\beta, k\gamma} \Psi_{i\alpha, j\beta, k\gamma}\, u_{j\beta} u_{k\gamma} ,
$$

where $i$, $j$ and $k$ are atoms of the supercell, and $\alpha$, $\beta$ and $\gamma$ the
Cartesian directions x, y and z. $\Phi$ are the second derivatives of the energy with
respect to the displacements (`second`), and $\Psi$ the third derivatives (`third`). The
second term is present only with `cutoff_third`.

The force constants of second order obey these relations exactly:

- **Symmetry.** An operation $g = (R, \mathbf t)$ of the crystal, a rotation $R$ followed by
  a translation $\mathbf t$, takes atom $i$ to atom $g i$. For the $3 \times 3$ block
  $\Phi(i, j)$ of two atoms, $\Phi(g i, g j) = R\, \Phi(i, j)\, R^{\mathsf T}$. Without a
  cutoff these are the operations that map the supercell onto itself, and with a cutoff all
  operations of the crystal.
- **Exchange of the two atoms.** $\Phi_{i\alpha, j\beta} = \Phi_{j\beta, i\alpha}$.
- **Sum rule.** $\sum_j \Phi_{i\alpha, j\beta} = 0$, so that moving the whole crystal costs
  no energy.

Those of third order obey the same relations,
$\Psi(g i, g j, g k) = R \otimes R \otimes R\, \Psi(i, j, k)$, where $\otimes$ is the tensor
product and $R$ turns each of the three directions. They do not depend on the order of the
three atoms, and $\sum_k \Psi_{i\alpha, j\beta, k\gamma} = 0$.

The components that these relations leave free are the parameters of the fit, `parameters`
and `parameters_third` of them. The fit minimizes the sum of
$|\mathbf F - \mathbf F_\text{fit}|^2$ over the frames, where $\mathbf F$ are the forces of
the frames and $\mathbf F_\text{fit}$ those of the force constants. `error` is
$|\mathbf F - \mathbf F_\text{fit}| / |\mathbf F|$. The displacement of an atom is measured
from the nearest atom of the supercell, through the periodic boundaries.

## See also

- [Lattice dynamics of solid argon](../examples/argon.md) goes from the forces of a few
  displaced supercells to the thermal conductivity, with the tools of this page.
- [The format of
  `FORCE_CONSTANTS`](https://phonopy.github.io/phonopy/input-files.html#format-of-force-constants)
  in the documentation of phonopy.

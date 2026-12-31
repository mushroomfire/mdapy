# Force constants

Force constants tell how the force on one atom changes when another atom moves.
[Phonons](phonons.md) and the [thermal conductivity](thermal-conductivity.md) follow from
them. `phonons` computes them for you when MDAPY can call the calculator itself. The
functions on this page split the work into steps, so that you can compute the forces with
any program:

1. `displaced_supercells` makes supercells with displaced atoms.
2. You compute the forces on their atoms, with a calculator or with a DFT code.
3. `force_constants` fits the force constants to these forces. It can fit those of third
   and fourth order too, which describe the lowest anharmonic terms.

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

`force_constants(cell, frames, *, cutoff=None, cutoff_third=None, cutoff_fourth=None, symmetry=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cell` | `System` | | | the relaxed cell of the crystal, periodic in every direction, or the cell of a [sheet](sheets.md) |
| `frames` | sequence of `System` | | | supercells of the cell with displaced atoms and a `forces` column in eV/Å. The atoms may be in any order |
| `cutoff` | float64 or `None` | `None` | Å | fit only pairs of atoms up to this distance, see [below](#within-a-cutoff). By default all pairs in the supercell are fitted |
| `cutoff_third` | float64 or `None` | `None` | Å | fit [third order](#third-order) force constants too, for groups of three atoms that are all within this distance of each other |
| `cutoff_fourth` | float64 or `None` | `None` | Å | fit [fourth order](#fourth-order) force constants as well, for groups of four atoms that are all within this distance of each other. Needs `cutoff_third` |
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

### Fourth order

The force constants of fourth order describe the scattering of [four
phonons](heat-transport.md#four-phonons), which lowers the thermal conductivity of some
crystals and of many crystals at high temperature. To fit them
together with second and third order, give `cutoff_fourth` too:

```python
moved = displaced_supercells(
    cell, supercell=4, method="random", displacement=0.05, count=4, seed=2
)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
quartic = force_constants(cell, frames, cutoff_third=5.0, cutoff_fourth=3.7)
quartic.parameters_fourth  # 88 with two shells of neighbors
quartic.fourth.atoms.shape  # (1255, 4), the groups of four atoms
quartic.fourth.values.shape  # (1255, 3, 3, 3, 3), eV/Å⁴
```

The result is stored in `fourth`, a [`FourthOrder`](#fourthorder). It contains only the groups
of four atoms within the cutoff, because an array over all atoms of the supercell would be far
too large.

**Cutoff.** Start with the nearest neighbors. The number of groups grows quickly with the
cutoff: for copper there are 421 with one shell of neighbors, 1255 with two and 12 751 with
three (4.5 Å). The free force constants are 27, 88 and 841. In the example above, `error` is
0.52 % without fourth order, 0.10 % with one shell and 0.08 % with two.

**Displacement.** The fourth order part of the force grows with the cube of the displacement and
is therefore small. For a calculator without noise, use about 0.05 Å. Smaller displacements go
wrong when a shell of neighbors lies at the cutoff of the potential, because the forces jump a
little as atoms cross it. This happens in copper with `EAM.zhou`, whose cutoff is at the fifth
shell: 0.01 Å gives an error of 10 %, but only 0.4 % with a lattice constant of 3.70 Å. For the
forces of DFT, use 0.08 to 0.1 Å. As a test, noise of 1 meV/Å was added to the forces of springs
between nearest neighbors in fcc, with four random patterns. The fourth order force constants
were then wrong by 50 % with displacements of 0.04 Å and by 5 % with 0.08 Å. Without noise, the
errors were 0.2 % and 0.9 %.

**Number of frames.** There must be enough frames for all free force constants, and noise
needs several times more. If there are too few, `force_constants` raises `InvalidParameter`
and says how many force constants they determine.

### Second order from a larger supercell

Force constants of second order often reach farther than those of third and fourth order. You
can compute them in a larger supercell, where one or a few frames are enough, and keep the many
random frames in a smaller one. `with_second` then combines the two fits:

```python
moved = displaced_supercells(cell, supercell=6)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
larger = force_constants(cell, frames)
combined = quartic.with_second(larger)
combined.supercell_second  # 6 x 6 x 6 cells, and 4 x 4 x 4 in combined.supercell
combined.phonons().frequencies([0.5, 0.5, 0.5])
```

`combined` has the second order of `larger` and the third and fourth order of `quartic`. Its
`phonons()` use the larger supercell, and so does the [thermal
conductivity](thermal-conductivity.md) that you compute from it. `with_second` also accepts the
`Phonons` of [`phonons`](phonons.md), for example those with a supercell chosen by MDAPY.

## Results

`displaced_supercells` returns a list of `System` with the columns of the cell. They consist
of one cell after the other, each with its atoms in the order of `cell`.

`force_constants` returns a `ForceConstants`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `cell` | `System` | the cell of the crystal |
| `supercell` | (3, 3) int64 | the matrix of the supercell, read-only |
| `supercell_second` | (3, 3) int64 | the matrix of the supercell of `second`, read-only. It is `supercell` unless the second order comes from [another supercell](#second-order-from-a-larger-supercell) |
| `second` | (n, nS, 3, 3) float64 | the second order force constants $\Phi$ in eV/Å² between each atom of the cell and each atom of the supercell, read-only. The supercell holds S cells, each with its atoms in the order of `cell`, and the first of them is the cell itself, as in the `force_constants` of `Phonons` |
| `cutoff` | float64 or `None` | the `cutoff` of the fit in Å. `None` if all pairs were fitted, or if the force constants do not come from a fit |
| `parameters` | int64 or `None` | how many free force constants the fit had, after symmetry and the sum rule. `None` without a fit |
| `third` | (n, nS, nS, 3, 3, 3) float64 or `None` | the third order force constants $\Psi$ in eV/Å³ between each atom of the cell and two atoms of the supercell, in the order of `second`, read-only. `None` if there are none |
| `cutoff_third` | float64 or `None` | the `cutoff_third` of the fit in Å, or `None` |
| `parameters_third` | int64 or `None` | how many free third order force constants the fit had, or `None` |
| `fourth` | [`FourthOrder`](#fourthorder) or `None` | the fourth order force constants. `None` if there are none |
| `cutoff_fourth` | float64 or `None` | the `cutoff_fourth` of the fit in Å, or `None` |
| `parameters_fourth` | int64 or `None` | how many free fourth order force constants the fit had, or `None` |
| `error` | float64 or `None` | the relative error of the forces in the fit. `None` without a fit |
| `phonons()` | `Phonons` | the [phonons](phonons.md#results) of the second order force constants |
| `with_second(other)` | `ForceConstants` | the same third and fourth order with the second order of `other`, a `ForceConstants` or `Phonons` of the same cell |
| `write(path, *, full=False)` | | writes the second order force constants to a `FORCE_CONSTANTS` file of phonopy |
| `write_third(path)` | | writes the third order force constants to a [`FORCE_CONSTANTS_3RD`](#force_constants_3rd) file of ShengBTE |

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

**Force constants from arrays.** `ForceConstants(cell, supercell, second, third=None,
*, fourth=None, supercell_second=None)` makes the object from arrays that you already have, such
as the `force_constants` of `Phonons`. Give `supercell_second` if `second` is of another
supercell than `third`.
Third order force constants take a lot of memory, for example 57 MB for a cell of four atoms
in a supercell of 256. MDAPY refuses arrays of more than 2 GB.

### FourthOrder

`FourthOrder(cell, atoms, cells, values)` contains the fourth order force constants of Q groups
of four atoms. Every order of the four atoms is a group of its own. The first atom is always in
the cell itself.

| Attribute or method | Type | Meaning |
|---|---|---|
| `cell` | `System` | the cell of the crystal |
| `atoms` | (Q, 4) int64 | the four atoms of each group, as indices in `cell`, read-only |
| `cells` | (Q, 3, 3) int64 | in which cell of the crystal the second, third and fourth atom are: the lattice vectors from the first cell to theirs, in units of the vectors of `cell`, read-only |
| `values` | (Q, 3, 3, 3, 3) float64 | the force constants $\mathrm X$ of each group in eV/Å⁴, read-only |
| `write(path)` | | writes a [`FORCE_CONSTANTS_4TH`](#force_constants_4th) file |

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

## FORCE_CONSTANTS_3RD

[ShengBTE](https://bitbucket.org/sousaw/shengbte) computes the thermal conductivity from the
scattering of three phonons, as [`thermal_conductivity`](thermal-conductivity.md) does. It reads
the third order force constants from a file `FORCE_CONSTANTS_3RD`. `write_third` writes this file
and `read_third_order(path, cell, supercell)` reads it, also when another program wrote it:

```python
from mdapy.properties.phonons import ForceConstants, read_third_order

both.write_third("FORCE_CONSTANTS_3RD")
third = read_third_order("FORCE_CONSTANTS_3RD", cell, both.supercell)
again = ForceConstants(cell, both.supercell, both.second, third)
```

`cell` must be the cell of the calculation, with its atoms in the same order. You choose the
supercell: each atom of a group must be nearer to the first atom than its periodic copies are.
The second order for ShengBTE, `FORCE_CONSTANTS_2ND`, has the
[format of phonopy](#phonopys-force_constants).

**Format.** The first line contains the number of groups of three atoms. Each group is a block
that starts with a blank line and its number, counted from 1. The next two lines are the
Cartesian coordinates in Å of the cells of the second and third atom, seen from the cell of the
first. One line with the three atoms follows, counted from 1. The block ends with 27 lines, each
with three Cartesian axes from 1 to 3 and the force constant in eV/Å³. The last axis changes
fastest.

## FORCE_CONSTANTS_4TH

[FourPhonon](https://github.com/FourPhonon/FourPhonon), an extension of ShengBTE, computes the
scattering of four phonons ([Han et al. 2022](../reference/references.md#han2022)). It reads the
fourth order force constants from a file `FORCE_CONSTANTS_4TH`. `FourthOrder.write` writes this
file and `read_fourth_order(path, cell)` reads it:

```python
from mdapy.properties.phonons import read_fourth_order

quartic.fourth.write("FORCE_CONSTANTS_4TH")
back = read_fourth_order("FORCE_CONSTANTS_4TH", cell)  # a FourthOrder
```

`cell` must be the cell of the calculation, with its atoms in the same order.

**Format.** The first line contains the number of groups. Each group is a block that starts
with a blank line and its number, counted from 1. The next three lines are the Cartesian
coordinates in Å of the cells of the second, third and fourth atom. One line with the four
atoms follows, counted from 1. The block ends with 81 lines, each with four Cartesian axes from
1 to 3 and the force constant in eV/Å⁴. The last axis changes fastest.

## Errors

`force_constants` raises `InvalidParameter` when

- the box is neither periodic in every direction nor that of a sheet;
- the cell has no atoms, or there are no frames;
- the box of a frame is not the supercell, a frame has no forces, or its atoms do not match
  those of the supercell in place, element and type;
- the frames do not determine all free force constants;
- a cutoff is not positive, or longer than the limit given [above](#within-a-cutoff). The
  message says how long it may be;
- `cutoff_fourth` is given without `cutoff_third`;
- the fit or the force constants of one order would take more than 2 GB. This happens for a
  cell with many atoms, little symmetry and a large supercell. You can then use
  [`phonons`](phonons.md), which does not need a fit.

`displaced_supercells` raises `InvalidParameter` when the box is not of the kinds above or
has no atoms, when `supercell` is not valid, `method` is unknown, `displacement` is not
positive, or `count` is not a positive integer.

`ForceConstants` raises `InvalidParameter` when the box or a supercell is not valid, when an
array has the wrong shape, contains values that are not finite, or is larger than 2 GB in third
order, and when `fourth` is not a `FourthOrder` of the same cell. Its `phonons()` raises it when
an atom has neither element nor mass, and `with_second` when the other force constants are not
of the same cell.

`FourthOrder` raises `InvalidParameter` when an array has the wrong shape, `atoms` or `cells`
are not integers, an atom is not in the cell, a group comes twice, or a value is not finite.

`read_force_constants` raises `FileFormatError` when the file is not in the format or names
an atom that the supercell does not have. It raises `InvalidParameter` when the file is for
another number of atoms, or when the force constants of an atom of the cell are missing and
do not follow from a translation of the crystal.

`write_third` raises `InvalidParameter` when there are no third order force constants.
`read_third_order` raises `FileFormatError` when the file is not in the format. It raises
`InvalidParameter` when the file names an atom that the cell does not have, when its cells do not
fit the lattice of `cell`, when the supercell is too small for the groups of the file, or when
the array would take more than 2 GB.

`read_fourth_order` raises `FileFormatError` when the file is not in the format. It raises
`InvalidParameter` when the file names an atom that the cell does not have, or when its cells do
not fit the lattice of `cell`.

## Definition

The atoms of the supercell are displaced by $\mathbf u_j$ from their places. The force on
atom $i$ is then, up to third order in the displacements,

$$
F_{i\alpha} = -\sum_{j\beta} \Phi_{i\alpha, j\beta}\, u_{j\beta}
- \frac12 \sum_{j\beta, k\gamma} \Psi_{i\alpha, j\beta, k\gamma}\, u_{j\beta} u_{k\gamma}
- \frac16 \sum_{j\beta, k\gamma, l\delta} \mathrm X_{i\alpha, j\beta, k\gamma, l\delta}\,
u_{j\beta} u_{k\gamma} u_{l\delta} ,
$$

where $i$, $j$, $k$ and $l$ are atoms of the supercell, and $\alpha$, $\beta$, $\gamma$ and
$\delta$ the Cartesian directions x, y and z. $\Phi$ are the second derivatives of the energy with
respect to the displacements (`second`), $\Psi$ the third derivatives (`third`), and
$\mathrm X$ the fourth derivatives (`fourth`). The second term is present only with
`cutoff_third`, and the third only with `cutoff_fourth`.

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
three atoms, and $\sum_k \Psi_{i\alpha, j\beta, k\gamma} = 0$. Those of fourth order obey them
too, with four factors $R$ and $\sum_l \mathrm X_{i\alpha, j\beta, k\gamma, l\delta} = 0$.

The components that these relations leave free are the parameters of the fit. Their numbers are
`parameters`, `parameters_third` and `parameters_fourth`. The fit minimizes the sum of
$|\mathbf F - \mathbf F_\text{fit}|^2$ over the frames, where $\mathbf F$ are the forces of
the frames and $\mathbf F_\text{fit}$ those of the force constants. `error` is
$|\mathbf F - \mathbf F_\text{fit}| / |\mathbf F|$. The displacement of an atom is measured
from the nearest atom of the supercell, through the periodic boundaries.

## See also

- [Lattice dynamics of solid argon](../examples/argon.md) goes from the forces of a few
  displaced supercells to the thermal conductivity, with the tools of this page.
- [Han et al. (2022)](../reference/references.md#han2022) describe FourPhonon and the
  scattering of four phonons.
- [The format of
  `FORCE_CONSTANTS`](https://phonopy.github.io/phonopy/input-files.html#format-of-force-constants)
  in the documentation of phonopy.

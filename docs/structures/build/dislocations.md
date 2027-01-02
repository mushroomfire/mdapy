# Dislocations

MDAPY builds straight dislocations in four ways:

- **`insert_dislocation`** displaces the atoms of any system by the elastic field of a
  dislocation, in isotropic or anisotropic elasticity.
- **`edge_dislocation`** joins two crystals along a plane, where the lower one has one
  period more than the upper one.
- **`dislocation_cylinder`** builds a cylinder around a dislocation, with a fixed outer
  shell.
- **`dislocation_quadrupole`** builds a periodic crystal with two opposite dislocations.

The cylinder and the quadrupole are the two usual models for studying a dislocation core
with atoms. They take a common dislocation of bcc, fcc or diamond crystals from the table
`DISLOCATIONS`, or one that you define.

```python
import numpy as np
from mdapy.build import build_crystal, edge_dislocation, insert_dislocation

# a screw dislocation along [111] in iron
iron = build_crystal(
    "bcc",
    2.87,
    elements="Fe",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(10, 16, 2),
)
center = iron.box.matrix.diagonal() / 2 + [0.1, 0.1, 0.0]
screw = insert_dislocation(iron, [0, 0, 2.87 * np.sqrt(3) / 2], line="z", center=center)

# an edge dislocation in copper: x along [1-10], y along the line, z normal
# to the (111) glide plane; its Burgers vector along +y is 1/2 [-110]
cell = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
)
edge = edge_dislocation(cell, (30, 2, 12))
```

When the edge dislocation is relaxed with a potential, it splits into two partials:

```python
from mdapy.calculators import EAM
from mdapy.identify import CommonNeighborAnalysis
from mdapy.simulation import minimize
from mdapy.visualization import render, write_png

relaxed = minimize(edge, EAM.zhou(["Cu"]), max_force=1e-3, max_steps=3000).system

cna = CommonNeighborAnalysis()
core = cna.compute(relaxed)
size = {"width": 600, "height": 500}
along_screw = render(screw, color=cna.compute(screw), view="top", **size, legend=True)
along_edge = render(
    relaxed, atoms=core.structure != 1, color=core, view="back", **size, legend=True
)
write_png("images/dislocations.png", np.hstack([along_screw, along_edge]))
```

![Dislocations](images/dislocations.png)

*Left: the screw dislocation in iron, seen along its line. The atoms around the core
(white) are not bcc, the others are (amber). Most atoms at the faces of the box are not
bcc either, because the displacements do not fit a periodic box. Right: the relaxed edge
dislocation in copper, seen along its line and without the fcc atoms. Two Shockley
partials (white) enclose a ribbon of stacking fault (red). The rows at the top and the
bottom are the free surfaces.*

## Anisotropic elasticity, cylinders and quadrupoles

If you give the elastic constants of the crystal, the displacements are those of
anisotropic elasticity. The two models always need the elastic constants, in the axes of
the cubic cell. The example computes them with the same potentials that relax the models,
and the atoms of the shell stay fixed during the relaxation:

```python
from mdapy.build import DISLOCATIONS, dislocation_cylinder, dislocation_quadrupole
from mdapy.identify import DiamondStructure
from mdapy.properties.elastic import elastic_constants

zhou_cu, zhou_fe = EAM.zhou(["Cu"]), EAM.zhou(["Fe"])
cu = minimize(
    build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3)), zhou_cu, cell="full"
).system
fe = minimize(
    build_crystal("bcc", 2.865, elements="Fe", repeat=(4, 4, 4)), zhou_fe, cell="full"
).system
a_cu, a_fe = cu.box.matrix[0, 0] / 3, fe.box.matrix[0, 0] / 4  # 3.615, 2.866 Å
c_cu = elastic_constants(cu, zhou_cu).constants  # GPa: C11 168.5, C12 121.6, C44 75.4
c_fe = elastic_constants(fe, zhou_fe).constants  # GPa: 229.6, 135.5, 116.7

# a screw dislocation of iron in anisotropic elasticity, in any system
anisotropic = insert_dislocation(
    iron,
    [0, 0, 2.87 * np.sqrt(3) / 2],
    center=center,
    elastic=c_fe,
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
)

# an edge dislocation of copper split into Shockley partials 20 Å apart, in
# a cylinder of radius 50 Å whose outer 6 Å are fixed
edge = dislocation_cylinder(
    "fcc edge", a_cu, c_cu, 50.0, elements="Cu", length=2, dissociation=20.0
)
edge = minimize(edge, zhou_cu, max_force=1e-3).system  # the shell stays put

# a periodic quadrupole of screw dislocations of iron
quadrupole = dislocation_quadrupole("bcc screw", a_fe, c_fe, (8, 14, 1), elements="Fe")
quadrupole = minimize(quadrupole, zhou_fe, max_force=1e-3).system

# a 30° partial of silicon, its stacking fault reaching out to -x
partial = dislocation_cylinder(
    "diamond 30 partial", 5.431, (165.6, 63.9, 79.5), 30.0, elements="Si", length=2
)

size = {"width": 500, "height": 500, "view": "top"}
fcc = cna.compute(edge)
pictures = [
    render(edge, atoms=fcc.structure != 1, color=fcc, box=False, **size, legend=True),
    render(quadrupole, color=cna.compute(quadrupole), **size, legend=True),
    render(
        partial,
        color=DiamondStructure().compute(partial),
        box=False,
        **size,
        legend=True,
    ),
]
write_png("images/dislocation-models.png", np.hstack(pictures))
```

![Dislocation models](images/dislocation-models.png)

*All three are seen along the lines. Left: the relaxed edge dislocation in copper without
the fcc atoms, with two Shockley partials (white), the ribbon of stacking fault between
them (red) and the free surface of the cylinder. Middle: the relaxed quadrupole of screw
dislocations in iron. Each core consists of three columns of atoms that are not bcc
(white). Right: the 30° partial of silicon as built, on the glide set of the {111} planes.
Its intrinsic stacking fault is hexagonal diamond (orange).*

## Common dislocations

`DISLOCATIONS` contains the dislocations of this table. In each of them, x lies in the
glide plane, y is normal to it, and z is along the line. The Burgers vector is the one
that the [dislocation analysis](../../analysis/dislocations.md) finds along +z:

| Name | Burgers vector | x | y | z (line) | Partials |
|---|---|---|---|---|---|
| `"bcc screw"` | 1/2[-1-1-1] | [11-2] | [-110] | [111] | |
| `"bcc edge"` | 1/2[-1-1-1] | [111] | [-110] | [-1-12] | |
| `"bcc mixed"` | 1/2[-1-1-1], 70.5° | [-1-1-2] | [-110] | [11-1] | |
| `"bcc <100> edge"` | [-100] | [100] | [010] | [001] | |
| `"bcc <100>{110} edge"` | [-100] | [100] | [011] | [0-11] | |
| `"fcc screw"` | 1/2[-110] | [11-2] | [111] | [1-10] | 1/6[-211] + 1/6[-12-1] |
| `"fcc edge"` | 1/2[-110] | [1-10] | [111] | [-1-12] | 1/6[-211] + 1/6[-12-1] |
| `"diamond screw"` | 1/2[-110] | [11-2] | [111] | [1-10] | two 30° partials |
| `"diamond 60"` | 1/2[-101] | [11-2] | [111] | [1-10] | 1/6[-211] (30°) + 1/6[-1-12] (90°) |
| `"diamond 30 partial"` | 1/6[-12-1] | [11-2] | [111] | [1-10] | |
| `"diamond 90 partial"` | 1/6[-1-12] | [11-2] | [111] | [1-10] | |

The dislocations of diamond lie on the glide set, which means between two planes that are
close together. The bcc screw dislocation is in its easy core.

For another dislocation, define a
`Dislocation(structure, orientation, burgers, *, partial=False, core=(0.5, 0.5))`:

- `structure` is any cubic structure of [`build_crystal`](crystals.md).
- `orientation` gives the crystal directions along x, y and z, which must be orthogonal
  and right-handed.
- `burgers` is the Burgers vector in units of the lattice constant, in the axes of the
  cubic cell. It must lie in the glide plane.
- `partial=True` marks a single Shockley partial, which has a stacking fault on its −x
  side.
- `core` is the pair (s, t) that places the line. The line is s rows of atoms along x from
  a row of the plane below it, and a fraction t of the way to the plane above.

## Parameters

`insert_dislocation(system, burgers, *, line=2, normal=1, center=None, poisson=1/3, elastic=None, orientation=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `burgers` | (3,) float64 | | Å | the Burgers vector that the dislocation analysis finds along +`line`. It must lie in the plane of cut. Its part along `line` is the screw part, the rest is the edge part |
| `line` | int32 or str | `"z"` | | the Cartesian axis along the dislocation line |
| `normal` | int32 or str | `"y"` | | the Cartesian axis normal to the plane of cut, other than `line` |
| `center` | (3,) float64 | center of the box | Å | a point on the dislocation line |
| `poisson` | float64 | 1/3 | | Poisson's ratio, used for the edge part in isotropic elasticity |
| `elastic` | (3,) or (6, 6) float64 | `None` | any | the elastic constants (C11, C12, C44) or their Voigt matrix, in the axes of the cubic cell. If given, the displacements are those of anisotropic elasticity |
| `orientation` | three directions | the cubic axes | | the crystal directions along x, y and z, used with `elastic` |

`dislocation_cylinder(dislocation, a, elastic, radius, *, elements="X", length=1, fixed=6.0, dissociation=0.0, displaced=True, force_constants=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `dislocation` | str or `Dislocation` | | | a name from `DISLOCATIONS` or a `Dislocation` that you define |
| `a` | float64 | | Å | the lattice constant |
| `elastic` | (3,) or (6, 6) float64 | | any | the elastic constants (C11, C12, C44) or their Voigt matrix, in the axes of the cubic cell |
| `radius` | float64 | | Å | the radius of the cylinder |
| `elements` | str or sequence | `"X"` | | as for `build_crystal` |
| `length` | int32 | 1 | | the number of periods of the crystal along the line |
| `fixed` | float64 | 6 | Å | the thickness of the outer shell whose atoms are fixed. It should be at least the cutoff of the potential |
| `dissociation` | float64 | 0 | Å | the distance between the two Shockley partials of an fcc or diamond dislocation, rounded to whole rows of atoms. With 0 the dislocation does not split |
| `displaced` | bool | `True` | | with `False`, the same atoms in the same order stay at their places in the perfect crystal. This is the reference for the [analyses of the core](../../analysis/dislocation-cores.md) |
| `force_constants` | `Phonons` or `ForceConstants` | `None` | | the force constants of the crystal in a cell with the axes of the cylinder and its period along z. They add the shifts of the sublattices under strain, which a crystal such as diamond needs with a [flexible boundary](../../properties/flexible-boundary.md) |

`dislocation_quadrupole(dislocation, a, elastic, repeat, *, elements="X", dissociation=0.0, displaced=True)`

`repeat` gives the numbers of periods of the oriented crystal along x, y and z, at least 2
along x and y. The other parameters are those of `dislocation_cylinder`. The dislocation
must be a perfect one, not a partial. With `displaced=False`, the box is not tilted
either.

`edge_dislocation(cell, repeat)`

`cell` is an orthogonal periodic cell whose period along x is the Burgers vector. `repeat`
is (nx, ny, nz): there are nx + 1 periods along x below the line and nx above it, ny
periods along y, and nz along z, at least 2.

## Results

**`insert_dislocation`** returns the same atoms at their new positions, in the same box.
The displacements do not fit a box that is periodic across the line, so the crystal is not
continuous at the faces of such a box. The plane of cut also reaches one of these faces.

**`edge_dislocation`** returns the positions and elements of the two crystals. The lower
one is compressed along x and the upper one is stretched, both to nx + 1/2 periods. The
box is periodic along x and y but not along z. The line runs along y between the two
crystals, in the middle of x. The core forms only when the system is relaxed with a
potential. In fcc metals, the dislocation then splits into two Shockley partials with a
ribbon of stacking fault between them.

**`dislocation_cylinder`** returns the cylinder with its axis along z, in a box that is
periodic only along z. The line is in the middle of x and y; if the dislocation is split,
the middle lies between the two partials. The column `movable`, (N, 3) bool, is `False`
for the atoms of the shell, so `minimize` keeps them fixed. To let them follow the core
instead, so that a small cylinder is enough, use
[`relax_dislocation`](../../properties/flexible-boundary.md).

**`dislocation_quadrupole`** returns a fully periodic crystal. One dislocation is at a
quarter of the box along x and y; if it is split, its partial on the −x side is there. The
opposite dislocation is half a box away along both. Each dislocation is therefore
surrounded by four of the opposite sign. The box is tilted by the plastic strain of the
two dislocations. If the Burgers vector has an edge part, a slab of atoms between the two
glide planes is removed, as the [definition](#definition) explains.

## Errors

All of these raise `InvalidParameter`.

`insert_dislocation` raises it when

- `line` and `normal` are the same axis, or an axis is unknown;
- the Burgers vector does not have three components or does not lie in the plane of cut;
- Poisson's ratio is not between −1 and 0.5;
- the elastic constants do not have the shape (3,) or (6, 6), or are not symmetric and
  positive definite;
- `orientation` is not three orthogonal directions;
- an atom lies on the line.

`edge_dislocation` raises it when the cell is not orthogonal and periodic, or a number in
`repeat` is too small.

`Dislocation` raises it when

- the structure is not cubic;
- the orientation is not orthogonal and right-handed;
- the Burgers vector is zero or does not lie in the glide plane.

`dislocation_cylinder` and `dislocation_quadrupole` raise it when

- the name is unknown, the lattice constant is not positive, or the elastic constants are
  not valid;
- `radius` is not positive, `fixed` or `dissociation` is negative, or `length` is not a
  positive integer;
- `repeat` is not three positive integers, or is below 2 along x or y;
- the dislocation of a quadrupole is a partial;
- `dissociation` is given for a dislocation that cannot split. This is the case for a
  partial, for a structure other than fcc and diamond, for a glide plane other than {111},
  and for a Burgers vector that is not the sum of two Shockley partials.

## Definition

**Sign of the Burgers vector.** The Burgers vector $\mathbf b$ of a dislocation along
+`line` is the one that the [dislocation analysis](../../analysis/dislocations.md) finds,
which is also that of OVITO. It is the opposite of the Burgers vector of Hirth and Lothe
(FS/RH). Their formulas are therefore used here with $-\mathbf b$.

**Isotropic elasticity.** The coordinates are measured from `center`: $x_2$ along
`normal`, $x_3$ along `line`, and $x_1$ along the third Cartesian axis. The screw part
$b_s$ of the Burgers vector, its component along $x_3$, displaces the atoms along the
line. The edge part $b_e$, its component along $x_1$, displaces them across it:

$$
u_3 = -\frac{b_s}{2\pi} \operatorname{atan2}(x_2, x_1),
$$

$$
u_1 = -\frac{b_e}{2\pi}\left[\arctan\frac{x_2}{x_1} + \frac{x_1 x_2}{2(1-\nu)(x_1^2 + x_2^2)}\right],
\qquad
u_2 = \frac{b_e}{2\pi}\left[\frac{1-2\nu}{4(1-\nu)} \ln(x_1^2 + x_2^2) + \frac{x_1^2 - x_2^2}{4(1-\nu)(x_1^2+x_2^2)}\right],
$$

where $u_1$, $u_2$ and $u_3$ are the displacements along $x_1$, $x_2$ and $x_3$, and $\nu$
is Poisson's ratio. Take a closed circuit from atom to atom, counterclockwise around the
line. The same steps in the perfect crystal add up to $\mathbf b$.

The cut of the screw part is the half plane $x_1 < 0$. The cut of the edge part is the
half plane $x_1 > 0$. There, for $b_e > 0$, the atoms above the plane move by $|b_e|/2$
along $+x_1$ before the displacement, and those below it move back by $|b_e|/2$ after it.
For $b_e < 0$, above and below change places. atomsk does the same with
`-dislocation ... edge`.

The formulas and the cuts of this section hold when $x_1$, $x_2$ and $x_3$ are in a
right-handed order, as with the default axes. In a left-handed order, for example with the
line along z and the normal along x, they are used with the opposite sign of $\mathbf b$.
The Burgers vector along +`line` is then still $\mathbf b$.

**Anisotropic elasticity.** With the elastic constants $C_{ijkl}$ in the axes $x_1$,
$x_2$, $x_3$ of the dislocation, the displacements are those of Stroh:

$$
\mathbf u = -\frac{1}{\pi} \operatorname{Im} \sum_{\alpha=1}^{3}
\mathbf a_\alpha \ln(x_1 + p_\alpha x_2)\, \mathbf l_\alpha \cdot \mathbf b ,
$$

where $\mathbf u$ is the displacement and $\operatorname{Im}$ the imaginary part.
$\alpha = 1, 2, 3$ numbers the roots $p_\alpha$ with positive imaginary part of
$\det[Q + p(R + R^\mathsf T) + p^2 T] = 0$, with the $3 \times 3$ matrices
$Q_{ik} = C_{i1k1}$, $R_{ik} = C_{i1k2}$ and $T_{ik} = C_{i2k2}$.
$(\mathbf a_\alpha, \mathbf l_\alpha)$ are the eigenvectors of the sextic problem of
Stroh, the parts of the displacement and of the traction for each root. They are scaled to
$2\, \mathbf a_\alpha \cdot \mathbf l_\alpha = 1$.

Here the cut is the half plane $x_1 < 0$ for both parts. Across it, from below to above,
the displacement drops by $\mathbf b$. With the line along z and the cut normal to y,
these are the displacements that atomsk gives with an elastic tensor for $-\mathbf b$.

If two roots are closer than $10^{-4}$, the crystal is practically isotropic about the
line. The isotropic displacements above are then used, with Poisson's ratio of the Voigt
average.

**Partials.** In the two models, a dislocation splits on its {111} glide plane into
Shockley partials $\mathbf b = \mathbf b_1 + \mathbf b_2$, with $\mathbf b_2$ on the +x
side. Between the partials, the crystal above the plane moves by $-\mathbf b_2$. This must
make an intrinsic stacking fault, so $-\mathbf b_2$ is the projection on the plane of the
vector to a nearest neighbor above it. Each line lies between two planes of atoms and
between rows of atoms along x. The displacements are computed at the positions of the
perfect crystal.

**Quadrupole.** The cut runs from the first dislocation along its glide plane to halfway,
then across the planes in between, and then along the glide plane of the second
dislocation to that dislocation. Where the cut crosses the planes, an edge part $b_x$
would open a gap or push atoms together. The second dislocation is placed above or below
the first in such a way that atoms are pushed together, and the slab of atoms of width
$|b_x|$ beside the cut is removed.

The displacements of the two dislocations and of their images within 10 periods of the box
in both directions are summed. This sum is periodic only up to a linear term. The term is
set so that the displacements change by $\Delta_k$ from one periodic image to the next,
and the box vectors $\mathbf c_k$ ($k = 1, 2$) become $\mathbf c_k + \Delta_k$:

$$
\Delta_k = -\frac{1}{L_x L_y} \sum_{\text{cuts}} \mathbf b_s
\,(\hat{\mathbf z} \times \mathbf d_s) \cdot \mathbf c_k ,
$$

where $L_x$ and $L_y$ are the lengths of the box along x and y, $\hat{\mathbf z}$ is the
unit vector along the lines, $\mathbf d_s$ is each piece of the cut, and $\mathbf b_s$ is
minus the sum of the Burgers vectors of the lines before that piece. $\Delta_k$ is the
plastic strain of the two dislocations, which leaves no mean stress in linear elasticity.
The cores of edge dislocations leave a stress that falls with the area of the box.

!!! quote "Please cite"
    [Hirth and Lothe (1982)](../../reference/references.md#hirth1982); with
    elastic constants [Stroh (1958)](../../reference/references.md#stroh1958);
    for the quadrupole [Bulatov and Cai (2006)](../../reference/references.md#bulatov2006).

## See also

- [Dislocation loops](loops-and-precipitates.md) builds closed lines, by themselves or with
  interstitials or vacancies.
- [Dislocation cores](../../analysis/dislocation-cores.md) computes the differential
  displacements, the Nye tensor and the disregistry of these models.
- [Surfaces and slip systems](slip-systems.md) lists the slip systems of these
  dislocations.
- [Defect energies](../../properties/defect-energies.md) computes their stacking fault
  energies.
- atomsk [`-dislocation`](https://atomsk.univ-lille.fr/doc/en/option_disloc.html) gives
  the same positions, to rounding, for the opposite Burgers vector, because atomsk follows
  Hirth and Lothe. This holds for isotropic screw and edge dislocations, and with an
  elastic tensor for a line along z and a cut normal to y.
- [matscipy](https://github.com/libAtoms/matscipy) has a dislocation module that builds
  the same models.

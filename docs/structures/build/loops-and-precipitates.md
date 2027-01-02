# Dislocation loops, voids and precipitates

Irradiation and aging fill a metal with small defects: loops of dislocation, voids,
gas bubbles, stacking fault tetrahedra and precipitates. MDAPY puts them into a crystal
with three functions:

- **`insert_dislocation_loop`** makes a flat loop of any Burgers vector and shape. It adds
  or removes the atoms of the loop and displaces the others by its elastic field.
- **`insert_stacking_fault_tetrahedron`** makes a stacking fault tetrahedron in an fcc
  crystal.
- **`insert_particle`** puts a piece of another crystal in place of the atoms that were
  there.

Voids and coherent precipitates need [no function of their own](#voids-bubbles-and-precipitates).

All of them build the geometry only, without a potential. Minimize the energy before you
start a simulation.

```python
import numpy as np
from mdapy.build import (
    build_crystal,
    insert_dislocation_loop,
    insert_stacking_fault_tetrahedron,
)

a_fe, a_cu = 2.866, 3.615
iron = build_crystal("bcc", a_fe, elements="Fe", repeat=(24, 24, 24))
copper = build_crystal("fcc", a_cu, elements="Cu", repeat=(18, 18, 18))

# an interstitial loop 1/2 [111] in iron with a radius of 20 Å
b = a_fe / 2 * np.array([1, 1, 1])
loop = insert_dislocation_loop(iron, b, [1, 1, 1], 20.0)
len(loop) - len(iron)  # 261 interstitials

# the opposite Burgers vector removes atoms: a vacancy loop
vacancies = insert_dislocation_loop(iron, -b, [1, 1, 1], 20.0)
len(vacancies) - len(iron)  # -261

# a hexagonal Frank loop in copper, its sides along <110>
frank = insert_dislocation_loop(
    copper, a_cu / 3 * np.array([1, 1, 1]), [1, 1, 1], 20.0, sides=6, edge=[1, -1, 0]
)

# a tetrahedron from a triangle of vacancies with 14 atoms along each side
tetrahedron = insert_stacking_fault_tetrahedron(copper, 14)
len(copper) - len(tetrahedron)  # 105 vacancies
```

The [dislocation analysis](../../analysis/dislocations.md) finds the lines in these
crystals:

```python
from mdapy.analysis import DislocationAnalysis
from mdapy.visualization import render, write_png

pictures = []
for system, crystal in ((loop, "bcc"), (frank, "fcc"), (tetrahedron, "fcc")):
    found = DislocationAnalysis(crystal).compute(system)
    defect = found.structure != found.names.index(crystal)
    legend = {
        found.names[k]: found.colors[k] for k in np.unique(found.structure[defect])
    }
    for family in {line.family for line in found.lines}:
        legend[family] = DislocationAnalysis.FAMILY_COLORS[crystal][family]
    pictures.append(
        render(
            system,
            atoms=defect,
            color=found,
            radius=0.6,
            dislocations=found,
            legend=legend,
            box=False,
            width=500,
            height=500,
        )
    )
write_png("images/loops.png", np.hstack(pictures))
```

![Two dislocation loops and a stacking fault tetrahedron](images/loops.png)

*The crystals as they were built, seen along [111], without the atoms of the perfect
crystal. Left: the interstitial loop in iron, a closed line (blue) with the Burgers vector
1/2⟨111⟩. Middle: the Frank loop in copper (light blue line). The extra plane of atoms lies
between two planes of hcp (red). Right: the stacking fault tetrahedron. Its four faces are
stacking faults (red), and a stair-rod dislocation (magenta) runs along each of its six
edges.*

A periodic box keeps its size and shape, so the crystal is under stress until the box is
relaxed too:

```python
from mdapy.calculators import EAM
from mdapy.simulation import minimize

relaxed = minimize(loop, EAM.zhou(["Fe"]), cell="full", max_force=0.01).system
```

A small vacancy loop may change its shape during the minimization. A Frank loop of
vacancies in copper, for example, turns into a stacking fault tetrahedron.

## Common loops

The Burgers vector is in Å and both vectors are in the axes of the box, so the table holds
for a crystal whose axes are those of the box. The signs are those of interstitial loops.

| Crystal | Loop | `burgers` | `normal` | Sides of a polygon along |
|---|---|---|---|---|
| bcc | 1/2⟨111⟩ | `a / 2 * [1, 1, 1]` | `[1, 1, 1]` | ⟨112⟩, six |
| bcc | ⟨100⟩ | `a * [1, 0, 0]` | `[1, 0, 0]` | ⟨100⟩ or ⟨110⟩, four |
| fcc | Frank, 1/3⟨111⟩ | `a / 3 * [1, 1, 1]` | `[1, 1, 1]` | ⟨110⟩, six |
| fcc | perfect, 1/2⟨110⟩ | `a / 2 * [1, 1, 0]` | `[1, 1, 0]` or `[1, 1, 1]` | |
| hcp | basal, 1/2⟨0001⟩ | `[0, 0, c / 2]` | `[0, 0, 1]` | |
| hcp | basal, 1/6⟨20-23⟩ | `[a / 3**0.5, 0, c / 2]` | `[0, 0, 1]` | |
| hcp | basal, ⟨0001⟩ | `[0, 0, c]` | `[0, 0, 1]` | |
| hcp | prismatic, 1/3⟨11-20⟩ | `[0, a, 0]` | `[0, 1, 0]` | |

The rows of hcp belong to a crystal with x along [10-10], y along [-12-10] and z along
[0001], which is `orientation=[(1, 0, -1, 0), (-1, 2, -1, 0), (0, 0, 0, 1)]` in
[`build_crystal`](crystals.md).

In the basal 1/2⟨0001⟩ loops, a plane of hcp more or less would put two like planes on each
other. MDAPY therefore moves one plane inside the loop to the third kind of sites, and the
stacking becomes ABAB**C**ABAB for both characters of the loop. A loop of 1/6⟨20-23⟩ needs
no such plane, because its shear removes the contact.

## Voids, bubbles and precipitates

A void is a mask, and so is a coherent precipitate, where only the elements change. For a
bubble, take as many atoms from the middle of a helium crystal as you want and put them into
the void. `insert_particle` also places a precipitate with another lattice or orientation:

```python
from mdapy.build import insert_particle, substitute

middle = iron.box.matrix.sum(axis=0) / 2
distance = np.linalg.norm(iron["positions"] - middle, axis=1)
void = iron.filter(distance > 12)
coherent = substitute(iron, "Cr", atoms=distance < 12)

# a bubble with one helium atom per vacancy
helium = build_crystal("fcc", 3.3, elements="He", repeat=(10, 10, 10))
away = np.linalg.norm(helium["positions"] - helium.box.matrix.sum(axis=0) / 2, axis=1)
count = len(iron) - len(void)  # 609
gas = helium.gather(np.argsort(away)[:count])
bubble = insert_particle(void, gas, min_distance=1.5)

# fcc copper in iron, (111) on (110) and [1-10] along [1-11]
matrix = build_crystal(
    "bcc",
    a_fe,
    elements="Fe",
    orientation=[(1, -1, 1), (1, -1, -2), (1, 1, 0)],
    repeat=(24, 9, 15),
)
block = build_crystal(
    "fcc",
    a_cu,
    elements="Cu",
    orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)],
    repeat=(16, 10, 7),
)
away = np.linalg.norm(block["positions"] - block.box.matrix.sum(axis=0) / 2, axis=1)
precipitate = insert_particle(matrix, block.filter(away < 18))
```

The lattice constant of the helium sets its density. Choose it so that the gas fills the
void without touching the wall. The closest helium and iron atoms are 1.6 Å apart here.

```python
from mdapy.identify import CommonNeighborAnalysis

cna = CommonNeighborAnalysis()
pictures = []
for system, color in ((void, cna), (bubble, None), (precipitate, cna)):
    back = system["positions.y"] > system.box.matrix[1, 1] / 2
    pictures.append(
        render(
            system,
            atoms=back,
            color=None if color is None else color.compute(system),
            view="front",
            legend=True,
            width=500,
            height=500,
        )
    )
write_png("images/particles.png", np.hstack(pictures))
```

![A void, a helium bubble and a copper precipitate in iron](images/particles.png)

*Three crystals of iron, cut through the middle. Left: a void with a radius of 12 Å.
Middle: the same void filled with helium. Right: a particle of fcc copper (blue) in bcc iron
(amber). The atoms at the wall of the void and at the interface (white) are in neither
crystal.*

A faceted void or particle needs one mask for each facet, such as
`(x @ facets.T < 15).all(axis=1)` for positions `x` relative to the center and unit normals
`facets`, (M, 3).

## Parameters

`insert_dislocation_loop(system, burgers, normal, radius=None, *, sides=None, edge=None,
corners=None, center=None, poisson=1/3)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal |
| `burgers` | (3,) float64 | | Å | the Burgers vector. The crystal on the side that `normal` points to moves by it against the other side |
| `normal` | (3,) float64 | | | the normal of the plane of the loop, of any length |
| `radius` | float64 | | Å | the radius of the circle, or the distance from the center of a polygon to its corners |
| `sides` | int32 | `None` | | the number of sides of a regular polygon; a circle by default |
| `edge` | (3,) float64 | `None` | | the direction of one side; needed with `sides` |
| `corners` | (M, 3) float64 | `None` | Å | the corners of any flat polygon, in order, in place of `radius` and `center` |
| `center` | (3,) float64 | the middle of the box | Å | the center of the loop |
| `poisson` | float64 | 1/3 | | Poisson's ratio |

The sign of `burgers` along `normal` decides the character of the loop. If it is positive,
the loop opens the crystal and atoms are inserted (interstitial loop). If it is negative,
atoms are removed (vacancy loop). If `burgers` lies in the plane, the number of atoms stays
the same (glide loop).

`insert_stacking_fault_tetrahedron(system, size, *, normal=None, center=None, poisson=1/3)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | an fcc crystal in any orientation, perfect around the center |
| `size` | int32 | | | the number of atoms along each side of the triangle of vacancies, at least 2; `size * (size + 1) / 2` atoms are removed |
| `normal` | (3,) float64 | the ⟨111⟩ direction closest to z | | the direction from the base to the apex, a ⟨111⟩ direction of the crystal |
| `center` | (3,) float64 | the middle of the box | Å | the center of the tetrahedron, moved to the closest place that the lattice allows |
| `poisson` | float64 | 1/3 | | Poisson's ratio |

`insert_particle(system, particle, center=None, *, min_distance=2.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal around the particle |
| `particle` | `System` | | | the atoms of the particle, in one piece and in the orientation you want; its box is not used |
| `center` | (3,) float64 | the middle of the box | Å | where the mean position of the particle goes |
| `min_distance` | float64 | 2 | Å | atoms of `system` closer than this to an atom of the particle are removed |

## Results

Each function returns a new [`System`](../system.md) in the same box.

- **Loop.** The atoms keep their order, and inserted atoms follow at the end. An inserted
  atom is a copy of an atom next to the loop, with its element and other columns and a new
  `id`. The number of inserted or removed atoms is the number of lattice sites inside the
  outline, about $A\,|\mathbf b \cdot \mathbf n| / \Omega$ for a loop of area $A$ and a volume
  $\Omega$ per atom. The plane of the loop moves to the middle of the closest wide gap
  between planes of atoms.
- **Tetrahedron.** The remaining atoms keep their order. The edges are about
  `size` nearest-neighbor distances long.
- **Particle.** The remaining atoms of `system` come first, then those of the particle,
  joined as by [`combine`](combine.md). Neither crystal is displaced. All atoms of `system`
  inside the surface of the particle are removed, also where the particle has room for them
  between its own atoms, as diamond has.

Elasticity fails at the line itself, where it can leave atoms very close to each other.
There, MDAPY pushes atoms apart to at least 0.8 of the nearest-neighbor distance.

One million atoms take about one second on a laptop.

## Errors

The functions raise `InvalidParameter` when

- the defect is larger than the periodic box, so that it would meet its own image;
- the Burgers vector puts atoms of this crystal on each other, for example because of a
  wrong sign, unit or orientation;
- the loop contains no atom to insert or remove, or there is no crystal at its center;
- you give both `corners` and a radius or a center, or `sides` without `edge`;
- `edge` or `corners` do not lie in the plane of the loop;
- the crystal at the center of a tetrahedron is not fcc, or the tetrahedron reaches beyond
  the crystal;
- the particle is empty, or a number is out of range.

## Definition

**Elastic field.** The displacement of a closed loop in an infinite isotropic crystal is
the formula of Burgers. For a polygon it has a closed form, a sum over the corners
$\mathbf x_k$ ([Barnett 1985](../../reference/references.md#barnett1985);
[Barnett and Balluffi 2007](../../reference/references.md#barnett2007)):

$$
\mathbf u = \frac{\mathbf b\,\omega}{4\pi} + \frac{1}{8\pi(1-\nu)} \sum_k \left[
(1-2\nu)\,(\mathbf b \times \mathbf t_k) \ln\frac{R_k + R_{k+1} + L_k}{R_k + R_{k+1} - L_k}
- \frac{\mathbf b \cdot (\boldsymbol\lambda_k \times \boldsymbol\lambda_{k+1})}
{1 + \boldsymbol\lambda_k \cdot \boldsymbol\lambda_{k+1}}
(\boldsymbol\lambda_k + \boldsymbol\lambda_{k+1}) \right]
$$

Here $R_k$ and $\boldsymbol\lambda_k$ are the distance and the direction from the atom to
corner $k$. $\mathbf t_k$ and $L_k$ are the direction and the length of the side from corner
$k$ to the next, and the corners run counterclockwise about the normal. $\omega$ is the
solid angle of the polygon seen from the atom, positive on the side that the normal points
to ([Van Oosterom and Strackee 1983](../../reference/references.md#vanoosterom1983)).
$\nu$ is Poisson's ratio. Across the loop, $\omega$ jumps by $4\pi$ and $\mathbf u$ by
$\mathbf b$. A circle is a polygon of 64 sides with the area of the circle.

**Periodic boxes.** The fields of the periodic images are added, up to at least twice the
longest period of the box in each periodic direction. An image more than four loop radii
away counts as an infinitesimal loop. The sum is periodic only up to a linear term, which is
measured between opposite faces of the box and subtracted. The box therefore stays as it is,
and the crystal has the mean elastic strain

$$
\bar\varepsilon_{ij} = -\frac{A}{2V}\,(b_i n_j + b_j n_i) ,
$$

where $V$ is the volume of the box. Relaxing the box removes it. Without periodic
boundaries, the field is that of an infinite crystal, without image forces of the surfaces.

**Sign of the Burgers vector.** The dislocation analysis finds `burgers` for a line that
runs counterclockwise about `normal`, and the opposite vector for a line that runs clockwise.

**Tetrahedron.** [Silcox and Hirsch (1959)](../../reference/references.md#silcox1959)
explained the tetrahedron by a Frank loop of vacancies on a triangle whose partial
dislocations glide up the other three {111} planes. MDAPY adds the fields of the four
faces: a loop 1/3⟨111⟩ on the base and a loop 1/6⟨112⟩ on each other face. Where two faces
meet, their Burgers vectors leave the stair-rod 1/6⟨110⟩.

## See also

- [Point defects, stacking faults and surfaces](defects.md) and [dislocations](dislocations.md)
  for the other defects of crystals.
- [Diffraction contrast](../../analysis/diffraction-contrast.md) shows how loops look in an
  electron microscope.
- [Cluster dynamics](../../simulation/cluster-dynamics.md) computes how many loops and voids
  grow during irradiation.
- atomsk [`-dislocation loop`](https://atomsk.univ-lille.fr/doc/en/option_disloc.html) gives
  the same displacements for a square glide loop, to rounding.

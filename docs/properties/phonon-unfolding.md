# Unfolded phonons

In an alloy or a crystal with a defect, no small cell repeats. To compute its phonons, you
need a large cell, and the many modes of this cell say little when you plot them along a
path of its own small Brillouin zone. `unfold` maps the modes back onto a path through the
Brillouin zone of the ideal small cell. You can then compare them with the phonons of a
perfect crystal, and see how much the disorder broadens or splits each branch.

At each wave vector of this path, `unfold` returns every mode of the large cell with its
spectral weight. The weight is the part of the mode that has the translational symmetry of
the small cell at this wave vector. `unfold` is a method of the `Phonons` that
[`phonons`](phonons.md) and [`ForceConstants.phonons`](force-constants.md) return. This
example computes the phonons of a random solid solution of copper and gold:

```python
from mdapy.build import build_crystal, random_alloy
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize
from mdapy.visualization import plot

potential = EAM.zhou(["Cu", "Au"])
crystal = build_crystal("fcc", 3.75, elements="Cu", repeat=(3, 3, 3))  # 108 atoms
mixed = random_alloy(crystal, {"Cu": 0.75, "Au": 0.25}, seed=1)
alloy = minimize(mixed, potential, cell="isotropic", max_stress=1e-3).system

a = alloy.box.matrix[0, 0] / 3  # Å, the lattice constant of the alloy
primitive = primitive_cell(build_crystal("fcc", a, elements="Cu"))  # one site
unfolded = phonons(alloy, potential).unfold(primitive, "fcc")

with plot.style():
    fig, ax = plot.figure("single")
    plot.unfolded_phonons(unfolded, ax=ax, vmax=2.0)
    plot.save(fig, "images/unfolded-phonons", formats=("png",))
```

![Unfolded phonons of a random alloy of copper and gold](images/unfolded-phonons.png)

*The spectral function of a random alloy of 108 atoms, three quarters copper and one quarter
gold, along the path of the fcc primitive cell. Near Γ, the alloy has the three sharp
branches of an fcc crystal. At shorter wavelengths, the atoms of different mass and size
scatter the waves. The transverse branches then spread over more than 1 THz, and between K
and Γ the lowest one nearly disappears.*

An alloy has no symmetry, so `phonons` displaces every atom along three axes, which takes six
force calculations per atom. If the box is thinner than twice the cutoff of the calculator,
as here, `phonons` also repeats it. With DFT, where each calculation is long, take a box that
is thick enough and pass `supercell=1`.

## Parameters

`unfold(primitive, path, *, points=51)`

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `primitive` | `System` | | the small cell of the ideal crystal. The box vectors of the large cell must be integer combinations of its lattice vectors. Its atoms are the sites of the ideal crystal, and their elements do not matter |
| `path` | str or sections | | the path in the Brillouin zone of `primitive`, as for [`band_structure`](phonons.md#band-structures). With `"auto"`, the symmetry of `primitive` decides, and its elements then count |
| `points` | int32 | 51 | the number of wave vectors on each line of the path, including both ends |

**The sites.** In a relaxed alloy, the atoms are not exactly on the sites of the ideal
crystal. MDAPY shifts the ideal crystal as a whole to where the atoms are closest to it, and
assigns each atom to its nearest site. You therefore do not have to place `primitive` in any
particular way. Only its lattice must fit: relax the alloy with `cell="isotropic"`, or with a
fixed box, and take the lattice constant of `primitive` from the relaxed box.

**Defects.** Atoms may be displaced, replaced by others, or missing. Two atoms at one site,
as at an interstitial, are refused.

**Sheets.** The phonons of a [sheet](sheets.md) are unfolded onto a `primitive` that is a
sheet of the same height.

## Results

`unfold` returns an `UnfoldedPhonons`. In the table, P is the number of wave vectors, N the
number of atoms of the large cell, E the number of its elements and F the number of
frequencies.

| Attribute or method | Type | Meaning |
|---|---|---|
| `q` | (P, 3) float64 | the wave vectors, in units of the reciprocal lattice vectors of `primitive` |
| `distances` | (P,) float64 | their distance along the path in 1/Å |
| `frequencies` | (P, 3N) float64 | the frequencies of the large cell in THz, ascending at each wave vector. Imaginary frequencies appear as negative numbers |
| `weights` | (P, 3N) float64 | the spectral weight of each mode, from 0 to 1 |
| `projected` | (P, 3N, E) float64 | the part of each weight that belongs to each element |
| `elements` | tuple of str | the elements of `projected` |
| `labels` | tuple of (float64, str) | the distance and label of each special point |
| `spectral(frequencies, sigma=0.1, *, element=None)` | (P, F) float64 | the spectral function per THz: the weights of the modes, each broadened by a Gaussian of width `sigma` in THz. With `element`, only the part of this element |

**What the weights mean.** In a perfect crystal, a mode has the weight 1 at one of the wave
vectors that fold onto its own, and 0 at the others. Disorder mixes the modes of different
wave vectors, so the weights spread. Over all wave vectors that fold onto one, the weights
of a mode still add up to 1. At one wave vector, the weights of all modes add up to three
times the number of atoms of `primitive`, or less if atoms are missing. The integral of the
spectral function over the frequency is therefore the same for the alloy and for the perfect
crystal. Modes of the same frequency share their weights equally.

**The size of the cell.** The large cell has a finite number of modes, and a small cell gives
a few separate lines instead of a smooth peak. `sigma` smooths them, but a width read from
the figure is then at least `sigma`. For a quantitative result, compute several random
alloys and average their `spectral` functions.

**Elements.** `projected` tells which element moves in a branch:

```python
with plot.style():
    fig, axes = plot.figure("double", ncols=2, sharey=True)
    for ax, element in zip(axes, unfolded.elements):
        plot.unfolded_phonons(unfolded, ax=ax, element=element, vmax=2.0)
        ax.set_title(element)
    plot.save(fig, "images/unfolded-elements", formats=("png",))
```

![The parts of copper and gold in the spectral function](images/unfolded-elements.png)

*The parts of copper and gold in the spectral function above. At the highest frequencies, the
light copper atoms move almost alone. The heavy gold atoms take part mainly in the long
waves near Γ and in the transverse modes below 4 THz.*

The parts of all elements add up to the whole. A part can be slightly negative, when an
element moves against the wave that all atoms form together. In the figure it then has the
color of zero.

**Plotting.** `plot.unfolded_phonons(unfolded, *, ax=None, frequencies=None, sigma=0.1,
element=None, vmax=None, cmap="viridis")` draws the spectral function as a map. `frequencies`
are the frequencies of the map in THz, and `vmax` is the value of the last color, by default
the largest value. This is that of the long waves at Γ, so a smaller `vmax` shows the other
parts better.

## Errors

`unfold` raises `InvalidParameter` when:

- the box is not a supercell of `primitive`, or `primitive` has no atoms;
- two atoms belong to the same site;
- [`band_structure`](phonons.md#band-structures) would refuse `path`, or `points` is below 2;
- only one of the large cell and `primitive` is a sheet.

`spectral` raises it when `sigma` is not positive or `element` is not one of `elements`.

## Definition

Let $\mathbf e_j$ be the polarization vector of atom $j$ in a mode of the large cell, and
$\mathbf q$ a wave vector of the small cell that folds onto the wave vector of the mode. The
displacement of atom $j$ at $\mathbf r_j$, times the square root of its mass, is
$\mathbf e_j e^{i\mathbf q\cdot\mathbf r_j}$, as described for
[`phonons`](phonons.md#definition). The atom belongs to the site $s$ of the small cell, in
the cell at the lattice vector $\mathbf l_j$. The spectral weight of the mode at $\mathbf q$
is

$$
w(\mathbf q) = \frac{1}{N_c} \sum_s \Big|\sum_{j \in s}
\mathbf e_j\, e^{i\mathbf q\cdot(\mathbf r_j - \mathbf l_j)}\Big|^2 ,
$$

where $N_c$ is the number of small cells in the large one. The inner sum runs over the atoms
$j$ on the copies of site $s$. It is the projection of the displacements onto the waves that
a translation $\mathbf l$ of the small cell multiplies by $e^{i\mathbf q\cdot\mathbf l}$
([Allen et al. 2013](../reference/references.md#allen2013)). The translations
act on the sites, so the distance of an atom from its site does not change the wave it
belongs to.

The part of element $X$ is

$$
w_X(\mathbf q) = \frac{1}{N_c} \sum_s \mathrm{Re}\Big[
\mathbf A_s^* \cdot \sum_{j \in s,\, j \in X}
\mathbf e_j\, e^{i\mathbf q\cdot(\mathbf r_j - \mathbf l_j)}\Big],
$$

where $\mathbf A_s$ is the inner sum above over all atoms. It contains the products of element
$X$ with itself and, for each other element, half of the products of the two. [Ikeda et al.
(2017)](../reference/references.md#ikeda2017) give the products of each pair of elements.

The spectral function is
$A(\mathbf q, \nu) = \sum_n w_n(\mathbf q)\, \delta(\nu - \nu_n)$ over the modes $n$ of
frequency $\nu_n$, where each delta function is replaced by a Gaussian of width `sigma`.

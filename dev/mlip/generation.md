# Generated structures

A model can only be trusted near the structures it was trained on. `generate_structures`
makes a set that covers many different surroundings of the atoms, compressed and expanded,
ordered and disordered, inside a solid and at its surface. It needs neither a model nor a
calculation.

The function starts from small periodic cells of random shape, size and composition. Some of
them are slabs or clusters in vacuum. It then moves the atoms, the box and the elements of
one structure after the other, and keeps a change when it raises the entropy of the set,
which measures how varied the set is.

These structures complement structures near equilibrium, such as [perturbed
crystals](perturbation.md), and do not replace them. If you already have a training set,
pass it as `reference`, and the new structures fill its gaps.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.io import write
from mdapy.mlip import QUESTS, generate_structures, information_gain, perturb
from mdapy.visualization import plot

# aluminum, 16.6 Å³ per atom in its crystal, from half to twice that:
# 300 structures here, 1000 by default
result = generate_structures("Al", 300, volume=(8.3, 33.2), seed=0)
write("generated.xyz", result.structures)

# the same random cells, not moved
cells = generate_structures("Al", 300, volume=(8.3, 33.2), steps=0, seed=0)

# shaken crystals that neither set was made from
quests = QUESTS()
fcc = build_crystal("fcc", 4.05, elements="Al", repeat=(3, 3, 3))
bcc = build_crystal("bcc", 3.24, elements="Al", repeat=(3, 3, 3))
squeezed = fcc.with_box(fcc.box.matrix * 0.8, scale_positions=True)
crystals = [fcc, bcc, squeezed]
test = np.concatenate(
    [
        quests.descriptors(f)
        for c in crystals
        for f in perturb(c, 2, displacement=0.1, seed=1)
    ]
)

with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    # from the tenth structure on, against the atoms on a scale of doublings
    left.plot(result.atoms[9:], result.entropy[9:])
    left.set_xscale("log", base=2)
    left.set_xticks([128, 256, 512, 1024, 2048], ["128", "256", "512", "1024", "2048"])
    left.set_ylabel("Entropy of the set (nats)")
    for name, made in (("generated", result), ("random cells", cells)):
        atoms, gain = [], []
        for n in range(10, len(made.structures) + 1, 5):
            x = np.concatenate([quests.descriptors(f) for f in made.structures[:n]])
            atoms.append(len(x))
            gain.append(np.median(information_gain(test, x)))
        right.plot(atoms, gain, label=name)
    right.axhline(0, color="0.6", lw=0.8)
    right.set_ylabel("Information gain of the crystals (nats)")
    right.legend()
    for ax in (left, right):
        ax.set_xlabel("Atoms in the set")
    plot.save(fig, "images/generation", formats=("png",))
```

![The entropy of the generated set, and its coverage of shaken crystals against random cells](images/generation.png)

*Left: entropy of the set as each structure joins it. It grows by about one and a half nats
each time the set doubles. Right: median [information gain](coverage.md) of the atoms of
shaken fcc, bcc and compressed fcc aluminum, measured against each set. The lower it is,
the better the set covers these crystals.*

The sets contain cells of 2 to 32 atoms, and a fifth of the random cells are slabs or
clusters. No structure was made from a crystal. The first structures go to the edges of the
allowed volumes and shapes. After that, the generated set covers the crystals better than
the random cells do. Its information gain is still above zero, so the crystals are not
covered completely. Add shaken crystals to such a set if your model must describe them.

## How many structures

The entropy rises fast with the first structures. Later it grows by about the same amount
each time the set doubles, or a little less. Each structure therefore adds less than the one
before, but in practice the entropy shows no clear point at which to stop.
`generate_structures` therefore stops after `count` structures. The default is 1000 for each
element, which is about 7000 atoms for aluminum. Take this as a start, and use the
following to decide whether you need more or fewer:

- **The entropy** in the result, plotted against the number of atoms on a logarithmic scale,
  shows what the last doubling of the set added. Another doubling would add about as much or
  a little less, at the cost of twice the calculations.
- **The [information gain](coverage.md)** of the structures that your model must describe,
  measured against the set, tells you whether the set covers them. The right panel above
  shows this.
- **More structures:** `result.extend(500)` adds 500 structures without making the first
  ones again. The result is the same as that of a larger `count` with the same `seed`.
- **Fewer structures:** if the set is too large to compute, choose a part of it by [farthest
  point sampling](selection.md).

## Parameters

`generate_structures(elements, count=None, *, volume, atoms=(2, 32), vacuum=0.2, closest=0.75, per="atom", steps=10, reference=None, calculator=None, max_energy=None, seed=None, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `elements` | str or sequence of str | | | the elements. With several, each structure has a random composition |
| `count` | int32 | 1000 per element | | the number of structures to make. With the same `seed`, a larger count makes the same first structures and then more |
| `volume` | tuple of float64 | | Å³ | the smallest and the largest volume per atom, for example half and twice the volume in the crystal. The vacuum of slabs and clusters does not count |
| `atoms` | tuple of int32 | (2, 32) | | the smallest and the largest number of atoms in a structure. The random cells are drawn equally often from each doubling of the number, such as 2 to 4 and 4 to 8, but more of the small ones are kept |
| `vacuum` | float64 | 0.2 | | the fraction of the random cells that are slabs or clusters, half of each. A slab has vacuum along its third edge, a cluster along all three. With 0 all cells are filled |
| `closest` | float64 | 0.75 | | the shortest distance of two atoms, as a fraction of the sum of their covalent radii ([Cordero et al. 2008](../reference/references.md#cordero2008)) |
| `per` | str | `"atom"` | | what counts as a point of the set: the descriptor of each atom (`"atom"`), or the mean of the descriptors in each structure (`"structure"`) |
| `steps` | int32 | 10 | | the number of moves to try on each structure, per atom. With 0 the random cells are not moved, and those that raise the entropy are kept |
| `reference` | sequence of `System` | `None` | | an existing training set of these elements, which the new structures complement. Its atoms count in the entropy from the start |
| `calculator` | calculator | `None` | | computes the energies for `max_energy` |
| `max_energy` | float64 | `None` | eV/atom | the highest energy per atom that a structure may have. Needs `calculator` |
| `seed` | int64 or `numpy.random.Generator` | `None` | | seed of the random numbers |

**When to set `max_energy`.** The moves push the structures toward the edges of what is
allowed, because the entropy rises there. Some structures may then be so extreme that DFT
does not converge, or that a model need not learn them. An upper bound a few eV per atom
above the crystal keeps them out.

## Results

`generate_structures` returns a `GeneratedStructures`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `structures` | tuple of `System` | | the structures, in the order in which they were kept |
| `atoms` | (S,) int64 | | the number of atoms in the first 1, 2, ... S structures together |
| `entropy` | (S,) float64 | nats | the entropy of the first 1, 2, ... S structures together, including the `reference` if you passed one |

| Method | Meaning |
|---|---|
| `extend(count, *, progress=None, cancel=None)` | makes `count` more structures, starting where the generation ended, and returns all of them in a new `GeneratedStructures` |

Each structure is a periodic cell with an `element` column, without energies or forces, and
its atoms are wrapped into the box. The `config_type` in its `info` is `"bulk"`, `"slab"` or
`"cluster"`, so you can group them. The first n structures are a good set of their own, so
you get sets of several sizes from one generation.

The result has fewer than `count` structures if 1000 candidates in a row do not raise the
entropy or have too high an energy. The generation then ends early.

## How it works

**Random cells.** Each structure starts as a cell with a random number of atoms, a random
volume and a random shape. The number is drawn so that small cells are frequent and large
ones rare, and the volume per atom on a logarithmic scale. With several elements, a
composition is drawn uniformly from all compositions, and the element of each atom from this
composition. The atoms are placed at random, with no two closer than `closest` times the sum
of their covalent radii, also across the periodic boundaries. In cells too dense for this,
they are placed on a grid and shifted a little at random.

**Slabs and clusters.** For a slab, the box is first stretched along its third edge and
narrowed along the others at the same volume, until it is at least as thick as the reach of
the descriptor. The atoms of its surfaces then have others beneath them. This reach is 2.4
times twice the largest covalent radius, which is 5.8 Å for aluminum. After the atoms are
placed, the box is widened to add the vacuum. The gap between the atoms and their periodic
images grows by 10 Å, or by the reach of the descriptor if that is longer. The atoms stay
within the box in which they were placed.

**Moves.** MDAPY tries `steps` moves per atom on each structure:

- Two moves in ten strain the box and the atoms in it. The strain is symmetric, and its
  components are random with a standard deviation of 0.03. The volume per atom must stay
  within `volume`, no two opposite faces of the box may come closer than a quarter of its
  longest edge, and a slab must stay as thick as the reach. The vacuum keeps its width.
- With several elements, one move in ten swaps the elements of two atoms.
- All other moves displace one atom by a Gaussian with a standard deviation of 0.3 times the
  mean covalent radius of the elements, along x, y and z. In a slab or a cluster, the atom
  must not leave for the vacuum.

A move is accepted when it raises the entropy of the set together with this structure, keeps
the atoms apart and does not exceed `max_energy`. The structure joins the set when it raises
the entropy.

**Entropy.** The points of the set are the descriptors of its atoms, or their mean in each
structure with `per="structure"`. Each value is divided by its standard deviation over 20
random cells. The entropy is that of a Gaussian distribution with the covariance of these
points: half the logarithm of the determinant of the covariance, after adding 0.001 to its
diagonal.

**Descriptor.** It depends on the distance to each neighbor divided by the sum of the two
covalent radii, s = r / (R<sub>i</sub> + R<sub>j</sub>), and has three parts:

- eight sums over the neighbors of the radial functions of NEP, f<sub>k</sub>(s) =
  [T<sub>k</sub>(2(s/s<sub>c</sub> − 1)² − 1) + 1] f<sub>c</sub>(s) / 2 with k < 8.
  T<sub>k</sub> are the Chebyshev polynomials, and f<sub>c</sub>(s) = [1 + cos(π s /
  s<sub>c</sub>)] / 2 falls to zero at s<sub>c</sub> = 2.4;
- sixteen sums over all neighbors j and k, also with j = k, of f<sub>n</sub>(s<sub>j</sub>)
  f<sub>n</sub>(s<sub>k</sub>) P<sub>l</sub>(cos θ<sub>jk</sub>) with n < 4 and 1 ≤ l ≤ 4,
  where P<sub>l</sub> are the Legendre polynomials and s<sub>c</sub> = 1.7;
- with several elements, the sums of the first two radial functions over the neighbors of
  each element.

This makes 24 values with one element, and 24 + 2 per element with several.

## Errors

`generate_structures` raises `InvalidParameter` when

- there is no element, an element is unknown, has no covalent radius or is named twice;
- `count` or `steps` is not an integer of 0 or more;
- `atoms` is not a pair of positive integers, or `volume` not a pair of positive numbers,
  the smaller first;
- `vacuum` is outside 0 to 1, `closest` is not above zero, or `per` is unknown;
- only one of `calculator` and `max_energy` is given;
- `reference` is not a sequence of systems, or contains other elements;
- `volume` is so small that the atoms cannot be placed apart in 200 cells in a row.

`generate_structures` raises `MissingProperty` when a frame of `reference` has no `element`
column. `extend` raises `InvalidParameter` when its `count` is not an integer of 0 or more,
or when the structures do not come from `generate_structures`.

!!! quote "Please cite"
    [Subramanyam and Perez (2025)](../reference/references.md#subramanyam2025) and
    [Bochkarev et al. (2026)](../reference/references.md#bochkarev2026), who proposed to
    raise the entropy of a Gaussian of the descriptors.

## See also

- [Coverage of descriptor space](coverage.md) computes the entropy and the information gain
  with the descriptor of QUESTS, with which you can compare sets.
- [Training sets from VASP](vasp.md) and [The DFT calculator](../dft/dft.md) compute the
  labels of the structures.

# Warren–Cowley parameters

The Warren–Cowley parameters measure the chemical short-range order of an alloy. They tell
whether the neighbors of an element contain more or less of another element than the alloy
as a whole. A parameter is 0 in a random alloy, negative when two elements prefer to be
neighbors and positive when they avoid each other.

In MDAPY it is the class `WarrenCowley`. It computes the parameters for the nearest
neighbors, or separately for each shell of neighbors:

```python
import numpy as np
from mdapy.analysis import WarrenCowley
from mdapy.build import build_crystal

# a CsCl-ordered CuZn crystal of 4 x 4 x 4 cubic cells
system = build_crystal("cscl", 2.95, elements=["Cu", "Zn"], repeat=(4, 4, 4))

order = WarrenCowley(num_neighbors=8).compute(system)
order["Cu", "Zn"]  # -1: every neighbor of Cu is Zn
order.alpha  # rows and columns by atomic number

# shells: the 8 nearest, then the 6 next; or between cutoffs
shells = WarrenCowley(num_neighbors=(8, 6)).compute(system)
shells["Cu", "Zn"]  # [-1, 1]: Zn around Cu, then Cu
shells["Cu", "Zn", 1]  # 1.0, the second shell only
shells.alpha.shape  # (2, 2, 2): shell, row, column
same = WarrenCowley(cutoff=(2.7, 3.3)).compute(system)
```

The next example compares the ordered crystal with the same atoms after their elements are
shuffled, for the first four shells of the bcc lattice:

```python
from mdapy.visualization import plot, render

render(
    system, "images/warren-cowley-b2.png", radius=0.8, view=[1, 0.5, 0.35], legend=True
)

rng = np.random.default_rng(1)
shuffled = system.with_columns(element=rng.permutation(system["element"]))
shells = (8, 6, 12, 24)
ordered = WarrenCowley(num_neighbors=shells).compute(system)
random = WarrenCowley(num_neighbors=shells).compute(shuffled)

with plot.style():
    fig, ax = plot.figure("single")
    k = np.arange(1, 5)
    ax.plot(k, ordered["Cu", "Zn"], "o-", label="CsCl order")
    ax.plot(k, random["Cu", "Zn"], "s-", label="shuffled")
    ax.axhline(0, color="0.5", linewidth=0.8)
    ax.set_xticks(k)
    ax.set_xlabel("Shell")
    ax.set_ylabel("Warren–Cowley α of Zn around Cu")
    ax.legend()
    plot.save(fig, "images/warren-cowley", formats=("png",))
```

![CsCl-ordered CuZn](images/warren-cowley-b2.png){ width="49%" }
![Warren–Cowley parameters by shell](images/warren-cowley.png){ width="49%" }

*Left: CuZn with CsCl order, Cu in orange and Zn in gray-violet. Right: the parameter of
Zn around Cu in each shell. In the ordered crystal it is −1 for a shell that contains only
Zn and 1 for a shell that contains only Cu. With shuffled elements it stays near 0, here
within about 0.1.*

`plot.warren_cowley` draws the parameters of all pairs in one shell as a matrix with their
values:

```python
from mdapy.build import random_alloy

ordered = build_crystal("l1_2", 3.75, elements=["Cu", "Au"], repeat=(6, 6, 6))
sites = build_crystal("fcc", 3.6, repeat=(12, 12, 12))
alloy = random_alloy(sites, {"Co": 1, "Cr": 1, "Fe": 1, "Ni": 1}, seed=1)

with plot.style():
    fig, (left, right) = plot.figure("double", 62, ncols=2)
    plot.warren_cowley(WarrenCowley(num_neighbors=12).compute(ordered), ax=left)
    plot.warren_cowley(WarrenCowley(num_neighbors=12).compute(alloy), ax=right)
    plot.save(fig, "images/warren-cowley-matrix", formats=("png",))
```

![Warren–Cowley parameters as matrices](images/warren-cowley-matrix.png)

*Left: Cu<sub>3</sub>Au with L1<sub>2</sub> order. The nearest neighbors of Au are all Cu,
so the parameter of Au–Au is 1. Right: a random CoCrFeNi alloy, in which the parameters of
all pairs are near 0.*

If the result has several shells, choose the one to draw with `shell`, as shown on the
page on [plots](visualization/plots.md).

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff` | float64 or sequence of float64 | `None` | Å | the neighbors are the atoms closer than this; a sequence of increasing cutoffs makes shells, each from the previous cutoff to its own |
| `num_neighbors` | int32 or sequence of int32 | `None` | | instead of `cutoff`, the number of nearest neighbors; a sequence gives the number of neighbors in each shell, such as (12, 6, 24) in fcc |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). The system needs an `element` column. If you pass a
neighbor list, its cutoff must be at least the largest `cutoff`, or it must contain the
nearest neighbors of every atom in all shells.

## Results

`compute` returns a `WarrenCowleyResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `elements` | tuple of str | the elements, by atomic number |
| `alpha` | (n, n) float64 | $\alpha_{ab}$ in row $a$ and column $b$, with $n$ the number of elements; NaN in the row of an element whose atoms have no neighbors; (shells, n, n) when you asked for shells |
| `result[a, b]` | float64 | the parameter of one pair of elements; an array over the shells when you asked for shells |
| `result[a, b, shell]` | float64 | with shells, the parameter of one shell, numbered from 0 |

## Errors

The constructor raises `InvalidParameter`

- when you give neither `cutoff` nor `num_neighbors`, or both;
- when a cutoff is not positive, or the cutoffs do not increase;
- when a number of neighbors is not an integer or is smaller than 1.

`compute` raises `InvalidParameter` when the neighbor list does not fit, and
`MissingProperty` when the system has no `element` column. `result[a, b]` raises
`InvalidParameter` when the system does not contain one of the elements.
`result[a, b, shell]` raises it when the result has no shells.

## Definition

The parameter of the elements $a$ and $b$ is

$$
\alpha_{ab} = 1 - \frac{p(b \mid a)}{x_b},
$$

Here $p(b \mid a)$ is the fraction of atoms of element $b$ among the neighbors of all
atoms of element $a$, and $x_b$ is the fraction of $b$ in the system. For a shell, only
the neighbors in this shell count.

In the CsCl structure with 8 neighbors, $\alpha_{ab}$ is −1 between unlike elements and 1
between like elements.

!!! quote "Please cite"
    [Cowley (1950)](../reference/references.md#cowley1950).

## See also

- [Sublattice order](sublattice-order.md) measures the long-range order of a bcc alloy.

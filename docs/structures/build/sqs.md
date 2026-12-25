# Special quasirandom structures

In a small cell, a random alloy is never really random: by chance some pairs of elements
are more frequent than others. `sqs_alloy` looks for an arrangement in which the pairs in
the nearest shells of neighbors are as frequent as in an infinite random alloy. Such a
special quasirandom structure (SQS) is a good stand-in for a random alloy when you can
afford only a small cell, for example in DFT.

```python
from mdapy.build import build_crystal, sqs_alloy

sites = build_crystal("fcc", 3.6, repeat=(4, 4, 4))
binary = {"Cu": 1, "Ni": 1}
quinary = {"Co": 1, "Cr": 1, "Fe": 1, "Mn": 1, "Ni": 1}
cuni = sqs_alloy(sites, binary, shells=3, seed=1)
cantor = sqs_alloy(sites, quinary, seed=1)
```

```python
import numpy as np
from mdapy.visualization import render, write_png

left = render(cuni, width=600, height=600, legend=True)
right = render(cantor, width=600, height=600, legend=True)
write_png("images/sqs.png", np.hstack([left, right]))
```

![Special quasi-random structures](images/sqs.png)

*Left: equiatomic CuNi with 256 atoms. The pair correlations in its first three shells are
as close to those of the random alloy as the cell allows. Right: the Cantor alloy on the
same sites.*

The next example checks the result. It computes the [Warren–Cowley
parameters](../../analysis/warren-cowley.md) of every pair of elements, shell by shell,
and compares them with those of a random alloy of the same composition:

```python
from mdapy.analysis import WarrenCowley
from mdapy.build import random_alloy
from mdapy.visualization import plot

order = WarrenCowley(num_neighbors=(12, 6, 24, 12, 24))  # five shells of fcc
shell = np.arange(1, 6)
with plot.style():
    fig, axes = plot.figure("double", 62, ncols=2)
    for ax, sqs, fractions in zip(axes, (cuni, cantor), (binary, quinary)):
        random = random_alloy(sites, fractions, seed=1)
        for k, (system, name) in enumerate(((random, "random alloy"), (sqs, "SQS"))):
            alpha = order.compute(system).alpha
            pairs = np.triu_indices(alpha.shape[1])  # each pair of elements once
            values = alpha[:, pairs[0], pairs[1]]
            x = np.repeat(shell + 0.15 * (2 * k - 1), values.shape[1])
            ax.plot(
                x, values.ravel(), "o", color=("0.6", plot.COLORS[0])[k], label=name
            )
        ax.axvspan(0.5, 3.5, color="0.93", zorder=0, linewidth=0)
        ax.margins(y=0.15)  # room for the label of the shaded shells
        ax.text(
            2,
            0.98,
            "made random",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
        )
        ax.axhline(0, color="0.3", linewidth=0.5)
        ax.set_xticks(shell)
        ax.set_xlabel("shell of neighbors")
        ax.set_ylabel("Warren–Cowley α of each pair")
        ax.set_title("".join(fractions))
    axes[1].legend()
    plot.save(fig, "images/sqs-warren-cowley", formats=("png",))
```

![Warren–Cowley parameters of the random alloys and of the special quasirandom structures](images/sqs-warren-cowley.png)

*Each point is the Warren–Cowley parameter of one pair of elements in one shell. It is 0
in a random alloy of infinite size. In the three shells that `sqs_alloy` makes random, the
parameters are 0 for CuNi and within 0.03 for the Cantor alloy. In the random alloys of
256 atoms they reach 0.016 and 0.35. The fourth and fifth shells were not optimized, and
there the result is no better than chance.*

## Parameters

`sqs_alloy(system, fractions, *, shells=3, weights=None, steps=100000, temperature=1.0, seed=None, progress=None, cancel=None)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | `System` | | the sites of the atoms, which must be a perfect lattice, such as from [`build_crystal`](crystals.md) |
| `fractions` | dict of str to float64 | | the fraction of each element. The numbers of atoms are those of [`random_alloy`](alloys.md#results) |
| `shells` | int32 | 3 | how many shells of neighbors to make random, 1 to 10 |
| `weights` | sequence of float64 | all 1 | the weight of each shell in the [deviation](#definition) |
| `steps` | int64 | 100000 | the number of random pairs of atoms that are tried for a swap. Pairs of the same element count too, so a dilute alloy needs more steps |
| `temperature` | float64 | 1 | the starting temperature of the annealing, in units of the typical change of the deviation by a swap. With 0, a swap that increases the deviation is never accepted |
| `seed` | int64 or `numpy.random.Generator` | `None` | sets the starting alloy and the swaps |
| `progress`, `cancel` | | `None` | as for [every analysis](../../analysis/index.md#parameters) |

MDAPY finds the shells from the distances between the sites, the nearest first. This is
why the lattice must be perfect: in a relaxed or hot crystal, the distances within a shell
differ.

## Results

`sqs_alloy` returns the system with a new `element` column, in the best arrangement it
found. Masses and types follow the elements as in [`random_alloy`](alloys.md#results).

## Errors

`sqs_alloy` raises `InvalidParameter` when

- the system has no atoms;
- `shells` is not from 1 to 10;
- `weights` does not have one number per shell, or one of them is negative;
- `steps` is negative or not an integer, or `temperature` is negative;
- `fractions` is empty, or has an unknown element or a fraction that is not positive.

It raises `Cancelled` when it is cancelled.

## Definition

`sqs_alloy` minimizes the deviation from a random alloy

$$
D = \sum_s w_s \sum_{a,b} \left( \frac{N^{(s)}_{ab}}{P_s} - x_a x_b \right)^2
$$

where

- $N^{(s)}_{ab}$ is the number of ordered pairs in shell $s$ from an atom of element $a$
  to one of element $b$;
- $P_s$ is the number of all pairs in shell $s$;
- $x_a$ are the fractions of the elements;
- $w_s$ is the weight of shell $s$ (`weights`).

If all weights are positive, $D$ is zero exactly when the Warren–Cowley parameters
$\alpha^{(s)}_{ab} = 1 - N^{(s)}_{ab} / (x_a x_b P_s)$ of every shell are zero.

The search starts from a random alloy. In each step it picks two atoms at random and, if
they are of different elements, tries to swap them. A swap that changes $D$ by $\Delta D$
is accepted if it does not increase $D$, and
otherwise with the probability $e^{-\Delta D / T}$. The temperature $T$ starts at
`temperature` times the typical change of $D$ by a swap and falls linearly to zero over
the `steps`. The arrangement with the lowest $D$ is returned.

!!! quote "Please cite"
    [Zunger et al. (1990)](../../reference/references.md#zunger1990).

# Stillinger–Weber

The Stillinger–Weber potential was made for silicon and is used for other materials with
tetrahedral bonds too. It adds to the energy of the pairs a term for each angle between two
bonds. `StillingerWeber(path, elements=None)` reads a potential file of `pair_style sw` of
LAMMPS in metal units and computes the same results as LAMMPS:

```python
from pathlib import Path

from mdapy.calculators import StillingerWeber

# silicon of Stillinger and Weber (1985), as a line of a .sw file of LAMMPS:
# epsilon sigma a lambda gamma cos(theta0) A B p q tol
Path("Si.sw").write_text(
    "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0\n"
)
potential = StillingerWeber("Si.sw")
potential.elements, potential.cutoff
```

As an example, compare the energy of silicon in the diamond and in the simple cubic
structure for different volumes:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import plot

scale = np.linspace(0.85, 1.25, 41)
with plot.style():
    fig, ax = plot.figure("single")
    for structure, a, label in (
        ("diamond", 5.431, "diamond"),
        ("sc", 2.53, "simple cubic"),
    ):
        cell = build_crystal(structure, a, elements="Si")
        cells = [
            cell.with_box(cell.box.matrix * s, scale_positions=True) for s in scale
        ]
        energy = [potential.compute(c, ("energy",)).energy / len(c) for c in cells]
        volume = [c.box.volume / len(c) for c in cells]
        ax.plot(volume, energy, label=label)
    ax.set_xlabel("Volume (Å³/atom)")
    ax.set_ylabel("Energy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/stillinger-weber", formats=("png",))
```

![Energy of silicon in two crystals with the Stillinger–Weber potential](images/stillinger-weber.png)

*Energy per atom of silicon in the diamond and the simple cubic structure against the volume
per atom.*

The diamond structure is the more stable one, with an energy of −4.34 eV per atom at 20.0
Å³. The angular term favors its tetrahedral angles.

## The energy

The energy is a sum over the pairs and over the angles that each atom $i$ forms with two of
its neighbors:

$$
E = \sum_i \sum_{j > i} \phi_2(r_{ij}) + \sum_i \sum_{j \neq i} \sum_{k > j} \phi_3(r_{ij}, r_{ik}, \theta_{jik})
$$

$$
\phi_2(r) = A \varepsilon \left[ B \left( \frac{\sigma}{r} \right)^p - \left( \frac{\sigma}{r} \right)^q \right] e^{\sigma / (r - a \sigma)},
\qquad
\phi_3 = \lambda \varepsilon \left( \cos\theta_{jik} - \cos\theta_0 \right)^2
e^{\gamma \sigma / (r_{ij} - a \sigma)} e^{\gamma \sigma / (r_{ik} - a \sigma)}
$$

Both terms are zero beyond a σ.

## Parameters

| Parameter | Type | Meaning |
|---|---|---|
| `path` | str or path-like | a `.sw` file. It contains for each triplet of elements i, j, k the 11 numbers ε, σ, a, λ, γ, cos θ0, A, B, p, q and tol, on one or more lines |
| `elements` | sequence of str, or mapping | the elements to use, as the names after the file in `pair_coeff` of LAMMPS. The file must have an entry for every triplet of them. If the file has labels that are not elements, pass a mapping from the element of the atoms to the label. By default all elements of the file are used |
| `device` | str | `"cpu"` (the default) or `"cuda"` for the [GPU](../gpu.md) |
| `precision` | str or `None` | `"mixed"` (the default on the GPU) or `"double"`. The processor always computes in double precision |

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str | the potential file |
| `elements` | tuple of str | the elements of the potential |
| `cutoff` | float64 | the largest cutoff of a pair in Å: a σ, or less if tol is above zero |

**Which entry is used.** The pair i–j uses ε, σ, a, A, B, p, q and tol of the entry i j j.
The angle j–i–k uses λ and cos θ0 of the entry i j k, and for its two bonds γ, σ and a of
the entries i j j and i k k.

**The tolerance.** The tol of an entry shortens the cutoff of its pair, as in LAMMPS. It is
a number without a unit. The energy of a pair contains the factor
$e^{\sigma/(r - a\sigma)}$, which falls to zero toward the cutoff $a\sigma$. With a tol
above zero, the pair ends at the distance where this factor has fallen to tol, or
$e^{\gamma\sigma/(r - a\sigma)}$ if γ is below 1. The energy jumps to zero there. In silicon
with a tol of 0.01, this happens at 3.316 Å, where the energy is −0.138 eV. Values above
0.01 count as 0.01.

**Entries that disagree.** The angle j–i–k is in the file twice, in the entries i j k and i
k j, and so is the pair i–j, in i j j and j i i. If the two agree, the results are those of
LAMMPS. If they differ, as by 1e-8 in `CdTeZnSeHgS0.sw` of LAMMPS, LAMMPS uses one of them,
depending on the order of the neighbors or the numbering of the atoms. MDAPY uses the mean
of both, so its results do not depend on the order.

**Values of single atoms.** The energy and the virial of a pair are divided equally between
its two atoms, and those of an angle among its three atoms. The heat flux of
[Green–Kubo](../../properties/green-kubo.md) and [HNEMD](../../properties/hnemd.md) would be
wrong with these values. For it, MDAPY assigns the whole energy of an angle to its central
atom, and each atom has the virial that follows from the derivatives of the energies of the
other atoms with respect to its position ([Fan et al.
(2015)](../../reference/references.md#fan2015)). The totals are the same.

**Not available.** `StillingerWeber` does not support the `threebody off` keyword or the
styles `sw/mod` and `sw/angle/table` of LAMMPS.

## Errors

`StillingerWeber` raises `InvalidParameter` for:

- a file that cannot be read, that is in other units than metal, or whose values do not form
  entries of 14. For a missing file, the error is also a `FileNotFoundError`;
- an entry with a word instead of a number, a number that is not finite, or a negative
  parameter other than cos θ0;
- two entries for the same triplet, or a missing triplet of the elements that you use;
- an element that is not in the file or that you name twice;
- a label that is not an element, without a mapping.

`compute` raises `InvalidParameter` for an atom of an element that has no entries, and
`MissingProperty` when the system has no `element` column.

!!! quote "Please cite"
    [Stillinger and Weber (1985)](../../reference/references.md#stillinger1985), and the
    paper of the parameters.

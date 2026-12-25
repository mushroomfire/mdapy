# Pair potentials

In a pair potential the energy of two atoms depends only on their distance and their
elements. MDAPY has four of them, which you create from a few numbers instead of a file:
`LennardJones` and `Morse`, the [Uhlenbeck–Ford model](#the-uhlenbeckford-model) and the
[ZBL repulsion](#the-zbl-repulsion). They compute the same energies and forces as the pair
styles of LAMMPS.

```python
from mdapy.calculators import LennardJones, Morse

# argon and krypton, epsilon in eV and sigma in Å, their pair mixed
lj = LennardJones({"Ar": (0.0104, 3.40), "Kr": (0.0140, 3.65)}, 8.5)
# copper and nickel, D0 in eV, alpha in 1/Å and r0 in Å for every pair
morse = Morse(
    {
        "Cu": (0.3429, 1.3588, 2.866),
        "Ni": (0.4205, 1.4199, 2.780),
        ("Cu", "Ni"): (0.38, 1.39, 2.82),
    },
    7.0,
)
lj.elements, lj.cutoff
```

To see the two potentials, compute the energy of two atoms at different distances:

```python
import numpy as np
import mdapy
from mdapy.visualization import plot

distance = np.linspace(2.0, 8.0, 241)


def curve(potential, a, b):
    box = mdapy.Box(30.0, pbc=False)
    pairs = [
        mdapy.System([[0, 0, 0], [r, 0, 0]], box, elements=[a, b]) for r in distance
    ]
    return [potential.compute(pair, ("energy",)).energy for pair in pairs]


with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    for pair in (("Ar", "Ar"), ("Ar", "Kr"), ("Kr", "Kr")):
        left.plot(distance, 1000 * np.array(curve(lj, *pair)), label="–".join(pair))
    left.set(xlabel="Distance (Å)", ylabel="Energy (meV)", ylim=(-16, 10), xlim=(3, 8))
    left.legend()
    for pair in (("Cu", "Cu"), ("Cu", "Ni"), ("Ni", "Ni")):
        right.plot(distance, curve(morse, *pair), label="–".join(pair))
    right.set(xlabel="Distance (Å)", ylabel="Energy (eV)", ylim=(-0.5, 0.6))
    right.legend()
    plot.save(fig, "images/pair-potentials", formats=("png",))
```

![The energy of a pair of the Lennard-Jones and the Morse potential](images/pair-potentials.png)

*Energy of two atoms against their distance. Left: the Lennard-Jones potential of argon and
krypton. Right: the Morse potential of copper and nickel.*

Each curve has its minimum at the distance 2^(1/6) σ for Lennard-Jones and r0 for Morse,
with a depth of ε or D0. For Ar–Kr, σ and ε are the geometric means of the values of the two
elements.

## Lennard-Jones and Morse

`LennardJones(parameters, cutoff, *, mixing="geometric", shift=False)` corresponds to
`pair_style lj/cut` of LAMMPS, and `Morse(parameters, cutoff, *, shift=False)` to
`pair_style morse`. Below the cutoff of a pair the energies are

$$
E_{LJ}(r) = 4 \varepsilon \left[ \left( \frac{\sigma}{r} \right)^{12} -
\left( \frac{\sigma}{r} \right)^{6} \right], \qquad
E_{M}(r) = D_0 \left[ e^{-2 \alpha (r - r_0)} - 2 e^{-\alpha (r - r_0)} \right],
$$

and beyond it they are zero.

### Parameters

| Parameter | Type | Meaning |
|---|---|---|
| `parameters` | mapping, or sequence of float64 for `LennardJones` | the numbers of each pair: (ε, σ) or (ε, σ, cutoff) for `LennardJones`, (D0, α, r0) or (D0, α, r0, cutoff) for `Morse`. An element as the key means a pair of two atoms of this element, a tuple such as `("Cu", "Ni")` a pair of these two elements |
| `cutoff` | float64 | the cutoff in Å of the pairs that have none in `parameters` |
| `mixing` | str | for `LennardJones`, how the numbers of two different elements are mixed if you do not specify their pair, as `pair_modify mix` in LAMMPS: `"geometric"` (ε, σ and the cutoff), `"arithmetic"` (ε geometric, σ and the cutoff arithmetic, Lorentz–Berthelot) or `"sixthpower"` |
| `shift` | bool | subtract from each pair its energy at the cutoff, as `pair_modify shift yes`, so that the energy goes to zero there |
| `device` | str | `"cpu"` (the default) or `"cuda"` for the [GPU](../gpu.md) |
| `precision` | str or `None` | `"mixed"` (the default on the GPU) or `"double"`. The processor always computes in double precision |

If you need only one kind of atom, pass the numbers alone: `LennardJones((ε, σ), cutoff)`.
Every atom is then of this kind, whatever its element, and the system does not even need
elements.

The parameters of Morse cannot be mixed. As in LAMMPS, you must specify every pair of the
elements. If you specify a pair of an element with itself in both ways, by the element and
by a tuple, the numbers must be the same.

| Attribute | Type | Meaning |
|---|---|---|
| `elements` | tuple of str or `None` | the elements, in the order of the parameters; `None` if there is one kind of atom |
| `cutoffs` | (E, E) float64 | the cutoff of each pair of elements in Å |
| `cutoff` | float64 | the largest cutoff in Å |
| `epsilon`, `sigma` | (E, E) float64 | for `LennardJones`, the numbers of each pair after mixing |

The energy and the virial of each pair are divided equally between its two atoms. The
long-range corrections of LAMMPS (`pair_modify tail`) and its weights for bonded neighbors
(`special_bonds`) are not available.

## The Uhlenbeck–Ford model

The Uhlenbeck–Ford model is a soft repulsion with a short range. The free energy of a liquid
with this potential is known ([Paula Leite et al.
(2016)](../../reference/references.md#paulaleite2016)), and therefore it is the reference
from which MDAPY computes the [free energies](../../properties/free-energy.md#definition) of
other liquids. `UhlenbeckFord(parameters, cutoff, *, mixing="geometric", shift=False)`
corresponds to `pair_style ufm` of LAMMPS:

$$
E_{UF}(r) = -\varepsilon \ln\left(1 - e^{-r^2/\sigma^2}\right),
$$

with ε in eV and σ in Å. The parameters, the mixing and the shift work as for
`LennardJones`: pass (ε, σ) or (ε, σ, cutoff) for an element or a pair, or the numbers alone
for any atom.

```python
from mdapy.calculators import UhlenbeckFord

model = UhlenbeckFord((1.29, 1.5), 6.0)  # ε = 50 kT at 300 K, σ = 1.5 Å
```

## The ZBL repulsion

Two atoms that come much closer than in a solid, to a few tenths of an ångström, repel each
other mainly through their nuclei. This happens in the cascades of radiation damage, and
most potentials are not fitted for it. `ZBL(elements, inner, cutoff)` is the universal
repulsion of [Ziegler et al. (1985)](../../reference/references.md#ziegler1985) for this
case. You normally add it to another potential with an [`Overlay`](overlay.md), with a
`cutoff` below the distance of nearest neighbors in the crystal, so that the crystal does
not change.

It corresponds to `pair_style zbl` of LAMMPS:

$$
E_{ZBL}(r) = \frac{Z_i Z_j e^2}{4 \pi \varepsilon_0 r}\, \phi(r / a), \qquad
a = \frac{0.46850\ \text{Å}}{Z_i^{0.23} + Z_j^{0.23}},
$$

$$
\phi(x) = 0.18175\, e^{-3.19980 x} + 0.50986\, e^{-0.94229 x}
+ 0.28022\, e^{-0.40290 x} + 0.02817\, e^{-0.20162 x},
$$

where $Z_i$ and $Z_j$ are the atomic numbers of the elements. Between `inner` and `cutoff` a
polynomial in $r - r_\text{inner}$ is added, so that the energy and its first two
derivatives go to zero at the cutoff. For this, a constant is also subtracted from the
energy at all distances, as in LAMMPS. Below `inner` the forces are those of the formula,
and the energy is lower by this constant, which is 15.4 eV for two copper atoms with 1 and 2
Å.

```python
from mdapy.calculators import ZBL

zbl = ZBL(["Cu", "Ni"], 1.0, 2.0)  # switched off between 1 and 2 Å
```

| Parameter | Type | Unit | Meaning |
|---|---|---|---|
| `elements` | sequence of str | | the elements. Their atomic numbers are the charges of the nuclei |
| `inner` | float64 | Å | the distance at which the switching off begins |
| `cutoff` | float64 | Å | the distance beyond which the repulsion is zero, larger than `inner` |
| `device`, `precision` | str | | as for the other pair potentials |

It has the attributes `elements`, `inner`, `cutoffs` and `cutoff`.

## Errors

All four raise `InvalidParameter` for:

- something that is not an element;
- a cutoff that is not positive;
- an atom of an element that they have no numbers for, when you compute a system.

`LennardJones`, `Morse` and `UhlenbeckFord` also raise it for:

- `parameters` that are not a mapping with at least one entry, except the numbers alone for
  `LennardJones` and `UhlenbeckFord`;
- a wrong count of numbers, or numbers that are not finite;
- a negative ε or D0, or a σ, α or r0 that is not positive;
- a pair of elements without numbers, or a pair that is specified twice with different
  numbers;
- an unknown mixing rule.

`ZBL` also raises it when `elements` is not a sequence of different elements, or when
`inner` is not positive and smaller than the cutoff.

`compute` raises `MissingProperty` when the system has no `element` column, except with
numbers alone.

!!! quote "Please cite"
    [Jones (1924)](../../reference/references.md#jones1924),
    [Morse (1929)](../../reference/references.md#morse1929) or
    [Ziegler et al. (1985)](../../reference/references.md#ziegler1985), and the paper of the
    parameters.

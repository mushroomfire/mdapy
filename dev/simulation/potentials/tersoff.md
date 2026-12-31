# Tersoff

The Tersoff potential describes covalent materials such as silicon, carbon and their
compounds. The strength of a bond depends on its surroundings: the more other neighbors an
atom has, the weaker each of its bonds. `Tersoff(path, elements=None)` reads a potential
file of `pair_style tersoff` of LAMMPS in metal units and computes the same results as
LAMMPS:

```python
from pathlib import Path

from mdapy.calculators import Tersoff

# silicon of Tersoff (1989), as a line of a .tersoff file of LAMMPS:
# m gamma lambda3 c d cos(theta0) n beta lambda2 B R D lambda1 A
Path("Si.tersoff").write_text(
    "Si Si Si 3.0 1.0 0.0 1.0039e5 16.217 -0.59825 0.78734\n"
    "         1.1e-6 1.7322 471.18 2.85 0.15 2.4799 1830.8\n"
)
potential = Tersoff("Si.tersoff")
potential.elements, potential.cutoff
```

As an example, relax a silicon crystal and compute its phonons:

```python
from mdapy.build import build_crystal
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize
from mdapy.visualization import plot

crystal = minimize(
    build_crystal("diamond", 5.43, elements="Si"),
    potential,
    cell="full",
    max_stress=1e-4,
).system
bands = phonons(primitive_cell(crystal), potential).band_structure(
    "fcc", connected=True
)
with plot.style():
    fig, ax = plot.figure("single")
    plot.band_structure(bands, ax=ax)
    plot.save(fig, "images/tersoff", formats=("png",))
```

![Phonon dispersion of silicon with the Tersoff potential](images/tersoff.png)

*Phonon dispersion of silicon with the Tersoff potential.*

The crystal relaxes to a lattice parameter of 5.432 Å. The optical phonons reach 16 THz at
Γ, a little more than the measured 15.5 THz.

## The energy

The energy is a sum over the bonds:

$$
E = \frac{1}{2} \sum_i \sum_{j \neq i} f_C(r_{ij}) \left[ f_R(r_{ij}) + b_{ij} f_A(r_{ij}) \right],
\qquad
b_{ij} = \left( 1 + \beta^n \zeta_{ij}^n \right)^{-1/2n},
\qquad
\zeta_{ij} = \sum_{k \neq i, j} f_C(r_{ik}) g(\theta_{ijk}) e^{\lambda_3^m (r_{ij} - r_{ik})^m}.
$$

Each bond has a repulsion $f_R = A e^{-\lambda_1 r}$ and an attraction
$f_A = -B e^{-\lambda_2 r}$. The bond order $b_{ij}$ weakens the attraction. It decreases
with the number of the other neighbors $k$ of atom $i$, and it depends on their angles
through
$g(\theta) = \gamma \left[ 1 + c^2/d^2 - c^2/(d^2 + (\cos\theta - \cos\theta_0)^2) \right]$.
The cutoff function $f_C$ decreases from 1 to 0 between R − D and R + D.

## Parameters

| Parameter | Type | Meaning |
|---|---|---|
| `path` | str or path-like | a `.tersoff` file. It contains for each triplet of elements i, j, k the 14 numbers m, γ, λ3, c, d, cos θ0, n, β, λ2, B, R, D, λ1, A, on one or more lines |
| `elements` | sequence of str, or mapping | the elements to use, as the names after the file in `pair_coeff` of LAMMPS. The file must have an entry for every triplet of them. If the file has labels that are not elements, pass a mapping from the element of the atoms to the label, such as `{"Si": "Si(D)", "C": "C"}` for `SiCGe.tersoff`. By default all elements of the file are used |
| `device` | str | `"cpu"` (the default) or `"cuda"` for the [GPU](../gpu.md) |
| `precision` | str or `None` | `"mixed"` (the default on the GPU) or `"double"`. The processor always computes in double precision |

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str | the potential file |
| `elements` | tuple of str | the elements of the potential |
| `cutoff` | float64 | the largest R + D in Å |

**Which entry is used.** The numbers that belong to a bond i–j, which are n, β, λ2, B, R, D,
λ1 and A, come from the entry i j j. The numbers for a third atom k in ζ<sub>ij</sub>, which
are m, γ, λ3, c, d, cos θ0, R and D, come from the entry i j k.

**Entries that disagree.** The repulsion of a pair i–j is in the file twice, in the entries
i j j and j i i. In most files the two agree, and the results are then those of LAMMPS. In
some they differ, such as `SiC_1989.tersoff` and `SiC_1994.tersoff` of LAMMPS. LAMMPS then
uses one of them, depending on the numbering of the atoms, which changes the forces in these
files by up to 1e-3 eV/Å. MDAPY uses the mean of both, so its results do not depend on the
numbering.

**Values of single atoms.** As in LAMMPS, the repulsion of a bond and its attraction at a
fixed bond order are divided equally between the two atoms, both for the energy and for the
virial. The virial of each angle is divided among its three atoms. The heat flux of
[Green–Kubo](../../properties/green-kubo.md) and [HNEMD](../../properties/hnemd.md) would be
wrong with these values. For it, MDAPY assigns the whole energy of a bond to its central
atom, and each atom has the virial that follows from the derivatives of the energies of the
other atoms with respect to its position ([Fan et al.
(2015)](../../reference/references.md#fan2015)). The totals are the same.

**Not available.** `Tersoff` does not support the styles `tersoff/mod`, `tersoff/mod/c` and
`tersoff/zbl`, whose files contain more numbers, or the `shift` keyword of LAMMPS.

## Errors

`Tersoff` raises `InvalidParameter` for:

- a file that cannot be read, that is in other units than metal, or whose values do not form
  entries of 17. For a missing file, the error is also a `FileNotFoundError`;
- an entry with a word instead of a number, a number that is not finite, an m other than 1
  or 3, a negative parameter other than γ, λ3 and cos θ0, or D larger than R;
- two entries for the same triplet, or a missing triplet of the elements that you use;
- an element that is not in the file or that you name twice;
- a label that is not an element, without a mapping.

`compute` raises `InvalidParameter` for an atom of an element that has no entries, and
`MissingProperty` when the system has no `element` column.

On the GPU, an atom may have at most about 120 neighbors within the cutoff in double precision and
240 in mixed precision. Silicon has 4, and only a structure whose atoms have fallen onto each other
has so many. The calculation then stops with a `RuntimeError` that tells the number.

!!! quote "Please cite"
    [Tersoff (1988)](../../reference/references.md#tersoff1988) and
    [Tersoff (1989)](../../reference/references.md#tersoff1989), and the paper of the
    parameters.

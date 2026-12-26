# ADP

The angular-dependent potential (ADP) extends the [embedded atom method](eam.md) with terms
that depend on the angles between the bonds. `ADP(path)` reads a potential file of
`pair_style adp` of LAMMPS and computes the same results as LAMMPS:

<!-- skip-test -->
```python
from mdapy.calculators import ADP

potential = ADP("Ni.adp")
potential.elements, potential.cutoff
```

The file [`Ni.adp`](https://github.com/lammps/lammps/blob/develop/potentials/Ni.adp) comes
with LAMMPS. Copy it into the folder of the script. The next example uses it to compute the
generalized stacking fault energy of nickel, the energy that it costs to slide one half of
the crystal over the other on a (111) plane along [11-2]:

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.simulation import minimize
from mdapy.properties.defects import stacking_fault_energy
from mdapy.visualization import plot

cell = build_crystal("fcc", 3.52, elements="Ni")
a = minimize(cell, potential, cell="full", max_stress=1e-4).system.box.matrix[0, 0]
layers = build_crystal(
    "fcc",
    a,
    elements="Ni",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(2, 3, 4),
)
# along [11-2] on (111), past the fault at 1/6 [11-2]
fault = stacking_fault_energy(layers, potential, [a * np.sqrt(6) / 2, 0, 0], points=25)
with plot.style():
    fig, ax = plot.figure("single")
    plot.stacking_fault(fault, ax=ax)
    plot.save(fig, "images/adp", formats=("png",))
```

![The generalized stacking fault energy of nickel with the ADP potential](images/adp.png)

*Generalized stacking fault energy of nickel on (111) along [11-2], with the ADP potential
of Mishin et al.*

The first maximum is the unstable stacking fault with 299 mJ/m². The minimum behind it, at a
third of the slip vector or 1/6 [11-2], is the intrinsic stacking fault with 137 mJ/m². The
measured value is 125 mJ/m².

## The energy

ADP adds to the energy of the embedded atom method the dipole $\mu_i$ and the quadrupole
$\lambda_i$ of the neighbors of each atom, which depend on the angles between its bonds:

$$
E_i = F(\bar\rho_i) + \frac{1}{2} \sum_{j} \phi(r_{ij})
+ \frac{1}{2} \sum_\alpha (\mu_i^\alpha)^2
+ \frac{1}{2} \sum_{\alpha \beta} (\lambda_i^{\alpha\beta})^2
- \frac{1}{6} \nu_i^2,
$$

$$
\mu_i^\alpha = \sum_j u(r_{ij}) r_{ij}^\alpha,
\qquad
\lambda_i^{\alpha\beta} = \sum_j w(r_{ij}) r_{ij}^\alpha r_{ij}^\beta,
\qquad
\nu_i = \sum_\alpha \lambda_i^{\alpha\alpha}.
$$

The file is an `eam/alloy` file, followed by the tables of u(r) and w(r) for each pair of
elements. All tables are interpolated as for EAM. There is one difference: when the density
is beyond the end of its table, the embedding energy of `ADP` stays at the last value, as in
LAMMPS, whereas that of `EAM` continues linearly.

**Virials of the atoms.** The energy and the virial of each pair are divided equally between
its two atoms. The force of a pair does not point along the bond, so the virial of an atom
is not symmetric. As in LAMMPS, its component xy is the sum of the x components of the bonds
times the y components of their forces.

## Parameters

| Parameter | Type | Meaning |
|---|---|---|
| `path` | str or path-like | the potential file |
| `device` | str | `"cpu"` (the default) or `"cuda"` for the [GPU](../gpu.md) |
| `precision` | str or `None` | `"mixed"` (the default on the GPU) or `"double"`. The processor always computes in double precision |

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str | the potential file |
| `elements` | tuple of str | the elements of the potential, in the order of the file |
| `masses` | (E,) float64 | the masses of the elements in amu |
| `cutoff` | float64 | the cutoff in Å |

## Errors

`ADP` raises `InvalidParameter` for a file that cannot be read or that contains names that
are not elements. For a missing file, this error is also a `FileNotFoundError`. It raises
`FileFormatError` when one of these is missing or wrong in the file:

- the number of elements and their names;
- the line of the tables, Nrho drho Nr dr cutoff, in which Nrho and Nr must be at least 5
  and the other values positive;
- the atomic number and the mass of an element;
- the numbers of the tables. The file must contain all of them, and nothing that is not a
  number.

`compute` raises `InvalidParameter` for an atom of an element that has no tables, and
`MissingProperty` when the system has no `element` column.

!!! quote "Please cite"
    [Mishin, Mehl and Papaconstantopoulos (2005)](../../reference/references.md#mishin2005),
    and the paper of the potential.

# MEAM

The modified embedded atom method (MEAM) extends the [embedded atom method](eam.md) with
electron densities that depend on the angles between the bonds.
`MEAM(library, elements, parameters=None)` reads the library file and the parameter file of
`pair_style meam` of LAMMPS and computes the same results as LAMMPS:

```python
from pathlib import Path

from mdapy.calculators import MEAM

# copper of Baskes (1992), as an entry of a MEAM library file of LAMMPS:
# name lattice z atomic-number mass, alpha b0 b1 b2 b3 alat esub asub,
# t0 t1 t2 t3 rozero ibar
Path("library.meam").write_text(
    "'Cu' 'fcc' 12 29 63.54\n"
    "5.106 3.634 2.20 6.0 2.20 3.62 3.54 1.07\n"
    "1 3.14 2.49 2.95 1.0 3\n"
)
potential = MEAM("library.meam", ["Cu"])
potential.elements, potential.rc, potential.cutoff
```

The parameters of an element are made so that the energy of its reference crystal follows a
given curve, the Rose function. For copper this crystal is fcc. The example computes the
energy for different lattice parameters and compares it with this function:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import plot

lattice = np.linspace(3.3, 4.6, 66)
energy = [
    potential.compute(build_crystal("fcc", a, elements="Cu", repeat=(3, 3, 3))).energy
    / 108
    for a in lattice
]
astar = 5.106 * (lattice / 3.62 - 1)
rose = -3.54 * (1 + astar) * np.exp(-astar)
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(lattice, rose, color="0.7", lw=3, label="Rose")
    ax.plot(lattice, energy, label="MEAM")
    ax.set_xlabel("Lattice parameter (Å)")
    ax.set_ylabel("Energy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/meam", formats=("png",))
```

![The energy of fcc copper with MEAM and its Rose function](images/meam.png)

*Energy per atom of fcc copper against the lattice parameter: the Rose function of the
library in gray and MEAM in blue.*

The two curves agree at every lattice parameter. The minimum is at the lattice parameter
3.62 Å and the cohesive energy 3.54 eV of the library. In this model only the nearest
neighbors interact, because they screen the second neighbors.

## The energy

The energy of an atom consists of its embedding energy in the background density
$\bar\rho_i$ and half the pair energy with each neighbor:

$$
E_i = F(\bar\rho_i) + \frac{1}{2} \sum_{j} S_{ij} \phi(r_{ij}),
\qquad
\bar\rho_i = \frac{\rho_i^{(0)} G(\Gamma_i)}{\rho_{\text{ref}}},
\qquad
\Gamma_i = \sum_{l=1}^{3} t_i^{(l)} \left( \frac{\rho_i^{(l)}}{\rho_i^{(0)}} \right)^2 .
$$

The background density is made of the partial densities $\rho_i^{(0)}$ to $\rho_i^{(3)}$ of
the neighbors. The factor $S_{ij}$ is the screening: other atoms close to the line between
$i$ and $j$ weaken the interaction of the pair or remove it. The method is described in
[Baskes (1992)](../../reference/references.md#baskes1992), and with second neighbors in [Lee
and Baskes (2000)](../../reference/references.md#lee2000).

## Parameters

| Parameter | Type | Meaning |
|---|---|---|
| `library` | str or path-like | the library file. It contains for each element the lattice, coordination, atomic number, mass, α, β0 to β3, lattice constant, cohesive energy, A, t0 to t3, ρ0 and the form of G (ibar), on one or more lines |
| `elements` | sequence of str, or mapping | the entries of the library to use, as the names after the files in `pair_coeff` of LAMMPS. The indices in the parameter file refer to this order. An entry with the name of an element, such as `'Cu'`, is used for that element, and any other entry, such as `'AlS'`, for the element of its atomic number. To choose yourself, pass a mapping from the element of the atoms to the entry, such as `{"Al": "AlS"}` |
| `parameters` | str, path-like or `None` | the parameter file, with lines of the form `keyword(indices) = value`. `None` means no file, as `NULL` in LAMMPS |
| `device` | str | `"cpu"` (the default) or `"cuda"` for the [GPU](../gpu.md) |
| `precision` | str or `None` | `"mixed"` (the default on the GPU) or `"double"`. The processor always computes in double precision |

| Attribute | Type | Meaning |
|---|---|---|
| `library` | str | the library file |
| `parameters` | str or `None` | the parameter file |
| `elements` | tuple of str | the elements of the atoms, in the order of the entries |
| `masses` | (E,) float64 | the masses of the entries in amu |
| `rc` | float64 | the cutoff of the pairs in Å |
| `cutoff` | float64 | the radius in Å within which the neighbors are needed. It is rc, or larger if an atom farther away can screen a pair, up to rc C<sub>max</sub> / (2 (C<sub>max</sub> − 1)<sup>1/2</sup>) for C<sub>max</sub> above 2 |

The parameter file can contain these keywords of LAMMPS: `Ec`, `alpha`, `rho0`, `delta`,
`lattce`, `attrac`, `repuls`, `nn2`, `Cmin`, `Cmax`, `rc`, `delr`, `augt1`,
`gsmooth_factor`, `re`, `ialloy`, `mixture_ref_t`, `erose_form`, `zbl`, `emb_lin_neg` and
`bkgd_dyn`. Their default values, also those for alloys, are the same as in LAMMPS.

The reference structure of an element can be fcc, bcc, hcp, dia, dim or sc. For a pair of
elements it can also be b1, b2 or l12. The form of G can be ibar 0, 1, 3, 4 or −5.

**Values of single atoms.** The energy and the virial of a pair are divided equally between
its two atoms. The part that comes from the screening by a third atom is divided among the
three. As in LAMMPS, the virial of an atom is symmetric.

**Screening beyond rc.** With C<sub>max</sub> above 2, atoms farther away than rc can screen
a pair. MDAPY searches for neighbors up to `cutoff`, so it always finds them. LAMMPS finds
them only if they are within rc plus its skin. Its results therefore agree with those of
MDAPY only when rc plus the skin is at least `cutoff`.

**Not available.** `MEAM` does not support the reference structures c11, ch4, dia3, lin, zig
and tri, the `theta` keyword, the multi-state MEAM of `pair_style meam/ms`, or the spline
styles `meam/spline` and `meam/sw/spline`.

## Errors

`MEAM` raises `InvalidParameter` for a file that cannot be read. For a missing file, this
error is also a `FileNotFoundError`. The same error is raised for these problems in the library:

- an entry that is missing or that you name twice;
- two entries of the same element without a mapping;
- an unknown lattice, or a coordination that does not belong to the lattice;
- a word instead of a number, a t0 other than 1, or a ρ0 that is not positive;
- an ibar other than 0, 1, 3, 4 and −5.

In the parameter file it refuses:

- an unknown keyword, or one that is not available;
- too few indices, or indices out of range;
- a value that is not a number, or a ρ0 that is not positive;
- a lattice that is unknown or not available;
- `ialloy`, `erose_form` or `mixture_ref_t` out of their range.

`compute` raises `InvalidParameter` for an atom of an element that has no entry, and
`MissingProperty` when the system has no `element` column.

!!! quote "Please cite"
    [Baskes (1992)](../../reference/references.md#baskes1992); for second neighbors,
    [Lee and Baskes (2000)](../../reference/references.md#lee2000); and the paper of the
    parameters.

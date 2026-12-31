# EAM

The embedded atom method (EAM) is a fast potential for metals and alloys. `EAM(path)` reads
the potential files of LAMMPS, and `EAM.zhou` builds a potential for 17 metals and their
alloys without any file:

```python
from mdapy.calculators import EAM

# or a file: EAM("CuNi.eam.alloy"), EAM("CuZr.eam.fs"), EAM("Cu_u3.eam")
potential = EAM.zhou(["Cu", "Ni"])
potential.elements, potential.cutoff
potential.write("CuNi.eam.alloy")
```

As an example, the following script computes the energy of fcc copper and nickel for a range
of lattice parameters:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.visualization import plot

lattice = np.linspace(3.2, 4.4, 61)
with plot.style():
    fig, ax = plot.figure("single")
    for element in potential.elements:
        cells = [build_crystal("fcc", a, elements=element) for a in lattice]
        energy = [potential.compute(cell, ("energy",)).energy / 4 for cell in cells]
        ax.plot(lattice, energy, label=element)
    ax.set_xlabel("Lattice parameter (Å)")
    ax.set_ylabel("Energy (eV/atom)")
    ax.legend()
    plot.save(fig, "images/eam", formats=("png",))
```

![Binding curves of copper and nickel](images/eam.png)

*Energy per atom of fcc copper and nickel against the lattice parameter, with the potential
of Zhou et al.*

The minimum of each curve lies at the lattice parameter and the cohesive energy of the
potential. The lattice parameters are close to the measured values of 3.615 Å for copper and
3.52 Å for nickel. The curvature at the minimum determines the bulk modulus.

## Files and parameters

`EAM(path, *, device="cpu", precision=None)` recognizes the format of a file from its
content:

- **`eam/alloy`** files (setfl), and **`eam/fs`** files for [Finnis–Sinclair
  potentials](#finnissinclair-potentials). Their lines have the same form, but an `eam/fs`
  file contains more values.
- **funcfl** files of `pair_style eam`, with one element each. They have numbers where the
  other two formats name their elements. You can pass several of them to compute an alloy
  (see [Funcfl files](#funcfl-files)).

With `device="cuda"` the potential computes on the [GPU](../gpu.md), in `"mixed"` precision
by default or in `"double"`.

| Attribute | Type | Meaning |
|---|---|---|
| `path` | str, tuple of str or `None` | the potential file, a tuple for several funcfl files, or `None` for a potential that was built without a file |
| `elements` | tuple of str or `None` | the elements of the potential, in the order of the file; `None` for an average-atom potential |
| `masses` | (n,) float64 | the masses of the elements in amu, or the mass of the average atom for an average-atom potential |
| `cutoff` | float64 | cutoff radius in Å |
| `device`, `precision` | str | where the potential computes and in which precision: `"cpu"` and `"double"`, or `"cuda"` and `"mixed"` or `"double"` |

| Method | Returns |
|---|---|
| `compute(system, properties, *, neighbors=None, progress=None, cancel=None)` | the results of [every calculator](calculators.md#results). `progress` and `cancel` are explained in [Parallelism](../../structures/parallelism.md#progress-and-cancellation) |
| `write(path)` | writes the potential as an `eam/alloy` file, or as an `eam/fs` file for a Finnis–Sinclair potential. LAMMPS can read the file, and reading it with `EAM` restores the same tables |
| `EAM.zhou(elements, *, nr=2000, nrho=2000, device="cpu", precision=None)` | the [potential of Zhou, Johnson and Wadley](#potentials-of-zhou-johnson-and-wadley) for the elements |
| `average(fractions)` | the [average-atom potential](#average-atom) of an alloy, on the same device. It needs a potential of the `eam/alloy` form |

A file may also contain species that are not elements, such as the `A` of an average atom.
They are kept when you write the potential, but the atoms of a system cannot be of such a
species.

## The energy

The energy of atom $i$ is

$$
E_i = F_{s_i}\Big(\sum_j \rho_{s_j s_i}(r_{ij})\Big) + \frac{1}{2}\sum_j \phi_{s_i s_j}(r_{ij}),
$$

where both sums run over the neighbors $j$ within the cutoff, at the distances $r_{ij}$, and
$s_i$ is the species of atom $i$. The function $\rho_{ab}$ is the electron density that an
atom of species $a$ adds at an atom of species $b$. The embedding energy $F$ is the energy
of an atom in the total density of its neighbors, and $\phi$ is the pair potential between
two species. In `eam/alloy` the density depends only on the species that adds it, so
$\rho_{ab} = \rho_a$. All functions are interpolated from the tables of the file in the same
way as in LAMMPS `pair_style eam/alloy` and `eam/fs`.

**Virials of the atoms.** The virial of each pair is divided equally between its two atoms,
as in LAMMPS. The heat flux of [Green–Kubo](../../properties/green-kubo.md) and
[HNEMD](../../properties/hnemd.md) cannot be computed from these virials. With them, the
conductivity of copper comes out about a tenth too high. For the heat flux MDAPY therefore
uses other virials, in which each atom has the part that follows from the derivatives of the
energies of the other atoms with respect to its position ([Fan et al.
(2015)](../../reference/references.md#fan2015)). The total virial is the same in both cases.

!!! quote "Please cite"
    [Daw and Baskes (1984)](../../reference/references.md#daw1984), and the paper of the
    potential.

## Potentials of Zhou, Johnson and Wadley

<!-- skip-test -->
```python
potential = EAM.zhou(["Cu", "Ni", "Al"])
potential.write("CuNiAl.eam.alloy")
```

`EAM.zhou` builds the potential for any combination of Cu, Ag, Au, Ni, Pd, Pt, Al, Pb, Fe,
Mo, Ta, W, Mg, Co, Ti, Zr and Cr. The tables are the same as those of the LAMMPS tool
`tools/eam_database`. The parameters come from [Zhou et al.
(2004)](../../reference/references.md#zhou2004), and those of Cr from [Lin et al.
(2008)](../../reference/references.md#lin2008). The pair potential between two different
elements follows from those of the pure elements by the rule

$$
\phi_{ab}(r) = \frac{1}{2}\left(\frac{\rho_b(r)}{\rho_a(r)}\phi_{aa}(r)
+ \frac{\rho_a(r)}{\rho_b(r)}\phi_{bb}(r)\right).
$$

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `elements` | sequence of str | | | the elements, in the order they will have in the potential |
| `nr` | int32 | 2000 | | the number of points of the tables in distance. They reach to the cutoff, $\sqrt{10}/2$ times the largest fcc lattice constant $\sqrt 2\, r_e$, where $r_e$ is the nearest-neighbor distance of an element in Zhou's parameters |
| `nrho` | int32 | 2000 | | the number of points of the embedding tables in density |
| `device`, `precision` | str | `"cpu"`, `None` | | as for `EAM` |

!!! warning "Check the potential before you use it for an alloy"
    The parameters are fitted only to the pure metals, and the pair potentials between
    different elements come from the rule above, not from a fit to alloys. Formation
    energies of
    alloys can therefore be wrong, even in sign. For example, Al<sub>3</sub>Zr
    (L1<sub>2</sub>) has +0.09 eV per atom with this potential, but −0.47 eV with MIRAP
    models
    trained on density-functional theory.

!!! warning "The cutoff lies on a shell of neighbors"
    The cutoff, $\sqrt{10}/2$ times the fcc lattice constant, is also the distance of the
    fifth
    neighbors in fcc. In a relaxed fcc crystal of one element these neighbors lie less than
    $10^{-4}$ Å outside the cutoff, and a strain above about $10^{-5}$ brings some of them
    inside. The stress then jumps, so results that come from small strains depend on the
    size of
    the strain.

    For example, [`elastic_constants`](../../properties/elastic-constants.md) finds for the
    elastic
    constant $C_{11}$ of relaxed copper 168.6 GPa with the default `strain=1e-3`, but 158.8
    GPa
    with 1e-4. With 1e-6 it is 169.7 GPa, because the fifth neighbors then stay outside.
    LAMMPS
    behaves in the same way with the same tables. Potentials that go smoothly to zero at
    their
    cutoff, such as [NEP](nep.md), do not have this problem.

!!! quote "Please cite"
    [Zhou et al. (2004)](../../reference/references.md#zhou2004); with Cr, also [Lin et al.
    (2008)](../../reference/references.md#lin2008).

## Finnis–Sinclair potentials

<!-- skip-test -->
```python
potential = EAM("CuZr_mm.eam.fs")  # pair_style eam/fs in LAMMPS
potential.write("CuZr.eam.fs")
```

In a Finnis–Sinclair potential the density that an atom adds also depends on the element of
the atom that receives it, so $\rho_{ab} \ne \rho_{ac}$. Many potentials of Mendelev,
Ackland and coworkers for alloys such as Cu–Zr, Al–Fe and Fe–P have this form. They come as
`eam/fs` files, and MDAPY computes the same energies, forces and virials as LAMMPS
`pair_style eam/fs`. `write` keeps the format.

In the file, the embedding energy of each element is followed by the densities that it adds
at each element, in the order of the elements. The pair potentials follow as in `eam/alloy`.
If the file has only one element, or every element adds the same density at all others, the
potential is in fact of the `eam/alloy` form, and `EAM` treats it as such.

!!! quote "Please cite"
    [Finnis and Sinclair (1984)](../../reference/references.md#finnis1984), and the paper of
    the potential.

## Funcfl files

<!-- skip-test -->
```python
copper = EAM("Cu_u3.eam")  # pair_style eam with pair_coeff 1 1 Cu_u3.eam
alloy = EAM(["Cu_u3.eam", "Ni_u3.eam"])  # pair_coeff 1 1 Cu_u3.eam, 2 2 Ni_u3.eam
alloy.write("CuNi_u3.eam.alloy")
```

A funcfl file, the format of the program DYNAMO, describes one element for LAMMPS
`pair_style eam`. The potentials of [Foiles et al.
(1986)](../../reference/references.md#foiles1986), such as `Cu_u3.eam`, come in this format.
The file contains a comment, the atomic number, mass, lattice constant and lattice, the
grid, and then the embedding energy $F(\rho)$, the effective charge $Z(r)$ and the electron
density $\rho(r)$.

`EAM` accepts one file, or several for different elements, and builds the tables as LAMMPS
does. It interpolates each function with four-point Lagrange polynomials onto one common
grid, with the largest spacings and ranges among the files, and uses the largest cutoff. The
pair potential of two elements follows from their charges,

$$
\phi_{ab}(r) = \frac{27.2 \times 0.529\; Z_a(r)\, Z_b(r)}{r},
$$

where 27.2 is one hartree in eV and 0.529 is one bohr in Å.

The energies, forces and virials are the same as those of LAMMPS `pair_style eam` with the
files in the order of the atom types. This is also true for densities beyond the table of
the embedding energy, where LAMMPS continues the energy linearly from one step past the end
of the table.

`write` writes the tables as an `eam/alloy` file. With this file LAMMPS computes the same
results, as long as the densities stay within the tables of the embedding energy.

!!! quote "Please cite"
    [Daw and Baskes (1984)](../../reference/references.md#daw1984), and the paper of the
    potential, such as [Foiles et al. (1986)](../../reference/references.md#foiles1986).

## Average atom

In a random alloy every atom has different neighbors. The average-atom potential of
[Varvenne et al. (2016)](../../reference/references.md#varvenne2016) replaces them all by
one kind of atom with the average properties of the alloy, so that you can treat the alloy
like a pure metal.

<!-- skip-test -->
```python
average = potential.average({"Cu": 0.4, "Ni": 0.4, "Al": 0.2})
average.compute(system)  # every atom is the average atom
average.write("CuNiAl.average.eam.alloy")  # Cu, Ni, Al and the average atom A
```

`fractions` is a mapping from element to fraction, or a sequence of fractions in the order
of `elements`. The fractions must sum to 1, and elements that you leave out of a mapping
have the fraction 0. In MDAPY every atom of a system is then the average atom, whatever its
element.

If $c_a$ is the fraction of element $a$, the average atom $A$ has the embedding energy
$F_A$, adds the density $\rho_A$, and has the pair potentials $\phi_{Ab}$ with an atom of
element $b$ and $\phi_{AA}$ with another average atom:

$$
F_A = \sum_a c_a F_a, \qquad \rho_A = \sum_a c_a \rho_a, \qquad
\phi_{Ab} = \sum_a c_a \phi_{ab}, \qquad
\phi_{AA} = \sum_{a,b} c_a c_b \phi_{ab}.
$$

The sums run over the elements of the potential, whose functions are $F_a$, $\rho_a$ and
$\phi_{ab}$.

**Which potentials can be averaged.** The density that an atom adds must depend only on its
own element. This is the case for `eam/alloy` files, for an alloy of funcfl files, for
`EAM.zhou`, and for an `eam/fs` file in which every element adds the same density at all
others. For a true Finnis–Sinclair potential it is not, because the average atom would need
a different density for each element that receives it.

**In LAMMPS.** The file that `write` creates contains the elements of the potential and, as
the last one, the average atom with the name `A`. LAMMPS can therefore mix them. For
example, `pair_coeff * * CuNiAl.average.eam.alloy A Cu` describes Cu solutes in the average
alloy.

!!! quote "Please cite"
    [Varvenne et al. (2016)](../../reference/references.md#varvenne2016), and the paper of
    the potential that you average.

## Errors

A malformed file raises
[`FileFormatError`](../../reference/api/utilities.md#mdapy.errors.FileFormatError) with the
number of the line. `InvalidParameter` is raised:

- by `EAM`, for a missing file; this error is also a `FileNotFoundError`;
- by `EAM`, when you pass several files that are not all funcfl files, or two funcfl files
  of the same element;
- by `EAM.zhou`, for an unknown or repeated element, or fewer than 5 points in a table;
- by `average`, for invalid fractions, an element that the potential does not have, a
  Finnis–Sinclair potential, or a potential that is already averaged;
- by `compute`, for an element that the potential does not have.

`compute` raises `MissingProperty` when the system has no `element` column. An average-atom
potential does not need one.

# Bonds: COHP and COOP

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

The crystal orbital Hamilton population (COHP) of a pair of atoms shares the energy of
each state out to the bonds: negative where the state bonds the two atoms, positive where
it is antibonding. Its integral up to the Fermi level, ICOHP, measures the strength of
the bond; the crystal orbital overlap population (COOP) does the same with the overlap,
in electrons, positive where the state bonds. `cohp` gives both for every pair of atoms
closer than a cutoff, as LOBSTER's projected COHP gives them, on the pseudo-orbitals of
the pseudopotentials made orthonormal as Löwdin did, those of the
[projected densities of states](projections.md). It is a method of an
`ElectronicStructure`, the result of [`electronic_structure(system, dft)`](electronic-structure.md),
which runs the self-consistent field once; `structure` below is one.

<!-- skip-test -->
```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell
from mdapy.visualization import plot

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
structure = electronic_structure(silicon, DFT(500.0, kspacing=0.2, smearing="fixed"))
# the pairs up to the second neighbours
bonds = structure.cohp(4.0, energies=np.linspace(-13.0, 6.0, 1901))
bonds.distances  # Å: 2.352 four times, then 3.840 twelve times
bonds.icohp[0]  # eV: -5.52 for each bond, -0.004 for the second neighbours
bonds.icoop[0]  # electrons: 0.379 and -0.059
bonds.spilling, bonds.completeness  # 0.009 and 0.98

nearest = bonds.distances < 3.0
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(-bonds.cohp[0, nearest].mean(axis=0), bonds.energies, label="2.35 Å")
    ax.plot(-bonds.cohp[0, ~nearest].mean(axis=0), bonds.energies, label="3.84 Å")
    ax.axvline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("−COHP (eV per eV)")
    ax.set_ylabel("energy (eV)")
    ax.legend()
    plot.save(fig, "images/electronic-cohp", formats=("png",))
```

![COHP of silicon](images/electronic-cohp.png)

*−COHP of the bonds of silicon, bonding to the right: the valence bands below the Fermi
level, at 0, bond the nearest neighbours and the conduction bands above the gap are
antibonding; the second neighbours, 3.84 Å apart, hardly bond.*

## Parameters

`cohp(cutoff, mesh=None, *, energies=None, sigma=None, bands=None)`

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `cutoff` | float64 | | the pairs of atoms closer than this, in Å, each once; an atom and its own images too |
| `mesh` | int32 or three | the fewest that leave at most 0.15 1/Å between neighbours along each reciprocal vector and make a supercell thicker than four times `cutoff` | the wave vectors along each reciprocal lattice vector, a mesh through Γ; their supercell must be thicker than twice `cutoff` |
| `energies` | array of float64 | as `dos` | the energies in eV relative to the Fermi level at which to give the curves |
| `sigma` | float64 | `None` | the width in eV of a Gaussian for each state of the curves; by default the linear tetrahedron method. The integrals take the tetrahedra always |
| `bands` | int32 | four times the pseudo-orbital functions | the bands solved at each wave vector, more than the functions of the pseudo-orbitals of the cell |

## Results

`CrystalOrbitalPopulations`, with S = 2 with collinear spin, up then down, else 1:

| Attribute | Type | Meaning |
|---|---|---|
| `pairs` | (P, 5) int32 | of each pair the first atom, the second atom and the cell of the image of the second atom, three integers along the box vectors; in the order of the first atom, then of the distance |
| `distances` | (P,) float64 | the distance of each pair, Å |
| `energies` | (F,) float64 | the energies of the curves, eV relative to the Fermi level |
| `cohp` | (S, P, F) float64 | the COHP of each pair, eV per eV, negative where the states bond |
| `coop` | (S, P, F) float64 | the COOP of each pair, electrons per eV, positive where the states bond |
| `icohp` | (S, P) float64 | the COHP integrated up to the Fermi level, eV |
| `icoop` | (S, P) float64 | the COOP integrated up to the Fermi level, electrons |
| `spilling` | float64 | the part of the occupied states outside the pseudo-orbitals |
| `completeness` | float64 | the least part, over the wave vectors, of a combination of the pseudo-orbitals that the bands hold |
| `fermi` | float64 | the Fermi level of the self-consistent field, eV |
| `mesh` | (3,) int32 | the wave vectors along each reciprocal lattice vector |

Without spin the populations hold both spins. The pairs of an atom with its own images
are listed once, from the image whose first nonzero cell index is positive, as are the
pairs of two atoms; the bonds of an atom with all its neighbours are the pairs it is in,
either first or second.

## Bands and pseudo-orbitals

ICOHP depends on the local basis: the pseudo-orbitals are those that the pseudopotential
files hold, the states of the atom that made them, whereas LOBSTER fits its own functions
to free atoms. Compare the numbers within one set of pseudopotentials, and their signs
and curves with other programs. The spilling says how much of the occupied states the
pseudo-orbitals miss: above about 5 % the populations are not to be trusted, as when a
pseudopotential holds only the occupied orbitals of its atom (the 3s of magnesium
without its 3p).

The pseudo-orbitals reach the bands far above the Fermi level, so that the Hamiltonian
between them takes many bands: four times as many as the functions of the pseudo-orbitals
of the cell by default. Of these, only the states below one energy are kept, the same at
every wave vector: the lowest energy that the last band has on the mesh. The completeness, near 1, says that the
bands are enough. The nearest bond of silicon above, −5.52 eV with 32 bands, is −5.17 eV
with 16 (completeness 0.79) and −5.54 eV with 64. A molecule or a slab in a box needs many more:
the states of the vacuum crowd the bands above the Fermi level. Raise `bands` until the
completeness is near 1 and the integrals stop changing.

## Errors

`cohp` raises `InvalidParameter` for bands of spinors, an excited state, a cutoff or `sigma` that is not
positive, `bands` not more than the functions of the pseudo-orbitals, no pair closer than
the cutoff, and a mesh that is not one or three positive integers or whose supercell is
not thicker than twice the cutoff; `CalculationFailed` when a band does not converge or
the bands do not hold every pseudo-orbital (take more `bands`).

## Definition

At each wave vector **k** the B bands ψ<sub>n</sub> of energies ε<sub>n</sub> project
on the F pseudo-orbitals φ<sub>μ</sub> of the atoms, with the overlap S of ultrasoft and
PAW pseudopotentials, and their overlap O<sub>μν</sub> = ⟨φ<sub>μ</sub>|S|φ<sub>ν</sub>⟩
makes them orthonormal as [Löwdin (1950)](../reference/references.md#lowdin1950) did:

$$
\tilde C = O^{-1/2} \langle \phi | S | \psi \rangle, \qquad
U = (\tilde C \tilde C^\dagger)^{-1/2}\, \tilde C, \qquad
\tilde H(\mathbf k) = U \operatorname{diag}(\varepsilon)\, U^\dagger,
$$

U the coefficients of the bands on the orthonormal functions, made orthonormal over them
([Sánchez-Portal et al. 1995](../reference/references.md#sanchezportal1995),
[Maintz et al. 2013](../reference/references.md#maintz2013)). The Hamiltonian between a
function μ of the home cell and a function ν of the cell **R** is
$H_{\mu\nu}(\mathbf R) = \frac{1}{K} \sum_{\mathbf k} e^{-2\pi i \mathbf k \cdot \mathbf R}
\tilde H_{\mu\nu}(\mathbf k)$ over the K wave vectors of the mesh, and the COHP of the
pair of atom A in the home cell and atom B in the cell **R** is

$$
\mathrm{COHP}_{AB}(E) = \frac{1}{K} \sum_{\mathbf k, n} \operatorname{Re}\Big[
e^{2\pi i \mathbf k \cdot \mathbf R} \sum_{\mu \in A,\, \nu \in B}
U^*_{\mu n} U_{\nu n} H_{\mu\nu}(\mathbf R) \Big]\, \delta(E - \varepsilon_n),
$$

twice without spin, for both spins
([Dronskowski and Blöchl 1993](../reference/references.md#dronskowski1993)). The pair
seen from its other end, B in the home cell and A in the cell −**R**, has the same
populations, and is not listed again. The COOP
takes the coefficients of the pseudo-orbitals themselves, $O^{-1/2} U$, and their overlap
$O(\mathbf R)$ in place of $H(\mathbf R)$
([Hughbanks and Hoffmann 1983](../reference/references.md#hughbanks1983)). The bands are
solved on the whole mesh, those of −**k** the complex conjugates of those of **k**; the
states of a degenerate set share their populations equally, and the curves take the
linear tetrahedron method or Gaussians as the density of states does. With the symmetry
of the field, the pairs that its operations carry onto each other share their mean,
which the tetrahedra of a metal, cut along one diagonal, would set a little apart.

!!! quote "Please cite"
    [Dronskowski and Blöchl (1993)](../reference/references.md#dronskowski1993); for the
    COOP, [Hughbanks and Hoffmann (1983)](../reference/references.md#hughbanks1983); for
    the projection of plane waves, [Deringer et al. (2011)](../reference/references.md#deringer2011)
    and [Maintz et al. (2013)](../reference/references.md#maintz2013).

# Bonds: COHP and COOP

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

How strongly are two atoms bonded, and which electronic states bond them? The crystal
orbital Hamilton population (COHP) answers this by dividing the energy of each state among
the pairs of atoms. The share of a pair is negative where the state bonds the two atoms and
positive where it is antibonding. The integral of the COHP up to the Fermi level, ICOHP,
measures the strength of the bond. The crystal orbital overlap population (COOP) divides
the electrons instead of the energy, according to the overlap of the orbitals, and is
positive where a state bonds.

`cohp` computes both for every pair of atoms closer than a cutoff, by the same method as the
projected COHP of LOBSTER. Its orbitals are the pseudo-orbitals of the pseudopotentials,
made orthonormal by Löwdin's method, which the [projected densities of
states](projections.md) use too. `cohp` is a method of the `ElectronicStructure` that
[`electronic_structure(system, dft)`](electronic-structure.md) returns after one
self-consistent calculation:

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

*−COHP of the bonds of silicon, with bonding states to the right and the Fermi level at 0.
The valence bands below the Fermi level bond the nearest neighbors, and the conduction bands
above the gap are antibonding. The second neighbors, 3.84 Å apart, hardly bond.*

## Parameters

`cohp(cutoff, mesh=None, *, energies=None, sigma=None, bands=None)`

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `cutoff` | float64 | | the largest distance of a pair in Å. Each pair is listed once, and an atom can form a pair with its own images |
| `mesh` | int32 or three | the smallest numbers with at most 0.15 1/Å between neighboring wave vectors and a supercell thicker than four times `cutoff` | the numbers of wave vectors along the reciprocal lattice vectors, for a mesh through Γ. The cell repeated by these numbers must be thicker than twice `cutoff` |
| `energies` | array of float64 | as `dos` | the energies of the curves in eV, relative to the Fermi level |
| `sigma` | float64 | `None` | the width in eV of the Gaussian that broadens each state in the curves. By default the curves use the linear tetrahedron method; the integrals always do |
| `bands` | int32 | four times the number of pseudo-orbital functions | the number of bands solved at each wave vector. It must be larger than the number of pseudo-orbital functions in the cell |

## Results

`cohp` returns `CrystalOrbitalPopulations`. In the table, P is the number of pairs, F the
number of energies, and S the number of spins: 2 with collinear spin, first up and then
down, otherwise 1.

| Attribute | Type | Meaning |
|---|---|---|
| `pairs` | (P, 5) int32 | each pair as the first atom, the second atom and the cell in which the second atom lies, three integers along the box vectors. The pairs are sorted by the first atom, then by distance |
| `distances` | (P,) float64 | the distance of each pair, Å |
| `energies` | (F,) float64 | the energies of the curves, eV relative to the Fermi level |
| `cohp` | (S, P, F) float64 | the COHP of each pair, eV per eV, negative where the states bond the atoms |
| `coop` | (S, P, F) float64 | the COOP of each pair, electrons per eV, positive where the states bond the atoms |
| `icohp` | (S, P) float64 | the COHP integrated up to the Fermi level, eV |
| `icoop` | (S, P) float64 | the COOP integrated up to the Fermi level, electrons |
| `spilling` | float64 | the fraction of the occupied states that the pseudo-orbitals cannot describe |
| `completeness` | float64 | how well the bands describe the pseudo-orbitals: the fraction for the worst combination of pseudo-orbitals at the worst wave vector, 1 when the bands are complete |
| `fermi` | float64 | the Fermi level of the self-consistent field, eV |
| `mesh` | (3,) int32 | the numbers of wave vectors along the reciprocal lattice vectors |

Without spin, the populations are the sum over both spins.

Each pair appears once in `pairs`. If an atom forms a pair with its own images, only the
image whose first nonzero cell index is positive is listed. To find all the bonds of an
atom, take the pairs in which it is the first or the second atom.

## Bands and pseudo-orbitals

**The pseudo-orbitals.** ICOHP depends on the local orbitals. MDAPY uses the
pseudo-orbitals in the pseudopotential files, which are the states of the atom for which the
file was made, whereas LOBSTER fits functions of its own to free atoms. So compare the
numbers only within one set of pseudopotentials. With other programs, compare the signs and
the shapes of the curves.

`spilling` is the fraction of the occupied states that the pseudo-orbitals miss. Do not
trust the populations when it is above about 5 %. This happens when a pseudopotential
contains only the occupied orbitals of its atom, for example the 3s of magnesium without its
3p.

**The bands.** The pseudo-orbitals also overlap with bands far above the Fermi level, so
computing the Hamiltonian between them takes many bands. By default `cohp` solves four times
as many as there are pseudo-orbital functions in the cell. It uses only the states below one
energy that is the same at every wave vector: the lowest energy of the highest band on the
mesh.

`completeness` is near 1 when the bands are enough. For silicon above, the ICOHP of the
nearest bond is −5.52 eV with 32 bands, −5.17 eV with 16 bands (completeness 0.79) and
−5.54 eV with 64. A molecule or a slab in a box needs many more bands, because the vacuum
adds many states above the Fermi level. Raise `bands` until the completeness is near 1 and
the integrals no longer change.

## Errors

`cohp` raises `InvalidParameter` for:

- noncollinear spins or spin-orbit coupling, whose bands are spinors, and for an
  [excited state](excited-states.md);
- a `cutoff` or a `sigma` that is not positive, or a `cutoff` within which there is no pair
  of atoms;
- `bands` that is not larger than the number of pseudo-orbital functions;
- a `mesh` that is not one or three positive integers, or whose supercell is not thicker
  than twice the cutoff.

It raises `CalculationFailed` when a band does not converge, or when the bands miss a
pseudo-orbital completely. In the second case, use more `bands`.

## Definition

At each wave vector **k**, the bands ψ<sub>n</sub> with the energies ε<sub>n</sub> are
projected on the pseudo-orbitals φ<sub>μ</sub> of the atoms. S is the overlap operator of
ultrasoft and PAW pseudopotentials. The overlap matrix of the pseudo-orbitals,
O<sub>μν</sub> = ⟨φ<sub>μ</sub>|S|φ<sub>ν</sub>⟩, makes the projections orthonormal, as
proposed by [Löwdin (1950)](../reference/references.md#lowdin1950):

$$
\tilde C = O^{-1/2} \langle \phi | S | \psi \rangle, \qquad
U = (\tilde C \tilde C^\dagger)^{-1/2}\, \tilde C, \qquad
\tilde H(\mathbf k) = U \operatorname{diag}(\varepsilon)\, U^\dagger,
$$

where $U$ contains the coefficients of the bands on the orthonormal functions, themselves
made orthonormal ([Sánchez-Portal et al.
1995](../reference/references.md#sanchezportal1995), [Maintz et al.
2013](../reference/references.md#maintz2013)). The Hamiltonian between a function μ in the
home cell and a function ν in the cell **R** is
$H_{\mu\nu}(\mathbf R) = \frac{1}{K} \sum_{\mathbf k} e^{-2\pi i \mathbf k \cdot \mathbf R} \tilde H_{\mu\nu}(\mathbf k)$,
where K is the number of wave vectors in the mesh. The COHP of atom A in the home cell and
atom B in the cell **R** is

$$
\mathrm{COHP}_{AB}(E) = \frac{1}{K} \sum_{\mathbf k, n} \operatorname{Re}\Big[
e^{2\pi i \mathbf k \cdot \mathbf R} \sum_{\mu \in A,\, \nu \in B}
U^*_{\mu n} U_{\nu n} H_{\mu\nu}(\mathbf R) \Big]\, \delta(E - \varepsilon_n),
$$

and twice this in a calculation without spin, to count both spins
([Dronskowski and Blöchl 1993](../reference/references.md#dronskowski1993)). Seen from its
other end, with B in the home cell and A in the cell −**R**, the pair has the same
populations, so it is not listed again.

For the COOP, the coefficients of the pseudo-orbitals themselves, $O^{-1/2} U$, replace $U$,
and their overlap $O(\mathbf R)$ replaces $H(\mathbf R)$
([Hughbanks and Hoffmann 1983](../reference/references.md#hughbanks1983)).

The sum runs over the whole mesh, where the bands at −**k** are the complex conjugates of
those at **k**. Degenerate states share their populations equally. The curves use the linear
tetrahedron method or Gaussians, like the density of states. If the self-consistent
calculation used the symmetry of the crystal, pairs that are equivalent by symmetry all get
the mean of their values. Without this they would differ a little in a metal, because the
tetrahedra are cut along one diagonal of the mesh.

!!! quote "Please cite"
    For the COHP, [Dronskowski and Blöchl (1993)](../reference/references.md#dronskowski1993); for the
    COOP, [Hughbanks and Hoffmann (1983)](../reference/references.md#hughbanks1983); for
    the projection of plane waves, [Deringer et al. (2011)](../reference/references.md#deringer2011)
    and [Maintz et al. (2013)](../reference/references.md#maintz2013).

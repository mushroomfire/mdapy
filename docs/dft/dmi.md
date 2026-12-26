# Dzyaloshinskii–Moriya interaction

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#dzyaloshinskiimoriya-interaction)</p>

In a ferromagnet without inversion symmetry, spin-orbit coupling makes the moments prefer to
rotate in one sense rather than the other. This is the Dzyaloshinskii–Moriya interaction
([Dzyaloshinsky 1958](../reference/references.md#dzyaloshinsky1958),
[Moriya 1960](../reference/references.md#moriya1960)). It creates the long helices and the
skyrmions in crystals of the B20 structure and in thin films.

`spiralization` computes the strength of this interaction for moments that vary slowly in
space. It runs flat [spin spirals](spin-spirals.md) with small wave vectors and adds the
spin-orbit coupling to them in first order
([Heide et al. 2009](../reference/references.md#heide2009)):

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.properties.magnetism import spiralization

# FeGe, P2_1 3: iron and germanium on (u, u, u) and its three images
a, rows = 4.670, []  # Å
for u in (0.134, 0.842):
    rows += [[u, u, u], [0.5 - u, -u, 0.5 + u], [-u, 0.5 + u, 0.5 - u], [0.5 + u, 0.5 - u, -u]]  # fmt: skip
crystal = mdapy.System(
    (np.array(rows) % 1.0) * a, mdapy.Box(np.eye(3) * a),
    elements=["Fe"] * 4 + ["Ge"] * 4,
)  # fmt: skip
# fully relativistic pseudopotentials; more k-points along the spirals
dft = DFT(1100.0, kpoints=(8, 8, 24), smearing="fermi-dirac", sigma=0.05,
          tolerance=1e-8, magmoms={"Fe": 1.5}, pseudopotentials="pd-fr")  # fmt: skip
result = spiralization(crystal, dft, mesh=(16, 16, 24), log="fege.log")

print(result.tensor)  # meV Å per cell
print(result.density)  # mJ/m²
print(result.error)  # of the fit, meV Å per cell
```

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | System | | the cell. It may contain any number of magnetic atoms |
| `calculator` | DFT | | the calculator of the ferromagnet. It needs `magmoms` and fully relativistic norm-conserving pseudopotentials, but no `spin_spiral` or `spin_orbit` |
| `mesh` | int32 or (3,) int32 | the k-points of the calculator | the k-points for the spin-orbit coupling along each reciprocal lattice vector. MDAPY solves the bands on them once, at the density of each spiral |
| `log` | str, path or stream | None | a file or stream that gets a line as soon as each spiral is finished, the ferromagnet first, with the wave vector, the energy, the moment, the number of steps and the first-order energy |

## The spirals

`spiralization` chooses the spirals itself. They run along as few reciprocal lattice vectors
as the symmetry of the crystal allows for the whole tensor. In a cubic crystal, or in a film
with threefold or fourfold symmetry, one vector is enough. If several vectors are equally
suitable, it takes the one with the most k-points.

Along a vector with N k-points, the three wave vectors **q** are 2/N, 4/N and 6/N of the
reciprocal lattice vector. N therefore decides how small **q** is, and it must be at least
12. An elongated mesh, as in the example, reaches a small **q** with few k-points.

With these wave vectors, **q**/2 is always a k-point. This matters because the two spins
of a spiral lie at **k** − **q**/2 and **k** + **q**/2. If the two sets of points were
different, their sums would differ even in a crystal without moments, by an amount linear
in **q** that looks like the interaction. For the sets to agree, it would be enough that
**q** is a k-point. With **q**/2 as a k-point, they are also the mesh of the ferromagnet,
so the energies of the spirals can be compared with its energy.

## Convergence

Converge three things. `error` in the result contains none of them.

- **The k-points of the spin-orbit coupling,** `mesh`. In a metal, this converges most
  slowly. Along the spirals, `mesh` must be a multiple of the k-points of the calculator;
  along the other vectors you can choose it freely. This step costs only as much as a few
  steps of a self-consistent calculation, so a dense mesh is cheap.
- **The k-points of the self-consistent calculation,** `kpoints` of the calculator. An
  error of the density changes the interaction in first order, unlike the energy. The
  error therefore remains, however dense `mesh` is. Compare two values of `kpoints` at the
  same `mesh`.
- **The smearing and the tolerance.** Use a tolerance of 1e-8 eV. With a wide smearing,
  raise `bands`: if the highest band still contains electrons, it may be one of a pair of
  bands of opposite spin whose other half is missing. MDAPY warns when this band has more
  than 1e-4 of the electrons of a full band.

The table `spirals` shows at once how far the k-points are from convergence, because it
lists the first-order energy on both meshes: `dmi_x` on `mesh` and `field_x` on the
k-points of the calculator.

## Results

`spiralization` returns a `Spiralization`, whose arrays are read-only:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `tensor` | (3, 3) float64 | meV Å per cell | D. A spiral of small **q** whose moments turn about the unit vector **n** has the energy **n** · D **q** per cell |
| `density` | (3, 3) float64 | mJ/m² | D divided by the volume of the cell |
| `error` | float64 | meV Å per cell | the error of the fit in q (see below) |
| `stiffness` | (3, 3) float64 or None | meV Å² per cell | S, the exchange stiffness. A flat spiral without spin-orbit coupling has the energy **q** · S **q**. None if the directions of the spirals do not determine it |
| `spirals` | polars.DataFrame | | one row per spiral: `q1`, `q2`, `q3` (fractions), `qx`, `qy`, `qz` (1/Å), `energy` (meV per cell, relative to the ferromagnet, without spin-orbit coupling), `dmi_x`, `dmi_y`, `dmi_z` (meV per cell, the first-order energy of the spin-orbit coupling for moments that turn about x, y, z), `field_x`, `field_y`, `field_z` (the same on the k-points of the self-consistent calculation), `moment` (Bohr magneton, the largest moment in the sphere of an atom) and `iterations` |
| `mesh` | (3,) int32 | | the k-points for the spin-orbit coupling |
| `field_mesh` | (3,) int32 | | the k-points of the self-consistent calculations |

**The tensor.** The rows of `tensor` and `density` are the directions of the axis **n**, the
columns the directions of **q**. The moments turn counterclockwise about **n** as **r**
advances along **q**. The tensor has the symmetry of the crystal. In a B20 crystal it is D
times the unit matrix. In a film of symmetry 3m or 4mm with its normal along z, only
D<sub>xy</sub> = −D<sub>yx</sub> is not zero. The mirror image of a crystal has the opposite
sign.

**The fit.** MDAPY fits D q + c q³ + e q⁵ to the first-order energies A(q) of the three
spirals, and the fit passes through all three points. To estimate its error, MDAPY also
fits D q + c q³, once to the first two spirals and once to all three. `error` is the
largest change of D between the fits. If the tensor with the symmetry of the crystal
deviates more than this from the slopes of the spirals, `error` is this deviation.

How large the cubic term is depends on the material and on the range of q, and only
several q can show it. This is why there are three spirals. In
[FeGe](verification.md#fege), the cubic term is 2 % of D q at the first spiral (0.11 1/Å)
and about 15 % at the third (0.34 1/Å). If `error` is not small compared with D, use more
k-points along the spirals.

**The helix.** In a B20 crystal, the energy is lowest at the wave vector −D/2S, and the
helix has the pitch 4πS/|D|. Do not take this as a prediction. For FeGe, calculations of
this kind result in [1000 to 1560 Å](verification.md#fege), while the measured pitch is
700 Å.

**Energies of single spirals.** `spiral_energies(system, calculator, q, spin_orbit=True)`
computes spirals that you choose; **q**/2 of each must be a k-point. Besides the energies,
the `SpiralEnergies` that it returns contains two arrays in meV per magnetic atom: `dmi`,
(Q, 3) float64, the first-order energy for moments that turn about x, y and z, and
`dmi_atoms`, (Q, N, 3) float64, the contribution from the spin-orbit coupling of each
atom.

## Errors

`spiralization` raises `InvalidParameter` when:

- the symmetry of the crystal forbids the interaction, for example inversion symmetry;
- there are fewer than 12 k-points along the spirals;
- `mesh` is not a multiple of the k-points along the spirals.

`spiral_energies` with `spin_orbit=True` raises it when **q**/2 is not a k-point.

`spiralization`, and `spiral_energies` with `spin_orbit=True`, also raise it when no
pseudopotential is fully relativistic. Both functions raise it for everything that [spin
spirals](exchange.md#errors) do not support: ultrasoft and PAW pseudopotentials, a
calculator with `spin_orbit`, DFT+U, `"r2scan"`, `"hse"`, mixed precision, constrained
moments, `total_magnetization` and `relax_moments`.

They raise `CalculationFailed` when a spiral does not converge, or when a band does not
converge on the k-points for the spin-orbit coupling.

## Definition

A fully relativistic norm-conserving pseudopotential can be split exactly into a part that
is the same for both spins and the spin-orbit coupling. In terms of the parts $V_{l\pm}$
with j = l ± 1/2,

$$
V = \sum_l \frac{(l+1) V_{l+} + l V_{l-}}{2l+1}
  + \sum_l \frac{2}{2l+1} \left( V_{l+} - V_{l-} \right) \mathbf L \cdot \mathbf S .
$$

The self-consistent calculation of the spiral uses the first sum. (Without `spin_orbit`,
the calculator otherwise averages each pair of projectors into one, which is close to this
sum but not equal to it.) Of the second sum, only L<sub>n</sub>S<sub>n</sub>, along the
axis of the moments, contributes in first order. The other components turn with the spiral
and cancel over the crystal. By the Hellmann–Feynman theorem, the free energy changes by
the expectation value of this term in the bands without it:

$$
E(\mathbf n, \mathbf q) = \mathbf n \cdot \mathbf A(\mathbf q), \qquad
A_a(\mathbf q) = \sum_{\mathbf k b} f_{\mathbf k b}
\langle \psi_{\mathbf k b} | \textstyle\sum_l \frac{2}{2l+1} (V_{l+} - V_{l-}) L_a S_z | \psi_{\mathbf k b} \rangle ,
$$

where S<sub>z</sub> is along the axis in the frame of the spins. One self-consistent
calculation is therefore enough for every axis **n**. The phases between the magnetic
atoms of a cell come from the self-consistent calculation of the spiral; they are not
fixed at **q** · **x**.

**A** is odd in **q**, and D is its slope at zero. For a unit magnetization **e**(**r**)
that varies slowly, the energy density is

$$
w = \sum_{aj} \frac{D_{aj}}{V} \left( \mathbf e \times \partial_j \mathbf e \right)_a ,
$$

which in a B20 crystal is −(D/V) **e** · (∇ × **e**). D here thus has the opposite sign of
the D in the common form w = D **e** · (∇ × **e**). A negative D favors the right-handed
helix.

**This is a first-order method.** It is valid when the spin-orbit coupling is weak
compared with the exchange splitting. In a test crystal of iron and platinum, the result
is [7 to 18 % larger](verification.md#the-supercell-with-the-whole-coupling) than in a
supercell with the full coupling. For FeGe, this difference is not known. MDAPY does not
compute the second order, the interactions D<sub>ij</sub> between pairs of atoms, or the
tilt of the moments of the sublattices out of the plane of the spiral.

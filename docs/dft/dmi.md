# Dzyaloshinskii–Moriya interaction

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#dzyaloshinskiimoriya-interaction)</p>

In a ferromagnet without inversion symmetry, spin-orbit coupling favours one sense of
rotation of the moments over the other: the Dzyaloshinskii–Moriya interaction
([Dzyaloshinsky 1958](../reference/references.md#dzyaloshinsky1958),
[Moriya 1960](../reference/references.md#moriya1960)). It makes the long helices and the
skyrmions of the B20 crystals and of thin films. `spiralization` gives it for slowly
varying moments, from flat [spin spirals](spin-spirals.md) of small wave vector and the
first order of the spin-orbit coupling on them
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
| `system` | System | | the cell, with any number of magnetic atoms |
| `calculator` | DFT | | the calculator of the ferromagnet, with `magmoms`, without `spin_spiral` and `spin_orbit`; fully relativistic norm-conserving pseudopotentials |
| `mesh` | int32 or (3,) int32 | the k-points of the calculator | the k-points of the spin-orbit coupling along each reciprocal lattice vector, in one pass at the density of each spiral |
| `log` | str, path or stream | None | one flushed line per spiral, the ferromagnet first: its wave vector, energy, moment, steps and first order |

The function chooses the spirals. They run along as few reciprocal lattice vectors as the
symmetry of the crystal needs for the whole tensor: one in a cubic crystal or in a film of
threefold or fourfold symmetry. Of equal ones it takes the vector with the most
k-points. Along a vector with N k-points the wave vectors are 2/N, 4/N and 6/N of it, so N sets how
small q is; it is at least 12. An elongated mesh, as in the example, gives a small q
with few k-points.

**q**/2 is then a k-point. The two spins of a spiral lie at **k** − **q**/2 and
**k** + **q**/2. Unless those are one set of points, their sums differ even in a crystal
without moments, by an amount linear in q that looks like the interaction. For that it is enough
that **q** is a k-point; with **q**/2 one, the set is also the mesh of the ferromagnet, so
that the energies of the spirals compare with its energy.

Three numbers need convergence, and `error` holds none of them:

- **The k-points of the spin-orbit coupling**, `mesh`. This is the slowest one in a metal.
  `mesh` is a multiple of the k-points of the calculator along the spirals and free along the
  other vectors. A pass costs a few steps of a field, so that a dense mesh costs little.
- **The k-points of the field**, `kpoints` of the calculator. The interaction is of first
  order in what the field lacks, unlike the energy, so its error stays however dense
  `mesh` is. Compare two field meshes at one `mesh`.
- **The smearing and the tolerance.** Take 1e-8 eV for the tolerance. With a wide smearing
  give more `bands`: a highest band that still holds electrons may be one of a pair of spins,
  whose other half is left out. A warning comes above 1e-4 of a full band.

`spirals` gives the first order on both meshes, `dmi_x` and `field_x`, which shows at once
how far the k-points are from converged.

## Results

`spiralization` returns a `Spiralization`, whose arrays are read-only:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `tensor` | (3, 3) float64 | meV Å per cell | D: a spiral of small **q** whose moments turn about the unit vector **n** has the energy **n** · D **q** per cell |
| `density` | (3, 3) float64 | mJ/m² | D over the volume of the cell |
| `error` | float64 | meV Å per cell | the error of the fit in q |
| `stiffness` | (3, 3) float64 or None | meV Å² per cell | S of the energy **q** · S **q** of flat spirals without spin-orbit coupling; None where the directions of the spirals do not determine it |
| `spirals` | polars.DataFrame | | one row per spiral: `q1`, `q2`, `q3` (fractions), `qx`, `qy`, `qz` (1/Å), `energy` (meV per cell, without spin-orbit coupling, against the ferromagnet), `dmi_x`, `dmi_y`, `dmi_z` (meV per cell, the first order for moments that turn about x, y, z), `field_x`, `field_y`, `field_z` (the same on the k-points of the field), `moment` (Bohr magneton, the largest of the spheres) and `iterations` |
| `mesh` | (3,) int32 | | the k-points of the spin-orbit coupling |
| `field_mesh` | (3,) int32 | | those of the fields |

The rows of the tensors are the axis **n**, the columns the direction of **q**. The
moments turn counterclockwise about **n** as **r** advances along **q**. The tensor has the
symmetry of the crystal: D times the unit matrix in a B20 crystal, D<sub>xy</sub> =
−D<sub>yx</sub> alone in a film of symmetry 3m or 4mm with its normal along z. The mirror image of
a crystal has the opposite sign.

**The fit.** The first order A(q) of the three spirals is fitted by D q + c q³ + e q⁵, which goes
through all three. `error` is the largest change of D to the fits of D q + c q³ to the
first two spirals and to all three, or what the symmetric tensor misses of the energies if
that is more. How large the cubic term is depends on the material and on the range of q: in
[FeGe](verification.md#fege) it is 2 % of D q at the first spiral, 0.11 1/Å, and about 15 % at the third, 0.34 1/Å.
Only several q show it, which is why there are three spirals. When `error` is not small
against D, take more k-points along the spirals.

The wave vector of least energy is −D/2S in a B20 crystal, and the pitch of its helix
4πS/|D|. Do not take it for a prediction: for FeGe, calculations of this kind give
[1000 to 1560 Å](verification.md#fege), and 700 Å is measured.

`spiral_energies(system, calculator, q, spin_orbit=True)` is the step below: beside the
energies its `SpiralEnergies` holds `dmi`, (Q, 3) float64, the first order for moments
that turn about x, y and z in meV per magnetic atom, and `dmi_atoms`, (Q, N, 3) float64, the part
of the spin-orbit coupling of each atom. **q**/2 of every spiral must be a k-point.

## Errors

`spiralization` raises `InvalidParameter` when the symmetry of the crystal leaves no such
interaction, as with inversion, when the k-points along the spirals are fewer than 12, and when
`mesh` is not a multiple of them there. `spiral_energies` with `spin_orbit` raises it for a **q**
whose half is not a k-point. Both raise it without a fully relativistic pseudopotential,
and for what [spirals](exchange.md#errors) do not take: ultrasoft and PAW pseudopotentials,
DFT+U, `"r2scan"`, `"hse"`, mixed precision and constrained moments. A band of the pass that does
not converge raises `CalculationFailed`.

## Definition

A fully relativistic norm-conserving pseudopotential is, exactly, a part alike on both
spins and the spin-orbit coupling. For each l, with the projectors of j = l ± 1/2,

$$
V = \sum_l \frac{(l+1) V_{l+} + l V_{l-}}{2l+1}
  + \sum_l \frac{2}{2l+1} \left( V_{l+} - V_{l-} \right) \mathbf L \cdot \mathbf S .
$$

The self-consistent field of the spiral takes the first part. (The calculator without
`spin_orbit` takes one averaged projector for each pair instead, close to it but not equal.)
Of the second part only L<sub>n</sub>S<sub>n</sub>, along the axis of the moments, has a
first order: the others turn with the spiral and cancel over the crystal. By the theorem
of Hellmann and Feynman the free energy changes by its expectation value in the bands
without it,

$$
E(\mathbf n, \mathbf q) = \mathbf n \cdot \mathbf A(\mathbf q), \qquad
A_a(\mathbf q) = \sum_{\mathbf k b} f_{\mathbf k b}
\langle \psi_{\mathbf k b} | \textstyle\sum_l \frac{2}{2l+1} (V_{l+} - V_{l-}) L_a S_z | \psi_{\mathbf k b} \rangle ,
$$

with S<sub>z</sub> along the axis in the frame of the spins. One field thus gives the energy for every axis **n**.
The phases between the magnetic atoms of a cell are those that the field of the spiral
finds, not held at **q** · **x**. **A** is odd in **q**, and D is its slope at zero. For a slowly
varying unit magnetization **e**(**r**) the energy density is

$$
w = \sum_{aj} \frac{D_{aj}}{V} \left( \mathbf e \times \partial_j \mathbf e \right)_a ,
$$

in a B20 crystal −(D/V) **e** · (∇ × **e**): the D of the usual w = D **e** · (∇ × **e**) has the
opposite sign. A negative D favours the right-handed helix.

**This is a first-order method.** It holds where the spin-orbit coupling is weak against
the exchange splitting. In a test crystal of iron and platinum it is
[7 to 18 % larger](verification.md#the-supercell-with-the-whole-coupling) than a supercell
with the whole coupling; for FeGe the difference is not measured. Not computed are the
second order, the interactions D<sub>ij</sub> between pairs of atoms, and the tilt of the
moments of the sublattices out of the plane of the spiral.

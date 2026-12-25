# Exchange interactions

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md#exchange-interactions)</p>

`exchange` turns the moments of a ferromagnet into flat [spin spirals](spin-spirals.md)
on a mesh of wave vectors through Γ. From their energies it gives the exchange
interactions J between an atom and each star of its neighbours, the stiffness of the
spin waves, and the Curie temperature in the mean field and the random phase
approximations. Each spiral costs one self-consistent field of the cell of one atom.
Exchange interactions this way are those of the classical Heisenberg model that the
spirals map out. They are what a spin-lattice model or Monte Carlo of the magnet takes as
input:

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.properties.magnetism import exchange
from mdapy.visualization import plot

# bcc iron in its primitive cell of one atom
a = 2.84  # Å
cell = a / 2 * np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
iron = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])
dft = DFT(1200.0, kpoints=(16, 16, 16), smearing="gaussian", sigma=0.1,
          tolerance=1e-8, magmoms={"Fe": 2.2}, pseudopotentials="pseudo-dojo")  # fmt: skip
result = exchange(iron, dft, mesh=8, log="exchange.log")

print(result.shells.head(4))  # J of the first four stars, meV
print(result.stiffness[0, 0], "meV Å²")
print(result.curie_mean_field, result.curie_rpa, "K")

# the spin waves along Γ-H-N-Γ-P
path = np.array(
    [[0, 0, 0], [-0.5, 0.5, 0.5], [0, 0, 0.5], [0, 0, 0], [0.25, 0.25, 0.25]]
)
steps = np.linspace(0.0, 1.0, 41)[:, None]
q = np.concatenate([p + steps * (r - p) for p, r in zip(path[:-1], path[1:])])
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.magnons(q))
    ax.set_xticks(41 * np.arange(5) - [0, 0, 0, 0, 1], ["Γ", "H", "N", "Γ", "P"])
    ax.set_ylabel("spin-wave energy (meV)")
    plot.save(fig, "images/exchange-iron", formats=("png",))
```

![Spin waves of iron](images/exchange-iron.png)

*Spin waves of bcc iron with PBE from flat spirals on a mesh of 8 × 8 × 8 wave
vectors, the energies of the mesh interpolated by the exchange interactions. Towards H
the moments of the spirals shrink (see [Results](#results)), and the energies there
are those of the spirals, not of spin waves that could be measured.*

| Name | Type | Default | Meaning |
|---|---|---|---|
| `system` | System | | the primitive cell, with one magnetic atom |
| `calculator` | DFT | | the calculator of the ferromagnet, `magmoms` of numbers or vectors, without `spin_spiral` |
| `mesh` | int32 or (3,) int32 | | wave vectors of the spirals along each reciprocal lattice vector, a mesh through Γ |
| `stiffness` | bool | True | spirals of small q too, for the spin-wave stiffness |
| `log` | str, path or stream | None | one flushed line per spiral, the ferromagnet first: its wave vector, energy, moment and steps |

Every spiral keeps the size of the moment of `magmoms` and turns it in the plane normal
to z. The ferromagnet runs first, as spinors with the moment in that plane, so that it
and the spirals have the same bands and the same exchange and correlation. All run on
one density cutoff, that of the longest spiral, without symmetry and from cold. The
other settings are those of the calculator, which keeps them afterwards.

The mesh of k-points must be an even multiple of the mesh of spirals along each vector,
such as 16 for a mesh of 8. Then half of every spiral's wave vector is a k-point, and
each spiral samples the same states as the ferromagnet. The energies of spirals are
milli-electronvolts per atom and need meshes as dense as an anisotropy does. Only the
spirals that the operations of the crystal do not relate run: 29 of the 512 of an
8 × 8 × 8 mesh of bcc.

With `stiffness`, spirals of small q are added along the directions the operations of
the crystal do not relate: [100] and [110] in a cubic crystal. Six spirals per
direction, up to 0.15 of the shortest reciprocal lattice vector, give the stiffness
along it. The tensor is the symmetric one nearest to those of all the directions and
their images. In a cubic crystal it is a number, and the stiffness along [100] and [110]
should be the same: by how much they differ enters `stiffness_error`.

The two spins of a spiral of wave vector **q** lie at **k** − **q**/2 and
**k** + **q**/2. For the spirals of the mesh, **q**/2 is a k-point. Each spin then takes
the plane waves within the cutoff at its own wave vector, which over the mesh are those of
the ferromagnet, and the spiral is exactly that of its
[supercell](verification.md#spin-spirals). For the spirals of the stiffness **q**/2 is
not a k-point. Those plane waves would not be the ones of the ferromagnet, and the energy
would jump whenever one of them crosses the cutoff. Both spins there take the plane waves
of **k** itself, so that a spiral of any **q** has the plane waves and the k-points of
the ferromagnet, and its energy grows smoothly from it.

The energies of spirals are small differences. Give the field a tolerance of 1e-8 eV.
The stiffness also asks more of the cutoff than the exchange interactions do: with both
spins on the plane waves of **k**, what the plane waves lack of a converged energy
raises D. [How it was checked](verification.md#exchange-interactions) gives the numbers
for iron; raise `encut` until D no longer changes. It asks more of the k-points too: D
of iron is 216 meV Å² with 16³ k-points, 200 with 24³ and 201 with 32³, while J and the
Curie temperatures change by 2 % at most. `stiffness_error` is that of the fit and does not
hold what the k-points lack.

D is divided by the moment, which the norm-conserving iron of PseudoDojo has too large: D is 5 to 8 %
lower than with PAW. The energy of a spiral of eight planes of atoms
[hardly changes](verification.md#iron-with-other-pseudopotentials-and-with-elk); shorter ones, on which
J of the nearest neighbors and the Curie temperatures rest, were not compared.

## Results

`exchange` returns an `Exchange`, whose arrays are read-only:

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `spirals` | polars.DataFrame | | one row per spiral computed: `q1`, `q2`, `q3` (fractions), `qx`, `qy`, `qz` (1/Å), `energy` (meV per magnetic atom, against the ferromagnet), `moment` (Bohr magneton, the size of the moment of the sphere of the magnetic atom), `weight` (the part of the mesh its star holds, 0 off the mesh) and `iterations` |
| `shells` | polars.DataFrame | | one row per star of neighbours, nearest first: `n1`, `n2`, `n3` (int32, one vector of the star in lattice coordinates), `x`, `y`, `z` (Å), `distance` (Å), `count` (int32), `J` (meV), `pair_energy` (2 J, meV) and `inside` |
| `stiffness` | (3, 3) float64 or None | meV Å² | the spin-wave stiffness D: a spin wave of small **q** costs **q** · D **q** |
| `stiffness_error` | float64 or None | meV Å² | the largest change of D along a direction between fits of other ranges and orders, or what the tensor misses of D along a direction if that is more |
| `curie_mean_field` | float64 | K | the Curie temperature in the mean field approximation |
| `curie_rpa` | float64 or None | K | that in the random phase approximation; None, with a warning, when a spiral of the mesh, or the energy interpolated between them, lies at or below the ferromagnet |
| `moment` | float64 | Bohr magneton | the magnetization of the ferromagnet per magnetic atom |
| `moment_change` | float64 | | the largest change of the moment of the magnetic atom over the spirals of the mesh, a fraction of that of the ferromagnet |
| `mesh` | (3,) int32 | | the mesh of spirals |
| `cell` | (3, 3) float64 | Å | the rows of the cell |
| `vectors` | (V, 3) int32 | | every lattice vector of the stars, lattice coordinates |
| `couplings` | (V,) float64 | meV | the J of each |

`energy(q)` gives the energy of flat spirals of any wave vectors (fractions), in meV per
magnetic atom: exactly that of the mesh at its points, and interpolated through the
exchange interactions between them. `magnons(q)` gives the energies of the spin waves,
4 `energy(q)` / `moment`, in meV.

The exchange interactions come from the energies of the mesh by a Fourier sum. A mesh of
N wave vectors along a vector fixes the interactions within the supercell N times the
cell. Those beyond it fold onto the ones inside: J of a star is the sum of J over its
images by the vectors of that supercell. A star on the boundary of the Wigner–Seitz cell
of the supercell shares its J equally among its images and has `inside` False. The
folding keeps the sum of all J, which is the mean of the energies of the mesh and gives
the Curie temperature of the mean field: it changes little from one mesh to another,
1588 K on 4 × 4 × 4 and 1583 K on 8 × 8 × 8 spirals of iron. In
metals J falls off slowly and changes sign, so the J of the farther stars change with
the mesh. Compare two meshes, such as 6 and 8, before reading the third star or beyond.
The stiffness comes from its own spirals, not from the sum of J R², which does not
converge in metals.

The moments of the spirals relax in size. In iron with PBE the moment of the sphere falls
from 2.3 Bohr magnetons in the ferromagnet to 1.8 at N and 1.3 at H. The exchange
interactions are then those of the energies of flat spirals whose moments relax
([Rosengaard and Johansson (1997)](../reference/references.md#rosengaard1997) took
theirs from spirals of the DFT too), and not those of small turns of the moments of the
ferromagnet, which the method of Green functions of
[Pajda et al. (2001)](../reference/references.md#pajda2001) gives. `moment_change` says by how much, and a
warning comes above 10 %.

`spiral_energies(system, calculator, q)` is the step below: the energies of flat spirals
of any wave vectors, fractions of the reciprocal lattice vectors, against the
ferromagnet. Its cell may hold several magnetic atoms, each turned by 2π **q** · **x**
at its position **x**. A spiral whose **q**/2 is a k-point has each spin on its own
plane waves, any other both spins on those of **k**, as above. It returns a
`SpiralEnergies` with `waves`, `cartesian` (1/Å), `energies` (meV per magnetic atom),
`moments` (the size of each atom's moment in each spiral, Bohr magneton), `ferromagnet`
(those of the ferromagnet), `magnetization` (per magnetic atom), `magnetic` (bool, the
atoms given a moment) and `iterations`.

## Errors

`exchange` and `spiral_energies` raise `InvalidParameter` for a calculator other than
the DFT and for settings that spirals do not take: spin-orbit coupling, DFT+U,
`"r2scan"`, `"hse"`, ultrasoft or PAW pseudopotentials, mixed precision, constrained
or relaxed moments. They raise it also without `magmoms` and for wave vectors that are
not (Q, 3). `exchange` also raises it for a cell with no magnetic atom or more than one,
a mesh that is not one or three positive integers (not all 1), and k-points that are not
an even multiple of the mesh. A spiral that does not converge raises
`CalculationFailed`. A warning comes when a spiral lies below the ferromagnet: the
ferromagnet is then not the ground state of the spirals, and the random phase
approximation gives no Curie temperature. Another comes when only the energy interpolated
between the spirals of the mesh falls below it: try a finer mesh.

## Definition

The model is the classical Heisenberg model over the unit vectors **e** of the moments,
every pair counted twice and the moments inside J, J > 0 ferromagnetic
([Pajda et al. (2001)](../reference/references.md#pajda2001)):

$$
H = -\sum_{i \neq j} J_{ij}\, \mathbf e_i \cdot \mathbf e_j .
$$

The energy of one pair is 2J. A flat spiral of wave vector **q** costs, per magnetic
atom,

$$
\Delta E(\mathbf q) = J(0) - J(\mathbf q), \qquad
J(\mathbf q) = \sum_{\mathbf R \neq 0} J(\mathbf R) \cos(\mathbf q \cdot \mathbf R),
$$

and on a mesh of $N_q$ wave vectors the interactions are

$$
J(\mathbf R) = -\frac{1}{N_q} \sum_{\mathbf q} \Delta E(\mathbf q) \cos(\mathbf q \cdot \mathbf R),
\quad \mathbf R \neq 0 .
$$

A spin wave costs $\hbar\omega(\mathbf q) = 4\,\Delta E(\mathbf q) / m$ with $m$ the moment
in Bohr magnetons ([Halilov et al. (1998)](../reference/references.md#halilov1998)), and
$\hbar\omega = \mathbf q \cdot D\, \mathbf q$ at small q. D along each direction is the
fit of $D q^2 + b q^4 + c q^6$ to the six spirals along it. The Curie temperatures are
those of classical spins:

$$
k_B T_C^{\mathrm{MFA}} = \frac{2}{3} \bigl\langle \Delta E(\mathbf q) \bigr\rangle, \qquad
k_B T_C^{\mathrm{RPA}} = \frac{2}{3} \Bigl\langle \frac{1}{\Delta E(\mathbf q)} \Bigr\rangle^{-1},
$$

with means over the Brillouin zone. The first is the mean of the spirals of the mesh. For
the second, ΔE is interpolated onto meshes of 32, 64 and 128 wave vectors along each
vector, off Γ, and extrapolated to the infinite mesh. Several magnetic atoms per cell,
cones, and moments held at a fixed size are not computed. Neither are corrections to the
Curie temperature beyond the random phase approximation. The
[Dzyaloshinskii–Moriya interaction](dmi.md) of spin-orbit coupling has its own page.

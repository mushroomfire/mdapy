# Phonons

`mdapy.properties.phonons.phonons(system, calculator, *, supercell=None,
displacement=0.01, symmetry=None)` gives the harmonic vibrations of a crystal from the
forces on atoms displaced in a supercell: frequencies and polarization
vectors at any wave vector, band structures, densities of states and the
thermodynamic properties of the vibrations.

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize

crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)  # one atom
result = phonons(cell, potential)

result.frequencies([0.5, 0.5, 0.5])  # THz at X
bands = result.band_structure("fcc")  # Γ–X–U|K–Γ–L–W–X
bands = result.band_structure("auto", connected=True)  # any crystal, with seekpath
dos = result.dos(20)  # states per THz per atom
thermal = result.thermal([100, 300, 600])  # F, E, S, C_V per atom

from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.band_structure(bands, ax=left)
    plot.phonon_dos(dos, ax=right)
    plot.save(fig, "images/phonons", formats=("png",))
```

![Phonons of copper](images/phonons.png)

*The phonon dispersion of copper along Γ–X–U|K–Γ–L–W–X with the EAM potential,
and the density of states beside it.*

!!! warning "Relax the crystal first"
    The force constants are those of the atoms where they are. Relax the
    positions and the box first, as above: forces left on the atoms, or a
    stress on the box, change the frequencies, and a crystal away from a
    minimum of the energy can have imaginary frequencies.

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the cell of the crystal, periodic in every direction, or of a [sheet](sheets.md), with an `element` or a `mass` column; best its primitive cell |
| `calculator` | `Calculator` | | | computes the forces |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | repeats of the cell along its vectors, or the integer matrix whose rows times the vectors of the cell are the vectors of the supercell; by default the supercell nearest a cube that is at least twice the cutoff of the calculator thick in every direction |
| `displacement` | float64 | 0.01 | Å | the displacement $\Delta$ of the atoms |
| `symmetry` | bool or `None` | `None` | | move only the atoms and along the axes that symmetry does not relate to others, with the symmetry operations of the crystal, found by [spglib](../analysis/space-group.md): `True` or `False`; the default `None` means `True` |

The calculator computes the forces on the supercell six times for each
atom of the cell, so the primitive cell is the cheapest: one atom of fcc
copper takes 6 computations, its cubic cell of four atoms 24. With the
symmetry of the cell, through the operations that map the supercell onto
itself, one atom of each set of equivalent atoms moves, along the fewest
axes whose images under the operations that keep it in place span space, and by $-\Delta$ only where no such operation turns the axis around:
fcc and bcc take one computation, cubic cell or primitive cell, hcp 2 and
L1<sub>2</sub> 3; the forces of the other displacements are images of
these. The force constants are the same to rounding where the operations
turn axes onto axes, as in cubic crystals; where they turn them by 60°, as
in hcp, they differ by the error of the finite differences, of the order of
$\Delta^2$. A crystal without symmetry, such as a special quasirandom
structure, gains nothing. The default
supercell is built from the cell whatever its shape: the primitive cell of
fcc gives a cube of 4 × 4 × 4 cubic cells for a cutoff of 5.5 Å, the same
supercell as the cubic cell gives. The force constants of a supercell reach
half across it; the default supercell takes in the interactions within the
cutoff, while many-body interactions such as EAM reach twice as far, so a
larger supercell may change the frequencies a little.

With the calculator [`DFT`](../dft/dft.md) the same force constants come without
a supercell, from the response of the electrons to displacements of each wave vector
that the supercell repeats:
[`ElectronicStructure.phonons`](../dft/dfpt.md).

**Magnetic moments and masses.** An operation of the symmetry must take each atom to one of
the same moment, given by the column `magmoms` of the system or by the `magmoms` of
[`DFT`](../dft/dft.md): a cubic antiferromagnet of layers is tetragonal. Where the moments are
vectors, or `DFT` has `spin_orbit=True`, only the translations between atoms of equal moments
are used, since a rotation would have to turn the moments too, and the computation takes
longer. The cell of the phonons gets the moments of `DFT` as its column `magmoms`. Different
masses of one element, in a column `mass`, leave the symmetry of the force constants as it is,
and count for that of the group velocities.

`primitive_cell(system, *, tolerance=1e-4)` gives the smallest cell of a
crystal: the atoms of one primitive cell, in a box of short lattice vectors
of the crystal with the same origin. Atoms are alike when they have the
same element, type, mass and magnetic moment (`magmoms`); `tolerance` is how far in Å an atom may be
from the image of another. A box that is already primitive comes back as
it is.

## Results

`phonons` returns a `Phonons`. Wave vectors are in units of the reciprocal
lattice vectors of the cell: $\mathbf q = (h, k, l)$ is
$h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$, where $\mathbf b_j$ are the reciprocal
lattice vectors of the lattice vectors $\mathbf a_i$ of the cell,
$\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$, with $\delta_{ij}$ 1 for $i = j$ and 0
otherwise.

| Attribute or method | Type | Meaning |
|---|---|---|
| `cell` | `System` | the crystal whose vibrations these are |
| `supercell` | (3, 3) int64 | matrix of the supercell; read-only |
| `force_constants` | (n, nS, 3, 3) float64 | force constants $\Phi$ in eV/Å² between each atom of the cell and each atom of the supercell (S cells, the cell itself first); read-only; [`ForceConstants`](force-constants.md) writes them for phonopy |
| `frequencies(q, *, direction=None)` | (3n,) or (K, 3n) float64 | frequencies in THz at one or K wave vectors, ascending; imaginary ones negative; with the non-analytic correction, at Γ those of the direction from which it is approached |
| `modes(q)` | tuple of float64 and complex128 arrays | the frequencies, and the (3n, n, 3) or (K, 3n, n, 3) complex polarization vector of each mode |
| `infrared_intensities(born_charges)` | (3n,) float64 | the infrared intensity of each mode at Γ in e²/amu, in the order of the frequencies ([below](#results)) |
| `group_velocities(q, *, symmetry=None)` | (3n, 3) or (K, 3n, 3) float64 | the group velocity of each mode in Å/ps (THz Å), in the order of the frequencies |
| `band_structure(path, *, points=51, connected=False)` | `BandStructure` | the frequencies along a path |
| `dos(mesh=20, *, frequencies=None, sigma=None, projected=False)` | `PhononDOS` | the density of states |
| `thermal(temperatures, *, mesh=20)` | `ThermalProperties` | the thermodynamic properties of the vibrations |
| `gruneisen(q, *, smaller, larger)` | (3n,) or (K, 3n) float64 | the mode Grüneisen parameters, from the phonons at a smaller and a larger volume |
| `thermal_displacements(temperatures, *, mesh=20)` | (T, n, 3, 3) float64 | the mean products of the displacements of each atom of the cell along each pair of axes, in Å² |
| `with_dielectric(epsilon, born_charges)` | `Phonons` | the same phonons of a polar crystal with the non-analytic correction ([below](#results)) |
| `epsilon`, `born_charges` | (3, 3) and (n, 3, 3) float64 or `None` | the dielectric tensor and the Born effective charges of the correction |

**Polar crystals.** In an ionic crystal the long-range Coulomb forces of the atoms that
move make the dynamical matrix depend on the direction from which **q** reaches Γ: the
longitudinal optical modes, whose atoms move along **q**, rise above the transverse ones
(LO-TO splitting), which forces of a finite supercell cannot hold. `with_dielectric` adds
them from the Born effective charges and the high-frequency dielectric tensor, as
phonopy's default does ([Gonze and Lee 1997](../reference/references.md#gonze1997)):
the dipole-dipole forces, summed over the reciprocal lattice, are taken out of the force
constants at the wave vectors of the supercell and put back at every **q**, so that the
dynamical matrix stays that of the force constants at those wave vectors. The charges
and the tensor come from MDAPY's
[DFT](../dft/electronic-structure.md#results) (`ElectronicStructure.dielectric`) or any code:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import phonons, primitive_cell

cell = primitive_cell(build_crystal("zincblende", 4.36, elements=["Si", "C"]))
dft = DFT(800.0, kspacing=0.2, smearing="fixed")
response = electronic_structure(cell, dft).dielectric(10)
polar = phonons(cell, dft, supercell=3).with_dielectric(
    response.epsilon, response.born_charges
)
bands = polar.band_structure("auto")  # at Γ each line its own direction
polar.frequencies([0, 0, 0])  # the transverse modes alone
polar.frequencies([0, 0, 0], direction=[1, 0, 0])  # LO along a*
```

At Γ itself the frequencies depend on the direction: `frequencies` without `direction`
gives the transverse ones and the longitudinal acoustic ones of the force constants,
with it those approached from that direction; a band structure takes the direction of
each of its lines, so that Γ between two lines can show two sets. The group velocities
take the derivative of the correction too. The charges must add up to zero over the
cell (the acoustic sum rule), the atoms in the order of the cell.

Of a [sheet](sheets.md) the dipoles are those of a sheet in vacuum, which screens them
by itself alone: the longitudinal optical modes rise above the transverse ones linearly
with |**q**| from Γ, where the two meet whatever the direction, as Quantum ESPRESSO's
`matdyn.x` with `loto_2d` gives them
([Sohier et al. 2017](../reference/references.md#sohier2017)). `epsilon` is then the
dielectric tensor of the sheet in a box periodic in every direction with the vectors of
the box of the sheet, as a DFT calculation of that periodic box gives it: its components
in the plane, less 1, times half the height of the box, are the screening length of the
sheet, which does not depend on the height. Of it and of the charges only what belongs
to fields in the plane counts. The supercell's forces hold the sheets above and below
less as the vacuum is thicker: a vacuum at least as thick as the supercell is wide keeps
them small.

**Infrared intensities.** Light excites the modes at Γ that change the dipole of the
cell. `infrared_intensities` gives the strength of each from the Born effective charges,
with `polar` and `response` from above:

<!-- skip-test -->
```python
frequencies = polar.frequencies([0, 0, 0])  # THz
intensities = polar.infrared_intensities(response.born_charges)  # e²/amu
```

One e²/amu is 974.9 km/mol, the unit of molecular spectra. The modes are the transverse
ones, whose frequencies infrared absorption shows. Of modes of one frequency only the sum
of the intensities has a meaning. The translations have none when the charges add up to
zero over the cell; what they show is the error of that sum.

**Group velocities.** The velocity of a mode is the derivative of its angular
frequency with respect to the wave vector, from the derivative of the dynamical
matrix. Modes of the same frequency, within 1e-4 THz, share a space in which any basis
is as good; their velocities are those of the basis in which the derivative of the
dynamical matrix along the direction (1, 2, 3) is diagonal, as in
[phonopy](https://phonopy.github.io/phonopy/). With `symmetry`, the velocities are
averaged over the rotations of the crystal, found by spglib, that keep the wave vector
itself, which makes those of such modes keep the symmetry of the crystal. Modes below
1e-4 THz, the translations at Γ, have none.

<!-- skip-test -->
```python
result.group_velocities([0.25, 0, 0.25])  # (3, 3) Å/ps
```

**Band structures.** `path` is one of:

- `"auto"`: the standard path of the crystal from its symmetry, any crystal
  in any orientation, by
  [seekpath](https://seekpath.readthedocs.io)
  ([Hinuma et al. (2017)](../reference/references.md#hinuma2017)); its
  special points are turned into wave vectors of the cell;
- `"sc"`, `"fcc"`, `"bcc"` or `"hexagonal"`: the standard path of that
  lattice, that of [Setyawan and Curtarolo (2010)](../reference/references.md#setyawan2010)
  for sc, bcc and hexagonal and that of seekpath for fcc, for a cell with the axes of its conventional cell along
  x, y and z, or with a along x and c along z, as `build_crystal` makes
  them;
- the sections of a path by hand, each a list of labeled wave vectors
  joined by straight lines, `[[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))], ...]`,
  each wave vector in the reciprocal vectors of the cell given. These depend on the
  cell: in the primitive cell of an fcc lattice from `primitive_cell` X is
  (0.5, 0.5, 0.5), not the
  (0.5, 0, 0.5) of textbooks, whose primitive vectors differ, so a path copied from
  a table may be wrong; the named paths are right for any cell in the orientation
  `build_crystal` gives, primitive or not.

`points` is the number of wave vectors on each line. The frequencies are
ascending at each wave vector, so that two branches that cross swap
columns there; with `connected`, each column follows one branch through
crossings, by its polarization vector from one wave vector to the next. At
points where several branches have the same frequency, as at the special
points, their polarization vectors mix, so each branch is followed past
them by the vector it had before; at the start of a section, branches of
the same frequency are told apart by their order at the next wave vector.

| Attribute | Type | Meaning |
|---|---|---|
| `q` | (P, 3) float64 | the wave vectors |
| `distances` | (P,) float64 | their distance along the path in 1/Å |
| `frequencies` | (P, 3n) float64 | frequencies in THz, ascending, or a branch in each column when connected |
| `labels` | tuple of (float64, str) | the distance and label of each special point; where the path breaks, the two labels join, as in `"U\|K"` |
| `write(path)` | | writes the band structure as phonopy writes `band.dat` |

`BandStructure.write` writes the format of phonopy's `band.dat`: the
distances of the ends of the lines, then each branch line by line, the
distances without the factor 2π as phonopy has them; files of MDAPY and of
phonopy, from a calculation with VASP for example, plot the same way.
`read_band_structure(path)` reads such a file into a `BandStructure`, its
distances with the factor 2π, without the wave vectors, which the file
does not hold. To draw a band structure of another calculation on one of
MDAPY's along the same path, its distances can be moved line by line onto
those of MDAPY, which differ as the lattice constants do:

<!-- skip-test -->
```python
import numpy as np
from mdapy.properties.phonons import read_band_structure

dft = read_band_structure("band.dat")  # from phonopy
ends = [d for d, _ in dft.labels]
x = np.interp(dft.distances, ends, [d for d, _ in bands.labels])
ax = plot.band_structure(bands)
ax.plot(x, dft.frequencies, color="k", lw=0.8)
```

**Densities of states.** The modes on a mesh through Γ of `mesh` wave
vectors along each reciprocal lattice vector give the density by the linear
tetrahedron method, or with a Gaussian of width `sigma` THz for each mode.
`frequencies` are where the density is given, by default 501 from 0 to a
little above the highest. Imaginary frequencies, of a crystal that is not
stable, show as negative ones, and the default frequencies then start a
little below the lowest. With `projected`, each atom of the cell has its
own part.

| Attribute | Type | Meaning |
|---|---|---|
| `frequencies` | (F,) float64 | frequencies in THz |
| `dos` | (F,) float64 | states per THz per atom, integrating to 3 |
| `projected` | (F, n) float64 or `None` | the density of each atom of the cell, each integrating to 3, whose mean is `dos` |

**Thermodynamic properties.** Sums over the modes on the mesh, per atom;
modes below 1e-3 THz, the translations of the crystal, are left out. A mode
of imaginary frequency has no harmonic free energy: along it the energy
falls, so the thermodynamic properties of a crystal with such modes do not
exist.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | the temperatures |
| `free_energy` | (T,) float64 | eV | the Helmholtz free energy $F$ of the vibrations, with the zero-point energy |
| `energy` | (T,) float64 | eV | their energy $E$, with the zero-point energy |
| `entropy` | (T,) float64 | eV/K | their entropy $S$ |
| `heat_capacity` | (T,) float64 | eV/K | their heat capacity at constant volume $C_V$ |

**Mode Grüneisen parameters.** How much the frequency of each mode falls as the
crystal grows, γ = −(V/ω) dω/dV, from the phonons of the same crystal at a smaller and a
larger volume, its atoms in the same order, such as the cell scaled by ±1 % of its
volume; the atoms of a crystal with free coordinates are relaxed at each volume first,
with the box fixed. The change of the dynamical matrix between the two volumes, over
that of the volume, gives dω/dV of each mode; modes of nearly the same frequency, their
squared frequencies closer than 1e-4 eV/(Å² amu) as phonopy takes them, are set apart in
the basis in which that change is diagonal. Modes below 1e-3 THz, the translations,
have none: NaN.

<!-- skip-test -->
```python
def scaled(cell, volume):
    s = volume ** (1 / 3)
    return cell.with_box(cell.box.matrix * s).with_columns(
        positions=cell["positions"] * s
    )


smaller = phonons(scaled(cell, 0.99), potential, supercell=result.supercell)
larger = phonons(scaled(cell, 1.01), potential, supercell=result.supercell)
result.gruneisen([0.5, 0.5, 0.5], smaller=smaller, larger=larger)  # at X
```

**Thermal displacements.** The mean products ⟨u<sub>α</sub>u<sub>β</sub>⟩ of the
displacements of each atom, with the zero point motion, by sums over the modes on the
mesh; modes below 1e-3 THz, the translations, are left out. The diagonal holds the mean
square displacements along x, y and z; the isotropic one is a third of the trace, and the
Debye–Waller factor of X-ray and neutron diffraction is B = 8π² ⟨u<sup>2</sup>⟩ along the
scattering vector. Copper with `EAM.zhou` at 300 K has a mean square displacement of 0.0067 Å² along each axis,
so B = 0.53 Å².

<!-- skip-test -->
```python
u = result.thermal_displacements([300.0], mesh=20)  # (1, n, 3, 3) Å²
isotropic = np.trace(u, axis1=2, axis2=3) / 3
```

## Errors

`phonons` raises `InvalidParameter` for a box that is neither periodic in every
direction nor that of a [sheet](sheets.md), or has no atoms, an atom with neither element nor mass, a
calculator that does not compute forces, a supercell that is not positive
integers or a matrix of integers with a positive determinant, and a
displacement that is not positive;
`primitive_cell` for a box that is not
periodic. `frequencies`, `modes`, `group_velocities` and `gruneisen` raise it for wave vectors that
are not three numbers each, `gruneisen` for phonons of other atoms or of volumes that are
not smaller and larger; `band_structure` for an unknown lattice, a cell that
is not that lattice in the standard orientation, a section of fewer than
two wave vectors, or fewer than two points; `dos`, `thermal` and `thermal_displacements` for a mesh or a `sigma` that is not
positive, and `thermal` and `thermal_displacements` for a negative temperature and for imaginary
frequencies below −0.01 THz on the mesh, which mean that the crystal is not
stable or the supercell is too small. `with_dielectric` raises `InvalidParameter` for a
tensor that is not (3, 3) or charges that are not (n, 3, 3), and `infrared_intensities`
for such charges.

## Definition

The force constants are central differences of the forces
$\mathbf F$ on the atoms $j$ of the supercell when atom $a$ of the first
cell moves by $\pm\Delta$ (`displacement`) along the Cartesian direction $\beta$:

$$
\Phi_{a\beta, j\gamma} = -\frac{F_{j\gamma}(+\Delta) - F_{j\gamma}(-\Delta)}{2\Delta},
$$

with $F_{j\gamma}(\pm\Delta)$ the component $\gamma$ of the force on atom $j$. They are
made symmetric, $\Phi_{a\beta,(b,\mathbf L)\gamma} = \Phi_{b\gamma,(a,-\mathbf L)\beta}$,
where $(b, \mathbf L)$ is the copy of atom $b$ of the cell in the cell shifted by the
lattice translation $\mathbf L$,
and summing to zero over $j$, so that moving the whole crystal costs no
energy. The dynamical matrix of the atoms $a$ and $b$ of the cell, of
masses $m_a$ and $m_b$, is

$$
D_{a\beta, b\gamma}(\mathbf q) = \frac{1}{\sqrt{m_a m_b}} \sum_{j \in b}
\Phi_{a\beta, j\gamma}\, \frac{1}{N_j} \sum_{\mathbf T}
e^{i\mathbf q\cdot(\mathbf r_j + \mathbf T - \mathbf r_a)},
$$

where $\mathbf q$ is the wave vector, $i$ the imaginary unit, $\mathbf r_a$ and
$\mathbf r_j$ the positions of the atoms, the sum runs over the atoms $j$ of the
supercell that are copies of $b$, and $\mathbf T$ over the $N_j$ translations of the
supercell that put $j$ nearest to $a$, all equally near
([Born and Huang (1954)](../reference/references.md#born1954)). Its
eigenvalues are $\omega^2$, with $\omega$ the angular frequency and $\nu = \omega/2\pi$
the frequency, which takes the sign of the eigenvalue; its eigenvectors $\mathbf e$
are the polarization vectors, so that atom $b$ in the cell at the lattice translation
$\mathbf R$ moves with the time $t$ as
$\mathbf e_b\, e^{i\mathbf q\cdot(\mathbf R + \mathbf r_b) - i\omega t}/\sqrt{m_b}$, with
$\mathbf e_b$ the three components of $\mathbf e$ of atom $b$.

The infrared intensity of the mode $s$ at Γ is

$$
I_s = \sum_\alpha \left| \sum_{a\beta} Z^*_{a,\alpha\beta}\,
\frac{e_{a\beta}(s)}{\sqrt{m_a}} \right|^2,
$$

$Z^*_{a,\alpha\beta}$ the change of the dipole of the cell along $\alpha$ as atom $a$
moves along $\beta$ ([Gonze and Lee (1997)](../reference/references.md#gonze1997)).

The density of states per atom of a cell of $n$ atoms, over $K$ wave
vectors, is

$$
g(\nu) = \frac{1}{Kn}\sum_{\mathbf q, s} \delta(\nu - \nu_{\mathbf q s}),
$$

where $\nu_{\mathbf q s}$ is the frequency of the branch $s$, one of $3n$, at the wave
vector $\mathbf q$ of the mesh, and $\delta$ the Dirac delta function, each delta function spread over the tetrahedra of the mesh between
the frequencies at their corners
([Blöchl et al. (1994)](../reference/references.md#blochl1994)), or a
Gaussian. The projected density of atom $a$ weighs each mode by
$|\mathbf e_a|^2$, over the corners of each tetrahedron.

The mode Grüneisen parameter of a mode of eigenvalue $\omega^2$ and polarization
$\mathbf e$ at the volume $V$ of the cell is

$$
\gamma = -\frac{V}{\omega}\frac{\partial \omega}{\partial V}
= -\frac{V}{2\omega^2}\, \mathbf e^\dagger \frac{D(V_+) - D(V_-)}{V_+ - V_-} \mathbf e ,
$$

where $D(V_-)$ and $D(V_+)$ are the dynamical matrices at the same wave vector of the
phonons `smaller` and `larger`, at the volumes $V_-$ and $V_+$, and $\mathbf e^\dagger$
is the conjugate transpose of $\mathbf e$.

The thermal displacements of atom $a$ are

$$
\langle u_{a\alpha} u_{a\beta} \rangle = \frac{1}{K m_a} \sum_{\mathbf q, s}
\frac{\hbar}{\omega_{\mathbf q s}}\left(n_{\mathbf q s} + \frac12\right)
\mathrm{Re}\, e_{a\alpha}(\mathbf q s)\, e^*_{a\beta}(\mathbf q s),
$$

the mean at the temperature $T$ of the products of the displacements $u_{a\alpha}$
and $u_{a\beta}$ of atom $a$ along the Cartesian directions $\alpha$ and $\beta$, where
$\hbar$ is the reduced Planck constant, $\omega_{\mathbf q s}$ the angular frequency of
the branch $s$ at $\mathbf q$, $n_{\mathbf q s} = 1/(e^{\hbar\omega_{\mathbf q s}/k_BT} - 1)$
its Bose–Einstein occupation, $k_B$ the Boltzmann constant, $e_{a\alpha}(\mathbf q s)$ the
component $\alpha$ of atom $a$ of its polarization, $e^*$ the complex conjugate and
$\mathrm{Re}$ the real part.

With $h$ the Planck constant, $k_B$ the Boltzmann constant and $x = h\nu/k_B T$ at
the temperature $T$, each mode of frequency $\nu$ adds to the free energy $F$, the
energy $E$, the entropy $S$ and the heat capacity at constant volume $C_V$

$$
F = \frac{h\nu}{2} + k_BT\ln(1 - e^{-x}),\quad
E = h\nu\left(\frac12 + \frac{1}{e^x - 1}\right),\quad
S = k_B\left[\frac{x}{e^x - 1} - \ln(1 - e^{-x})\right],\quad
C_V = k_B\frac{x^2 e^x}{(e^x - 1)^2},
$$

and the sums over the $3nK$ modes are divided by $nK$.

The non-analytic correction of a polar crystal, as phonopy's default (method `"gonze"`),
adds to the dynamical matrix, mass-weighted, the dipole-dipole term

$$
C_{ij}(\mathbf q) = \frac{4\pi e^2}{4\pi\varepsilon_0\,\Omega}\Big[\sum_{\mathbf G}
\frac{(\mathbf K \cdot Z_i)(\mathbf K \cdot Z_j)^{\mathsf T}}{\mathbf K\cdot\varepsilon\mathbf K}
e^{-\mathbf K\cdot\varepsilon\mathbf K/4\Lambda^2} e^{2\pi i \mathbf G\cdot(\mathbf r_i - \mathbf r_j)}
- \delta_{ij} \sum_{j'}\sum_{\mathbf G \ne 0} (\ldots)_{\mathbf q = 0}\Big],
\qquad \mathbf K = \mathbf q + \mathbf G,
$$

$Z_i$ the Born effective charge of atom $i$, $\varepsilon$ the dielectric tensor and
$\Omega$ the volume of the cell; the wave vectors here are without 2π. The sum runs over
the reciprocal lattice vectors in a sphere that holds about 300 of them, and Λ makes the
Gaussian 1e-10 at its surface; the term of **K** = 0 is
$\hat{\mathbf d}\hat{\mathbf d}^{\mathsf T}/\hat{\mathbf d}\cdot\varepsilon\hat{\mathbf d}$
of the direction $\hat{\mathbf d}$ of approach, or zero without one. The force constants
lose $C$ at the wave vectors of the supercell, each in the first Brillouin zone
(phonopy's choice among equivalent points on its boundary), before the Fourier sum.

Of a sheet of area $A$ the term is that of a sheet in vacuum screened by itself
([Sohier et al. 2017](../reference/references.md#sohier2017)),

$$
C_{ij}(\mathbf q) = \frac{4\pi^2 e^2}{4\pi\varepsilon_0\,A}\Big[\sum_{\mathbf G}
\frac{(\mathbf K \cdot Z_i)(\mathbf K \cdot Z_j)^{\mathsf T}}
{|\mathbf K| + 2\pi\,\mathbf K\cdot r\,\mathbf K}
e^{-|\mathbf K|^2/4\Lambda^2} e^{2\pi i \mathbf G\cdot(\mathbf r_i - \mathbf r_j)}
- \delta_{ij} \sum_{j'}\sum_{\mathbf G \ne 0} (\ldots)_{\mathbf q = 0}\Big],
\qquad r = \frac{c}{2}(\varepsilon_\parallel - 1),
$$

with $\mathbf G$ and $\mathbf K$ in the plane, in a circle that holds about 300 of the
vectors, $\varepsilon_\parallel$ the components in the plane of the dielectric tensor of
the periodic box of height $c$ and $r$ the screening length of the sheet. The term of
**K** = 0 is zero, so that Γ has no direction.

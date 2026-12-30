# Phonons

The atoms of a crystal vibrate around their places, and the vibrations travel through it as
waves, the phonons. `phonons` computes them in the harmonic approximation. It displaces
atoms in a supercell a little and takes the force constants from the forces that act on all
atoms. From these you get the frequencies at any wave vector, band structures, densities of
states and thermodynamic properties.

In this example, `potential` is an EAM potential of copper, but any
[calculator](../simulation/potentials/calculators.md) works:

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

*Left: phonon bands of copper along Γ–X–U|K–Γ–L–W–X with the EAM potential. Right: the
density of states at the same frequencies.*

!!! warning "Relax the crystal first"
    Relax the positions and the box before you compute phonons, as the example does. Forces
    left on the atoms or a stress on the box change the frequencies. In a crystal that is
    not at a minimum of the energy, some frequencies can be imaginary.

## Parameters

`phonons(system, calculator, *, supercell=None, displacement=0.01, symmetry=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the cell of the crystal, periodic in every direction, or the cell of a [sheet](sheets.md). It needs an `element` or a `mass` column. The primitive cell takes the least time |
| `calculator` | `Calculator` | | | computes the forces |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | how often to repeat the cell along its vectors, or an integer matrix. The rows of the matrix times the vectors of the cell are the vectors of the supercell. By default MDAPY takes a supercell close to a cube that is at least twice the cutoff of the calculator thick in every direction |
| `displacement` | float64 | 0.01 | Å | how far the atoms are displaced |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry operations of the crystal, found by [spglib](../analysis/space-group.md), to save displacements. `None` means `True` |

**Supercell.** The force constants reach half across the supercell. The default supercell
includes all direct interactions within the cutoff. In many-body potentials such as EAM, two
atoms also interact through the atoms between them, up to twice the cutoff. A larger
supercell may therefore change the frequencies a little. The shape of the cell does not
matter for the default supercell. With a cutoff of 5.5 Å, both the primitive cell and the
cubic cell of fcc copper give 4 × 4 × 4 cubic cells.

**Number of force calculations.** Without symmetry, MDAPY moves each atom of the cell
forward and back along x, y and z, which takes six calculations per atom. With symmetry it
moves only one of several equivalent atoms, along as few axes as possible, and skips the
move back where a symmetry operation reverses the axis. fcc and bcc then take one
calculation, hcp two and L1<sub>2</sub> three. A structure without symmetry, such as a
special quasirandom structure, gains nothing.

The force constants with and without symmetry agree to rounding when the operations turn the
axes x, y and z onto each other, as in cubic crystals. In crystals such as hcp, where they
turn by 60°, the two differ by the error of the finite differences, which is of the order of
the displacement squared.

**Magnetic moments.** A symmetry operation is used only if it takes every atom to one with
the same moment. The moments come from the column `magmoms` of the system or from the
`magmoms` of [`DFT`](../dft/dft.md). A cubic crystal with antiferromagnetic layers, for
example, is only tetragonal. If the moments are vectors, or if `DFT` has `spin_orbit=True`,
a rotation would have to turn the moments too. MDAPY then uses only the translations between
atoms with equal moments, and the calculation takes longer. The `cell` of the result has the
moments of `DFT` as its column `magmoms`.

**Masses.** Atoms of one element may have different masses in the column `mass`. The force
constants do not depend on them and keep their symmetry. The symmetry of the [group
velocities](#group-velocities) takes them into account.

With the calculator [`DFT`](../dft/dft.md), you can also get the force constants without a
supercell, from the response of the electrons to each phonon. See
[`ElectronicStructure.phonons`](../dft/dfpt.md).

### The primitive cell { #primitive-cell }

`primitive_cell(system, *, tolerance=1e-4)` returns the smallest cell that repeats to the
same crystal, with short box vectors and the same origin. If the box is already primitive,
you get `system` back unchanged. Two atoms count as the same when their element, type, mass
and magnetic moment (`magmoms`) agree. `tolerance` is how far, in Å, an atom may be from the
place where a translation of the crystal puts it. The function also works for a
[sheet](sheets.md).

## Results

`phonons` returns a `Phonons`. You give its methods wave vectors in units of the reciprocal
lattice vectors of the cell. $\mathbf q = (h, k, l)$ means
$h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$, where the reciprocal vectors $\mathbf b_j$ and
the vectors $\mathbf a_i$ of the cell satisfy
$\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$, with $\delta_{ij}$ 1 for $i = j$ and 0
otherwise.

| Attribute or method | Type | Meaning |
|---|---|---|
| `cell` | `System` | the cell that you passed |
| `supercell` | (3, 3) int64 | the matrix of the supercell, read-only |
| `force_constants` | (n, nS, 3, 3) float64 | the force constants $\Phi$ in eV/Å² between each atom of the cell and each atom of the supercell, read-only. The supercell holds S cells, and the first of them is the cell itself. [`ForceConstants`](force-constants.md) can write them for phonopy |
| `frequencies(q, *, direction=None)` | (3n,) or (K, 3n) float64 | the frequencies in THz at one or K wave vectors, in ascending order. Imaginary frequencies appear as negative numbers. `direction` matters only at Γ in [polar crystals](#polar-crystals) |
| `modes(q, *, direction=None)` | tuple of float64 and complex128 arrays | the frequencies, and the polarization vector of each mode, of shape (3n, n, 3) or (K, 3n, n, 3) |
| `infrared_intensities(born_charges)` | (3n,) float64 | the [infrared intensity](#infrared-intensities) of each mode at Γ in e²/amu, in the order of the frequencies |
| `group_velocities(q, *, symmetry=None)` | (3n, 3) or (K, 3n, 3) float64 | the [group velocity](#group-velocities) of each mode in Å/ps, in the order of the frequencies |
| `band_structure(path, *, points=51, connected=False, parts=False)` | `BandStructure` | the frequencies along a [path](#band-structures) |
| `mode_parts(q)` | `ModeParts` | [what moves in each mode](#mode-parts): the part of each atom, the longitudinal part and the participation ratio |
| `dos(mesh=20, *, frequencies=None, sigma=None, projected=False)` | `PhononDOS` | the [density of states](#densities-of-states) |
| `thermal(temperatures, *, mesh=20)` | `ThermalProperties` | the [thermodynamic properties](#thermodynamic-properties) of the vibrations |
| `gruneisen(q, *, smaller, larger)` | (3n,) or (K, 3n) float64 | the [mode Grüneisen parameters](#mode-gruneisen-parameters), from the phonons at a smaller and a larger volume |
| `thermal_displacements(temperatures, *, mesh=20)` | (T, n, 3, 3) float64 | the mean products of the [displacements](#thermal-displacements) of each atom along each pair of axes, in Å² |
| `unfold(primitive, path, *, points=51)` | `UnfoldedPhonons` | the phonons of a large cell, such as an alloy, [on the path of a small one](phonon-unfolding.md) |
| `irreps(q)` | `PhononIrreps` | the [irreducible representations](#irreducible-representations) of the modes at one wave vector, with their labels at Γ |
| `displace(q, mode, amplitude, *, phase=0.0, supercell=None)` | `System` | a supercell with its atoms [displaced along a mode](#displaced-supercells) |
| `with_dielectric(epsilon, born_charges)` | `Phonons` | the same phonons with the correction for [polar crystals](#polar-crystals) |
| `epsilon`, `born_charges` | (3, 3) and (n, 3, 3) float64 or `None` | the dielectric tensor and the Born effective charges of this correction |

### Band structures { #band-structures }

`path` is one of:

- `"auto"`: the standard path for the symmetry of the crystal, found by
  [seekpath](https://seekpath.readthedocs.io) ([Hinuma et al.
  (2017)](../reference/references.md#hinuma2017)). It works for any crystal in any
  orientation.
- `"sc"`, `"fcc"`, `"bcc"` or `"hexagonal"`: the standard path of this lattice. The path of
  fcc is that of seekpath, and the others are those of [Setyawan and Curtarolo
  (2010)](../reference/references.md#setyawan2010). The cubic axes must lie along x, y and
  z, and those of a hexagonal crystal must have a along x and c along z, as `build_crystal`
  makes them. The cell may be primitive or not.
- a path of your own: a list of sections, each a list of labeled wave vectors joined by
  straight lines, `[[("Γ", (0, 0, 0)), ("X", (0.5, 0.5, 0.5))], ...]`.

In a path of your own, the wave vectors refer to the vectors of your cell. In the cell that
`primitive_cell` makes of fcc, X is (0.5, 0.5, 0.5), and not the (0.5, 0, 0.5) of textbooks,
which choose other primitive vectors. A path copied from a table may therefore be wrong,
whereas the named paths are not.

`points` is the number of wave vectors on each line. By default the frequencies are in
ascending order at each wave vector, so two branches that cross swap their columns there.
With `connected=True` each column follows one branch through the crossings. MDAPY compares
the polarization vectors from one wave vector to the next. Where several branches have the
same frequency, as at many special points, their vectors mix, and each branch is then
continued with the vector it had before that point.

With `parts=True` you also get [what moves in each mode](#mode-parts), and
`plot.band_structure(bands, color_by="longitudinal")` [colors the
bands](../analysis/visualization/vibrations-and-moments.md#bands-colored-by-what-moves) by it.

| Attribute | Type | Meaning |
|---|---|---|
| `q` | (P, 3) float64 | the wave vectors |
| `distances` | (P,) float64 | their distances along the path in 1/Å |
| `frequencies` | (P, 3n) float64 | the frequencies in THz, in ascending order, or one branch in each column with `connected` |
| `labels` | tuple of (float64, str) | the distance and the label of each special point. Where the path jumps, the two labels are joined, as in `"U\|K"` |
| `parts` | `ModeParts` or `None` | what moves in each mode, in the order of `frequencies` |
| `write(path)` | | writes the band structure in the format of phonopy's `band.dat` |

**Comparing with other calculations.** `BandStructure.write` writes a file like phonopy's
`band.dat`, so you can plot files of both programs in the same way. The distances in the
file do not contain the factor 2π. `read_band_structure(path)` reads such a file and puts
the factor back in. The file has no wave vectors, so `q` is NaN.

Two calculations with different lattice constants have paths of different lengths. To draw
one on the other, stretch each line of the path to the same length:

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

### What moves in a mode { #mode-parts }

`mode_parts` tells which atoms move in each mode and whether they move along the wave or across
it. With `result` from the first example:

<!-- skip-test -->
```python
parts = result.mode_parts([0.25, 0, 0.25])
parts.longitudinal  # 1 for a longitudinal, 0 for a transverse mode
parts.element("Cu")  # the part of the copper atoms, 1 here
```

The parts are those of the kinetic energy. The result is a `ModeParts`, with a first axis for
the wave vectors if you give several:

| Attribute or method | Type | Meaning |
|---|---|---|
| `frequencies` | (3n,) or (K, 3n) float64 | the frequencies in THz, in ascending order |
| `projected` | (3n, n) or (K, 3n, n) float64 | the part of each atom of the cell in the mode. Their sum is 1 |
| `element(name)` | (3n,) or (K, 3n) float64 | the part of all atoms of one element |
| `longitudinal` | (3n,) or (K, 3n) float64 | the part of the motion along the wave vector. The rest is transverse. At Γ there is no direction of the wave, and the value is NaN |
| `participation_ratio` | (3n,) or (K, 3n) float64 | 1 if all atoms of the cell have the same part in the mode, 1/n if a single one moves |
| `elements` | tuple of str or `None` | the element of each atom of the cell |

**Modes of the same frequency** can be mixed at will. Modes within 1e-4 THz of each other
therefore all get the mean over them, so the values do not depend on the mixture.

**Direction of the wave.** The longitudinal part refers to the wave vector as you give it. If you
add a reciprocal lattice vector to **q**, the modes stay the same, but the direction of
**q** changes, and with it the longitudinal part. Take **q** in the first Brillouin zone.

[Vibrations and magnetic structures](../analysis/visualization/vibrations-and-moments.md)
shows these values in colored bands and uses the participation ratio to find the [localized
modes](../analysis/visualization/vibrations-and-moments.md#localized-modes) of a defect.

### Densities of states { #densities-of-states }

`dos` computes the modes on a mesh of `mesh` wave vectors along each reciprocal lattice
vector. The mesh contains Γ. By default the density comes from the linear tetrahedron
method. If you give `sigma`, each mode becomes a Gaussian of this width in THz.

`frequencies` sets the frequencies at which you want the density, by default 501 from 0 to a
little above the highest frequency. If the crystal is unstable and has imaginary
frequencies, they appear as negative ones, and the default range starts a little below the
lowest. With `projected=True` you also get the part of each atom of the cell.

| Attribute | Type | Meaning |
|---|---|---|
| `frequencies` | (F,) float64 | the frequencies in THz |
| `dos` | (F,) float64 | the states per THz and per atom, with an integral of 3 |
| `projected` | (F, n) float64 or `None` | the density of each atom of the cell, each with an integral of 3. Their mean is `dos` |

### Thermodynamic properties { #thermodynamic-properties }

`thermal` sums over the modes on a mesh and gives the properties per atom. It leaves out
modes below 1e-3 THz, which are the translations of the whole crystal. If the mesh contains
clearly imaginary frequencies, `thermal` raises an error, because the harmonic free energy
of such a mode does not exist.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperatures` | (T,) float64 | K | the temperatures |
| `free_energy` | (T,) float64 | eV | the Helmholtz free energy $F$ of the vibrations, with the zero-point energy |
| `energy` | (T,) float64 | eV | the energy $E$ of the vibrations, with the zero-point energy |
| `entropy` | (T,) float64 | eV/K | the entropy $S$ of the vibrations |
| `heat_capacity` | (T,) float64 | eV/K | the heat capacity of the vibrations at constant volume $C_V$ |

### Group velocities { #group-velocities }

The group velocity is the velocity at which a mode carries energy, the derivative of its
angular frequency with respect to the wave vector:

<!-- skip-test -->
```python
result.group_velocities([0.25, 0, 0.25])  # (3, 3) Å/ps
```

By default the velocities are averaged over the symmetry operations of the crystal that keep
the wave vector, so that they have the symmetry of the crystal. With `symmetry=False` they
are not.

Modes whose frequencies agree within 1e-4 THz can be mixed at will, and their velocities
depend on the mixture. MDAPY chooses the one in which the derivative of the dynamical matrix
along (1, 2, 3) is diagonal, as [phonopy](https://phonopy.github.io/phonopy/) does. Modes
below 1e-4 THz, such as the translations at Γ, get a velocity of zero.

### Polar crystals { #polar-crystals }

In an ionic crystal, the vibrating ions act on each other over long distances through their
dipoles. Near Γ this raises the frequencies of the longitudinal optical modes, in which the
atoms move along **q**, above those of the transverse ones. This LO-TO splitting is missing
from the forces in a finite supercell. `with_dielectric` adds it, from the Born effective
charges and the high-frequency dielectric tensor. You can compute both with MDAPY's
[DFT](../dft/electronic-structure.md#results) or take them from another code:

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

At Γ itself, the frequencies depend on the direction from which **q** arrives. Without
`direction`, `frequencies` returns those without the splitting, and with it the frequencies
for that direction. In a band structure each line has its own direction, so you can see two
sets of frequencies at a Γ between two lines. The group velocities include the correction
too.

Give the charges in the order of the atoms in the cell. They should add up to zero over the
cell, which is called the acoustic sum rule. MDAPY does not check this.

The method is that of [Gonze and Lee (1997)](../reference/references.md#gonze1997), which is
also the default of phonopy. The interaction of the dipoles is subtracted from the force
constants at the wave vectors that fit into the supercell, and added back at every **q**. At
the wave vectors of the supercell the result therefore equals that of the original force
constants.

**Sheets.** In a [sheet](sheets.md) the longitudinal and transverse optical modes meet at Γ,
and the splitting grows linearly with |**q**|. MDAPY treats the dipoles as those of a single
sheet in vacuum ([Sohier et al. 2017](../reference/references.md#sohier2017)), as `matdyn.x`
of Quantum ESPRESSO does with `loto_2d`. For `epsilon`, give the dielectric tensor of a box
that is periodic in all directions and has the same vectors as that of the sheet, as a DFT
calculation of this box gives it. Only the components of `epsilon` and of the charges for
fields in the plane matter.

The periodic images of the sheet also act on the forces in the supercell. A vacuum at least
as thick as the supercell is wide keeps this effect small. [With DFT](sheets.md#with-dft)
shows how to compute the forces, because `DFT` does not take the box of a sheet.

### Infrared intensities { #infrared-intensities }

Infrared light excites the modes at Γ that change the dipole of the cell.
`infrared_intensities` computes how strongly, from the Born effective charges. `polar` and
`response` are those of the example above:

<!-- skip-test -->
```python
frequencies = polar.frequencies([0, 0, 0])  # THz
intensities = polar.infrared_intensities(response.born_charges)  # e²/amu
```

One e²/amu is 974.9 km/mol, the unit used for molecules. The intensities belong to the
frequencies without the LO-TO splitting, which are those of infrared absorption. If several
modes have the same frequency, only the sum of their intensities has a meaning. The
translations of the crystal have none if the charges add up to zero, so what you find there
shows how well they do.

### Irreducible representations { #irreducible-representations }

Symmetry decides which modes have the same frequency, and which of them you can see in an
infrared or a Raman spectrum. `irreps` sorts the modes at a wave vector by their irreducible
representations. This example does it for the ordered alloy Cu<sub>3</sub>Au at Γ:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize
from mdapy.visualization import plot

eam = EAM.zhou(["Cu", "Au"])
ordered = minimize(
    build_crystal("l1_2", 3.75, elements=["Cu", "Au"]), eam, cell="isotropic"
).system  # Cu3Au
vibrations = phonons(ordered, eam)
irreps = vibrations.irreps([0, 0, 0])
irreps.labels  # ("T1u", "T1u", "T2u", "T1u")
irreps.frequencies  # THz: 0, 3.5, 4.3, 6.7
irreps.dimensions  # 3 modes each
irreps.infrared  # False, True, False, True

path = [[("X", (0, 0.5, 0)), ("Γ", (0, 0, 0)), ("R", (0.5, 0.5, 0.5))]]
bands = vibrations.band_structure(path)
with plot.style():
    fig, ax = plot.figure("single")
    plot.band_structure(bands, ax=ax, color="0.4")
    gamma = bands.labels[1][0]  # its distance along the path
    for label, frequency in zip(irreps.labels, irreps.frequencies):
        ax.annotate(label, (gamma, frequency), (4, 4), textcoords="offset points")
    plot.save(fig, "images/phonon-irreps", formats=("png",))
```

![Phonons of ordered copper-gold with the labels of the modes at Γ](images/phonon-irreps.png)

*Phonon bands of Cu<sub>3</sub>Au with the L1<sub>2</sub> structure, with the label of each
set of three modes at Γ. Infrared light excites the two upper T1u sets, but not T2u. The T1u
set at zero frequency contains the translations of the crystal.*

`irreps` returns a `PhononIrreps`. In the table, I is the number of representations and G the
number of symmetry operations that keep the wave vector:

| Attribute | Type | Meaning |
|---|---|---|
| `q` | (3,) float64 | the wave vector |
| `frequencies` | (I,) float64 | the frequency of each representation in THz, ascending |
| `dimensions` | (I,) int64 | the number of its modes, which symmetry gives the same frequency |
| `first` | (I,) int64 | the index of the first of these modes in `frequencies(q)`. The others follow it |
| `labels` | tuple of str or `None` | the Mulliken labels at Γ, such as `"T1u"` |
| `infrared`, `raman` | (I,) bool or `None` | whether symmetry allows infrared light to excite the modes, and light to scatter from them (Raman). Only at Γ. The translations count as neither |
| `characters` | (I, G) complex128 | the character of each representation for each operation |
| `point_group` | str | the Hermann–Mauguin symbol of the rotations that keep the wave vector |
| `rotations` | (G, 3, 3) float64 | these rotations, in Cartesian coordinates |
| `translations` | (G, 3) float64 | the translation in Å that belongs to each rotation |

**Labels.** The letters A and B stand for one mode, E for two and T for three. Which modes
are called B1 and B2 depends on the choice of the axes. MDAPY uses the axes of the
International Tables and the same choice as phonopy. In crystals with a main axis, the modes
with the subscript 1 keep their sign under the twofold axes across it, or, in groups without
such axes, under the mirrors that contain it. Where there are two kinds of them, those along
**a** decide, or the mirrors perpendicular to **a**. In an orthorhombic crystal, B1, B2 and
B3 keep their sign under the twofold axis along **c**, **b** and **a**, and in the group mm2,
B1 keeps it under the mirror perpendicular to **b**. Some papers interchange these labels.

**Other wave vectors.** Away from Γ you get the characters and the dimensions, but no labels.
In crystals with screw axes or glide planes, the characters at the boundary of the Brillouin
zone contain the phases of the fractional translations. Two representations can have the same
frequency because of time reversal. They then appear as two entries.

**What allowed means.** Symmetry only tells whether a mode can be active. How strongly it
absorbs follows from the [Born effective charges](#infrared-intensities).

The cell must be the [primitive cell](#primitive-cell), with its atoms at the symmetric
positions to 1e-5 Å. Before MDAPY sorts the modes, it averages the dynamical matrix over the
symmetry operations, which removes the small errors of the finite differences. The
frequencies can therefore differ slightly from those of `frequencies`. With the correction
for [polar crystals](#polar-crystals), the modes at Γ are those without the LO-TO splitting.

### Displacing the atoms along a mode { #displaced-supercells }

An imaginary frequency means that the energy falls when the atoms move along this mode. To
find the more stable structure, displace the atoms along it and relax them. `displace`
returns the supercell with the displaced atoms. In this example, bcc nickel is unstable at
the point N of the Brillouin zone:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize
from mdapy.visualization import plot

eam = EAM.zhou(["Ni"])
crystal = build_crystal("bcc", 2.8, elements="Ni")
bcc = primitive_cell(minimize(crystal, eam, cell="isotropic").system)
unstable = phonons(bcc, eam)
n = [0.5, 0, 0]  # the point N of the zone of bcc
unstable.frequencies(n)  # THz: -2.4, 5.5, 9.2

amplitudes = np.linspace(-0.3, 0.3, 31)  # Å
moved = [unstable.displace(n, 0, x) for x in amplitudes]  # two atoms each
energies = np.array([eam.compute(s, ("energy",)).energy / 2 for s in moved])
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(amplitudes, 1000 * (energies - energies[15]), "o-")
    ax.set_xlabel("amplitude (Å)")
    ax.set_ylabel("energy (meV per atom)")
    plot.save(fig, "images/phonon-displace", formats=("png",))

lower = minimize(moved[20], eam, cell="full", max_steps=5000).system  # hcp
```

![Energy of bcc nickel along its unstable mode](images/phonon-displace.png)

*Energy of bcc nickel with the atoms displaced along the unstable mode at N, relative to the
undisplaced crystal. It falls by 10 meV per atom until the displacement reaches 0.18 Å. When
the box relaxes too, the crystal becomes hcp, 67 meV per atom below bcc.*

| Parameter | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `q` | (3,) or (K, 3) float64 | | | the wave vector of the mode, or of each of K modes |
| `mode` | int32 or (K,) int32 | | | the index of the mode in `frequencies(q)`, from 0. An unstable mode comes first |
| `amplitude` | float64 or (K,) float64 | | Å | the displacement of the atom that moves most |
| `phase` | float64 or (K,) float64 | 0.0 | rad | the phase of the vibration. From 0 to 2π the atoms go through one period, while the wave runs against **q**. From 0 to −2π it runs along **q** |
| `supercell` | int32, (3,) int32 or (3, 3) int32 | | | the supercell, as for [`phonons`](#parameters). It must contain whole waves. By default MDAPY repeats the cell along each vector as few times as this needs, up to 24 |

The supercell contains the atoms cell by cell, each in the order of the cell, with all its
columns. A new column `displacement`, (N, 3) float64, tells how far each atom is from its place
in Å, which `render` can [draw as
arrows](../analysis/visualization/vibrations-and-moments.md).

**Several modes.** Give one value for each mode to displace the atoms along the sum of
several modes, for example `displace([[0.5, 0, 0], [0, 0.5, 0]], [0, 0], [0.1, 0.1])`. One
value alone holds for all of them.

**Modes of the same frequency** can be mixed at will. MDAPY chooses the mixtures so that the
atom that moves most does so along x in the first mode, along y in the next and along z in
the third, as far as the modes allow it. The result does not depend on the machine.

**Amplitude.** The atoms move on straight lines or on ellipses. At some wave vectors, such as
Γ or N, all atoms reach their largest displacement at the phase 0. Elsewhere the wave
travels, and at a given phase no atom may be exactly at its largest displacement.

**Animation.** To show how the atoms vibrate, compute the frames of one period and write them
to a file for OVITO, or make a [movie](../analysis/visualization/vibrations-and-moments.md#a-movie-of-a-wave)
of them:

```python
frames = [
    unstable.displace(n, 2, 0.3, phase=-2 * np.pi * k / 20, supercell=4)
    for k in range(20)
]
```

### Mode Grüneisen parameters { #mode-gruneisen-parameters }

The Grüneisen parameter γ = −(V/ω) dω/dV tells how much the frequency of a mode falls when
the crystal expands. To compute it, you need the phonons at a slightly smaller and a
slightly larger volume, for example ±1 %, with the atoms in the same order:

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

If the atoms of your crystal can move within the cell without breaking its symmetry, relax
them at each volume with the box fixed. Modes below 1e-3 THz have no parameter, and their
value is NaN.

### Thermal displacements { #thermal-displacements }

`thermal_displacements` computes how far the atoms move from their places, as the mean
products ⟨u<sub>α</sub>u<sub>β</sub>⟩ of the displacements along two axes, with the
zero-point motion. The diagonal contains the mean square displacements along x, y and z:

<!-- skip-test -->
```python
u = result.thermal_displacements([300.0], mesh=20)  # (1, n, 3, 3) Å²
isotropic = np.trace(u, axis1=2, axis2=3) / 3
```

From the mean square displacement along the scattering vector you get the Debye–Waller
factor of X-ray and neutron diffraction, B = 8π² ⟨u<sup>2</sup>⟩. For copper with `EAM.zhou`
at 300 K, it is 0.0067 Å² along each axis, so B = 0.53 Å². As in `thermal`, modes below 1e-3
THz are left out.

## Errors

`phonons` raises `InvalidParameter` when

- the box is neither periodic in every direction nor that of a [sheet](sheets.md), or has no
  atoms;
- an atom has neither element nor mass;
- the calculator does not compute forces;
- `supercell` does not consist of positive integers, or is not a matrix of integers with a
  positive determinant;
- `displacement` is not positive.

`primitive_cell` raises it for the same boxes.

The methods of `Phonons` raise `InvalidParameter` when

- a wave vector does not consist of three numbers;
- `path` is an unknown lattice, the cell is not this lattice in the orientation described
  above, a section has fewer than two wave vectors, or `points` is below 2;
- `mesh` or `sigma` is not positive;
- a temperature is negative, or a frequency on the mesh of `thermal` or
  `thermal_displacements` is imaginary, below −0.01 THz. The crystal is then unstable, or
  the supercell too small;
- `smaller` or `larger` has another number of atoms, or their volumes are not smaller and
  larger than that of these phonons;
- `epsilon` is not (3, 3), or `born_charges` not (n, 3, 3);
- `irreps` gets several wave vectors, or the cell is not primitive;
- `ModeParts.element` gets an element that the cell does not have;
- in `displace`, `mode` is not an integer from 0 to 3n − 1, the numbers of wave vectors,
  modes, amplitudes and phases do not match, an amplitude or a phase is not finite, the
  supercell does not contain whole waves, or no supercell of up to 24 cells along a vector
  does.

The errors of `unfold` are on [its page](phonon-unfolding.md#errors).

`read_band_structure` raises `FileFormatError` when the file is not in the format of
`band.dat`.

## Definition

**Force constants.** Atom $a$ of the first cell moves by $\pm\Delta$ (`displacement`) along
the Cartesian direction $\beta$. The force constants are the central differences of the
forces $\mathbf F$ on the atoms $j$ of the supercell:

$$
\Phi_{a\beta, j\gamma} = -\frac{F_{j\gamma}(+\Delta) - F_{j\gamma}(-\Delta)}{2\Delta},
$$

where $F_{j\gamma}(\pm\Delta)$ is the component $\gamma$ of the force on atom $j$. MDAPY
then makes them symmetric,
$\Phi_{a\beta,(b,\mathbf L)\gamma} = \Phi_{b\gamma,(a,-\mathbf L)\beta}$, where
$(b, \mathbf L)$ is the copy of atom $b$ in the cell shifted by the lattice translation
$\mathbf L$. It also makes them sum to zero over $j$, so that moving the whole crystal costs
no energy.

**Dynamical matrix.** For the atoms $a$ and $b$ of the cell, with the masses $m_a$ and
$m_b$, the dynamical matrix at the wave vector $\mathbf q$ is

$$
D_{a\beta, b\gamma}(\mathbf q) = \frac{1}{\sqrt{m_a m_b}} \sum_{j \in b}
\Phi_{a\beta, j\gamma}\, \frac{1}{N_j} \sum_{\mathbf T}
e^{i\mathbf q\cdot(\mathbf r_j + \mathbf T - \mathbf r_a)}.
$$

The first sum runs over the atoms $j$ of the supercell that are copies of $b$. The second
runs over the $N_j$ translations $\mathbf T$ of the supercell that bring $j$ closest to $a$,
if several are equally close. $\mathbf r_a$ and $\mathbf r_j$ are the positions of the
atoms, and $i$ in the exponent is the imaginary unit ([Born and Huang
(1954)](../reference/references.md#born1954)).

The eigenvalues are $\omega^2$, with $\omega$ the angular frequency. The frequency
$\nu = \omega/2\pi$ takes the sign of the eigenvalue. The eigenvectors $\mathbf e$ are the
polarization vectors. Atom $b$ in the cell at the lattice translation $\mathbf R$ moves with
the time $t$ as
$\mathbf e_b\, e^{i\mathbf q\cdot(\mathbf R + \mathbf r_b) - i\omega t}/\sqrt{m_b}$, where
$\mathbf e_b$ are the three components of $\mathbf e$ that belong to atom $b$.

**Density of states.** With $K$ wave vectors on the mesh and $n$ atoms in the cell, the
density of states per atom is

$$
g(\nu) = \frac{1}{Kn}\sum_{\mathbf q, s} \delta(\nu - \nu_{\mathbf q s}),
$$

where $\nu_{\mathbf q s}$ is the frequency of branch $s$, one of $3n$, at the wave vector
$\mathbf q$. In the tetrahedron method, the delta function $\delta$ is spread over the
frequencies between the corners of each tetrahedron of the mesh ([Blöchl et al.
(1994)](../reference/references.md#blochl1994)). With `sigma` it is replaced by a Gaussian.
In the projected density of atom $a$, each mode has the weight $|\mathbf e_a|^2$, averaged
over the corners of the tetrahedron.

**What moves in a mode.** The polarization vectors have the length 1. The part of atom $a$ in
the mode, the longitudinal part $l$ and the participation ratio $p$ are

$$
P_a = |\mathbf e_a|^2, \qquad
l = \sum_a \left| \frac{\mathbf q}{|\mathbf q|} \cdot \mathbf e_a \right|^2, \qquad
p = \frac{1}{n \sum_a P_a^2},
$$

with $\mathbf q$ in Cartesian coordinates. For modes of the same frequency, $P_a$ and $l$ are
the means over them, and $p$ follows from the mean $P_a$.

**Thermodynamic properties.** With the Planck constant $h$, the Boltzmann constant $k_B$,
the temperature $T$ and $x = h\nu/k_B T$, a mode of frequency $\nu$ adds to the free energy
$F$, the energy $E$, the entropy $S$ and the heat capacity at constant volume $C_V$

$$
F = \frac{h\nu}{2} + k_BT\ln(1 - e^{-x}),\quad
E = h\nu\left(\frac12 + \frac{1}{e^x - 1}\right),\quad
S = k_B\left[\frac{x}{e^x - 1} - \ln(1 - e^{-x})\right],\quad
C_V = k_B\frac{x^2 e^x}{(e^x - 1)^2}.
$$

The sums over the $3nK$ modes are divided by $nK$.

**Infrared intensities.** The intensity of the mode $s$ at Γ is

$$
I_s = \sum_\alpha \left| \sum_{a\beta} Z^*_{a,\alpha\beta}\,
\frac{e_{a\beta}(s)}{\sqrt{m_a}} \right|^2,
$$

where $Z^*_{a,\alpha\beta}$ is the change of the dipole of the cell along $\alpha$ when atom
$a$ moves along $\beta$ ([Gonze and Lee (1997)](../reference/references.md#gonze1997)).

**Irreducible representations.** An operation of the crystal takes the point $\mathbf r$ to
$R\mathbf r + \mathbf t$, and atom $a$ to a place $\mathbf r'$, where there is a copy of atom
$b$. If it keeps the wave vector, $R\mathbf q = \mathbf q$ to within a reciprocal lattice
vector, it acts on the polarization vectors as

$$
\mathbf e'_b = R\,\mathbf e_a\, e^{i\mathbf q\cdot(\mathbf r_a - \mathbf r')} .
$$

The modes of one frequency are a representation of these operations, and the character is the
trace of its matrix. A translation by the lattice vector $\mathbf l$ has the factor
$e^{-i\mathbf q\cdot\mathbf l}$ ([Maradudin and Vosko
(1968)](../reference/references.md#maradudin1968)). If modes of different representations
happen to have the same frequency, MDAPY separates them. At Γ the vectors are real, and two
complex conjugate representations count as one, labeled E.

A mode at Γ is infrared active if its representation occurs among those of a vector, and
Raman active if it occurs among those of a symmetric tensor of rank two.

**Displaced atoms.** In the cell at the lattice vector $\mathbf R$, atom $b$ moves by

$$
\mathbf u_b(\mathbf R) = A\,\mathrm{Re}\left[
\frac{\mathbf w_b}{\sqrt{m_b}}\, e^{i(\mathbf q\cdot\mathbf R + \varphi)}\right],
\qquad \mathbf w_b = \mathbf e_b\, e^{i\mathbf q\cdot\mathbf r_b},
$$

where $\varphi$ is `phase`, which corresponds to $-\omega t$ for a wave along $\mathbf q$,
and the factor $A$ gives the atom that moves most the largest displacement `amplitude` over
one period. For small displacements, the energy rises by $\frac12\omega^2\sum m u^2$, summed
over the atoms of the supercell.

**Mode Grüneisen parameters.** For a mode with eigenvalue $\omega^2$ and polarization
$\mathbf e$ at the volume $V$ of the cell,

$$
\gamma = -\frac{V}{\omega}\frac{\partial \omega}{\partial V}
= -\frac{V}{2\omega^2}\, \mathbf e^\dagger \frac{D(V_+) - D(V_-)}{V_+ - V_-} \mathbf e ,
$$

where $D(V_-)$ and $D(V_+)$ are the dynamical matrices of `smaller` and `larger` at the same
wave vector, and $\mathbf e^\dagger$ is the conjugate transpose of $\mathbf e$. If the
eigenvalues of several modes differ by less than 1e-4 eV/(Å² amu), as in phonopy, MDAPY
takes the mixture of these modes in which the change of $D$ is diagonal.

**Thermal displacements.** The mean at the temperature $T$ of the products of the
displacements $u_{a\alpha}$ and $u_{a\beta}$ of atom $a$ along the Cartesian directions
$\alpha$ and $\beta$ is

$$
\langle u_{a\alpha} u_{a\beta} \rangle = \frac{1}{K m_a} \sum_{\mathbf q, s}
\frac{\hbar}{\omega_{\mathbf q s}}\left(n_{\mathbf q s} + \frac12\right)
\mathrm{Re}\, e_{a\alpha}(\mathbf q s)\, e^*_{a\beta}(\mathbf q s),
$$

where $\hbar$ is the reduced Planck constant, $\omega_{\mathbf q s}$ the angular frequency
of branch $s$ at $\mathbf q$ and
$n_{\mathbf q s} = 1/(e^{\hbar\omega_{\mathbf q s}/k_BT} - 1)$ its Bose–Einstein occupation.
$e_{a\alpha}(\mathbf q s)$ is the component $\alpha$ of the polarization of atom $a$, $e^*$
its complex conjugate and $\mathrm{Re}$ the real part.

**Polar crystals.** The dipoles add to the dynamical matrix, after division by the square
roots of the masses, the term

$$
C_{ij}(\mathbf q) = \frac{4\pi e^2}{4\pi\varepsilon_0\,\Omega}\Big[\sum_{\mathbf G}
\frac{(\mathbf K \cdot Z_i)(\mathbf K \cdot Z_j)^{\mathsf T}}{\mathbf K\cdot\varepsilon\mathbf K}
e^{-\mathbf K\cdot\varepsilon\mathbf K/4\Lambda^2} e^{2\pi i \mathbf G\cdot(\mathbf r_i - \mathbf r_j)}
- \delta_{ij} \sum_{j'}\sum_{\mathbf G \ne 0} (\ldots)_{\mathbf q = 0}\Big],
\qquad \mathbf K = \mathbf q + \mathbf G,
$$

where $Z_i$ is the Born effective charge of atom $i$, $\varepsilon$ the dielectric tensor
and $\Omega$ the volume of the cell. The wave vectors in this formula are without the factor
2π. The sum runs over the reciprocal lattice vectors in a sphere that contains about 300 of
them, and Λ is chosen so that the Gaussian falls to 1e-10 at its surface. At Γ the term of
**K** = 0 is
$\hat{\mathbf d}\hat{\mathbf d}^{\mathsf T}/\hat{\mathbf d}\cdot\varepsilon\hat{\mathbf d}$
for the direction $\hat{\mathbf d}$ of approach.

$C$ is subtracted from the force constants at the wave vectors of the supercell, each moved
into the first Brillouin zone. For points on the boundary of the zone, MDAPY makes the same
choice as phonopy.

**Polar sheets.** For a sheet of area $A$, the term is that of a single sheet in vacuum
([Sohier et al. 2017](../reference/references.md#sohier2017)):

$$
C_{ij}(\mathbf q) = \frac{4\pi^2 e^2}{4\pi\varepsilon_0\,A}\Big[\sum_{\mathbf G}
\frac{(\mathbf K \cdot Z_i)(\mathbf K \cdot Z_j)^{\mathsf T}}
{|\mathbf K| + 2\pi\,\mathbf K\cdot r\,\mathbf K}
e^{-|\mathbf K|^2/4\Lambda^2} e^{2\pi i \mathbf G\cdot(\mathbf r_i - \mathbf r_j)}
- \delta_{ij} \sum_{j'}\sum_{\mathbf G \ne 0} (\ldots)_{\mathbf q = 0}\Big],
\qquad r = \frac{c}{2}(\varepsilon_\parallel - 1).
$$

Here $\mathbf G$ and $\mathbf K$ lie in the plane, within a circle that contains about 300
of the vectors. $\varepsilon_\parallel$ are the components in the plane of the dielectric
tensor of the periodic box of height $c$, and $r$ is the screening length of the sheet,
which does not depend on $c$. The term of **K** = 0 is zero, so Γ does not depend on the
direction.

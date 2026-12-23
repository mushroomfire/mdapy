# Luminescence of defects

`huang_rhys` gives the phonons that an optical transition of a point defect makes, and from
them its luminescence and absorption bands with the zero-phonon line and its sidebands.
`configuration_coordinate` gives the same in one dimension, from energies alone. Both take
the energies, structures, forces and force constants of any program or potential; those of
the example are of the [DFT](../dft/excited-states.md).

The negative nitrogen-vacancy centre of diamond in the cubic cell of 64 sites, in its
ground state and with an electron of spin down moved to a higher level, half of it in each
of the two e orbitals. `center`, `options` and `halves` are those of
[Excited states](../dft/excited-states.md#the-nitrogen-vacancy-centre). Both structures are
relaxed, further than for their energies, and the force constants of the ground state come
from the forces on displaced atoms of the same cell:

<!-- skip-test -->
```python
import numpy as np

from mdapy.calculators import DFT
from mdapy.io import write
from mdapy.properties.phonons import phonons
from mdapy.simulation import minimize

# center: the 63 atoms; options and halves: the parameters of both states
ground_state = DFT(800.0, **options)
excited_state = DFT(800.0, excitation=halves, **options)
ground = minimize(center, ground_state, max_force=0.002).system
excited = minimize(ground, excited_state, max_force=0.002).system

# the forces of the two states at one structure, that of the excited state
here = excited_state.compute(excited).forces
difference = here - ground_state.compute(excited).forces
write("ground.xyz", ground)
write("excited.xyz", excited.with_columns(force_difference=difference))

modes = phonons(ground, ground_state, supercell=1)  # 78 displacements
np.savez("ground.npz", force_constants=modes.force_constants)
```

This takes three minutes on a V100. From the files, [`ground.xyz`](luminescence/ground.xyz),
[`excited.xyz`](luminescence/excited.xyz) and [`ground.npz`](luminescence/ground.npz), on
any computer:

<!-- files: luminescence -->
```python
import numpy as np

from mdapy.io import read
from mdapy.properties.defects import huang_rhys
from mdapy.visualization import plot

ground, excited = read("ground.xyz"), read("excited.xyz")
constants = np.load("ground.npz")["force_constants"]  # (63, 63, 3, 3) in eV/Å²

coupling = huang_rhys(ground, constants, excited=excited)
coupling.total  # 1.50, the Huang-Rhys factor
coupling.delta_q  # 0.414 amu^(1/2) Å
strongest = coupling.partial.argmax()
coupling.energies[strongest], coupling.partial[strongest]  # 0.058 eV and 0.75
coupling.debye_waller()  # 0.223

emission = coupling.luminescence(1.945)  # around the measured zero-phonon line
absorption = coupling.absorption(1.945)
emission.zero_phonon_weight  # 0.269
warm = coupling.luminescence(1.945, temperature=300)

with plot.style():
    fig, axes = plot.figure("double", 60, ncols=2)
    plot.huang_rhys_factors(coupling, ax=axes[0])
    plot.lineshape(emission, ax=axes[1], label="luminescence")
    plot.lineshape(absorption, ax=axes[1], label="absorption")
    axes[1].set_ylabel("intensity (1/eV)")
    axes[1].set_ylim(0, 12)  # the zero-phonon line reaches beyond
    axes[1].legend()
    plot.save(fig, "images/luminescence", formats=("png",))
```

![Huang–Rhys factors and bands of the nitrogen-vacancy centre](images/luminescence.png)

*Left: the coupling of the transition to the phonons of the cell, a bar for each mode and
the spectral function, each mode a Gaussian of 6 meV. Right: the luminescence below the
zero-phonon line and the absorption above it, whose peak at the line is cut off.*

The band is that of 64 sites and PBE, an example and [not the band measured](#the-size-of-the-cell).

## In one dimension

The energies of both states on the straight path between the two structures give a
configuration coordinate diagram. `configuration_displacement` makes the path:

```python
from mdapy.properties.defects import (
    configuration_coordinate,
    configuration_displacement,
)

move = configuration_displacement(ground, excited)
move.delta_r, move.delta_q  # 0.118 Å and 0.414 amu^(1/2) Å
fractions = np.linspace(-0.5, 1.5, 9)
path = move.along(fractions)  # nine structures, for ground_state and excited_state

# their energies in eV, less that of the relaxed ground state
lower = [0.0315, 0.0078, 0.0, 0.0079, 0.0315, 0.0708, 0.1256, 0.1960, 0.2818]
upper = [2.0631, 1.9674, 1.8892, 1.8284, 1.7850, 1.7590, 1.7504, 1.7592, 1.7853]
diagram = configuration_coordinate(fractions * move.delta_q, lower, upper)
diagram.ground_quantum, diagram.excited_quantum  # 0.0782 and 0.0824 eV
diagram.huang_rhys_emission, diagram.huang_rhys_absorption  # 1.60 and 1.69
diagram.zero_phonon_line, diagram.vertical_emission  # 1.750 and 1.625 eV
band = diagram.luminescence(1.945)

with plot.style():
    fig, axes = plot.figure("double", 60, ncols=2)
    plot.configuration_coordinate(diagram, ax=axes[0])
    plot.lineshape(emission, ax=axes[1], label="all phonons")
    plot.lineshape(band, ax=axes[1], label="one coordinate")
    axes[1].set_ylim(0, 12)
    axes[1].legend()
    plot.save(fig, "images/luminescence-diagram", formats=("png",))
```

![Configuration coordinate diagram and its band](images/luminescence-diagram.png)

*Left: the energies along the path, points, and the parabolas fitted. Right: the band of
all phonons and that of the one oscillator along the path, whose replicas follow each other
at its quantum.*

One oscillator stands for all the phonons that move the atoms along the path. Its quantum
is a mean over them, `coupling.effective_energy`, 0.0784 eV: the force constants and the
energies along the path, two separate computations, agree within 0.3 %, and within 0.2 %
with a polynomial of `degree=4`. The width of the band is about right for a strong coupling
(a factor of 10 or more), where the replicas run into each other; for a weak one, as here,
the sidebands need all the phonons. The diagram takes the different curvature of the two
states into account, which `huang_rhys` does not.

## What to give

**Structures.** The atoms in the same order and box. A shift of all atoms and other
periodic images change nothing: the displacement without its mean by mass is used, which
has the smallest ΔQ. Relax tightly, to 0.002 eV/Å or so: ΔQ sums the errors of all atoms.

**Force constants** of the ground state in the cell of the defect, in eV/Å²: the `Phonons` of
`phonons(ground, calculator, supercell=1)`, `ForceConstants`, or an array. From phonopy,
with the defect cell as unit cell and a supercell of 1 × 1 × 1:

<!-- skip-test -->
```python
from mdapy.properties.phonons import read_force_constants

ground = read("POSCAR_ground")
coupling = huang_rhys(
    ground,
    read_force_constants("FORCE_CONSTANTS", ground, 1),
    excited=read("POSCAR_excited"),
)
```

A cheaper functional serves for them: the paper this follows takes those of PBE with the
structures of HSE06
([Alkauskas et al. 2014](../reference/references.md#alkauskas2014)).

**Forces instead of the excited structure.** In a harmonic crystal the forces of the excited
state less those of the ground state, at one structure, are the force constants times the
displacement, and give the same factors:

```python
by_forces = huang_rhys(ground, constants, force_difference=excited["force_difference"])
by_forces.total  # 1.48
```

Take them at the excited structure. There the ground state pulls the atoms back by its own
force constants, and the two results differ by its anharmonicity alone, 2 % here. At
the ground structure it is the excited state that pulls, with its force constants: they are
10 % stiffer along the path, the factor goes with their square, and comes out as 1.88.
The forces die off faster with the distance than the displacements, so that they can also be
put into the force constants of a larger cell.

**The zero-phonon line.** The measured one, or the difference of the energies of the two
relaxed structures, as `zero_phonon_line` of the diagram, 1.750 eV here. The zero-point
energies of the two states, which differ, are in neither function.

## The size of the cell

The phonons are those of the cell of the defect at Γ, the same in every image. Long
acoustic waves are missing: the slowest mode of 64 sites of diamond with the centre has
58 meV, that of 216 sites 44 meV, and there is nothing between it and the zero-phonon line,
where the measured band has its rise. `smearing` hides the gaps between the modes; it does not fill this one.

The factor grows with the cell as well, since the displacements reach further than its
sides:

| Nitrogen-vacancy centre, luminescence | ΔQ, amu<sup>1/2</sup> Å | S |
|---|---:|---:|
| 64 sites, PBE, Γ, as above | 0.414 | 1.50 |
| 216 sites, PBE, Γ, computed in the same way | 0.576 | 2.46 |
| 64 sites, HSE06, 2 × 2 × 2 k-points ([Alkauskas et al. 2014](../reference/references.md#alkauskas2014)) | | 3.02 |
| 216 sites, HSE06 (the same) | | 3.27 |
| 512 sites, PBE and HSE06 (the same) | 0.62, 0.71 | |
| converged, up to 10648 sites, PBE and HSE06 (the same) | | 2.78, 3.67 |
| measured (the same) | | 3.85 ± 0.05 |

An excited state is computed at Γ alone, one more reason why the smallest cell falls
short. In the paper the factor is within 1 % of the converged one from 512 sites on; the shape of
the spectral function takes thousands.

Large cells are the way to a band that can be compared with a measured one, and hybrid
functionals to its strength. `huang_rhys` takes the matrix of any number of atoms, such as
one put together from the force constants of the crystal and those around the defect;
MDAPY does not put it together.

## Parameters

| Function | Parameters |
|---|---|
| `configuration_displacement(ground, excited)` | the relaxed structures of the two states |
| `huang_rhys(ground, force_constants, *, excited=None, force_difference=None)` | the relaxed ground structure, with `element` or `mass`; the force constants of the ground state in its cell, `Phonons`, `ForceConstants` or an (N, N, 3, 3) or (3N, 3N) array in eV/Å²; and one of the excited structure and the (N, 3) forces of the excited state less those of the ground state in eV/Å |
| `configuration_coordinate(coordinates, ground_energies, excited_energies, *, degree=2)` | places on the path in amu<sup>1/2</sup> Å, the energies of both states there in eV, and the degree of the polynomials fitted, 2 to 6; the quanta are those of the curvature at the minima |

The bands, `luminescence` and `absorption` of both results:

| Parameter | Default | Meaning |
|---|---|---|
| `zero_phonon_line` | | in eV; of the diagram, its own by default |
| `temperature` | 0 | in K, of the phonons before the transition |
| `width` | 0.002 | full width at half maximum of the zero-phonon line in eV, a Lorentzian, which widens the sidebands as well |
| `smearing` | 0.006 | standard deviation in eV of the Gaussian that stands for each mode; that of n phonons is √n times as wide. 0 leaves the modes of the cell sharp |

## Results

| Attribute | Type | Meaning |
|---|---|---|
| **`DisplacementResult`** | | |
| `displacement` | (N, 3) float64 | the displacement of each atom in Å, a column for `with_columns` |
| `delta_r`, `delta_q` | float64 | the root of the sum of their squares, in Å, and with the masses in amu<sup>1/2</sup> Å |
| `along(fractions)` | list of `System` | structures on the path, 0 the ground and 1 the excited one |
| **`HuangRhysResult`** | | |
| `energies`, `partial`, `q` | (3N − 3,) float64 | the quantum of each mode in eV, its Huang–Rhys factor, and the displacement along it in amu<sup>1/2</sup> Å |
| `vectors` | (3N − 3, N, 3) float64 | the polarization vector of each mode |
| `total` | float64 | the Huang–Rhys factor, the mean number of phonons at 0 K |
| `delta_q`, `relaxation_energy` | float64 | the length of `q`, and the energy the phonons take on average in eV |
| `effective_energy` | float64 | the quantum in eV of an oscillator along the displacement |
| `spectral_function(energies, *, smearing=0.006)` | (P,) float64 | the factor per phonon energy in 1/eV |
| `debye_waller(temperature=0)` | float64 | the part of the zero-phonon line without the factor of the photon energy |
| `luminescence(...)`, `absorption(...)` | `LineshapeResult` | the bands |
| **`ConfigurationCoordinateResult`** | | |
| `ground_minimum`, `excited_minimum`, `delta_q` | float64 | the minima and their distance in amu<sup>1/2</sup> Å |
| `ground_quantum`, `excited_quantum` | float64 | the quantum of each state in eV |
| `zero_phonon_line`, `vertical_absorption`, `vertical_emission` | float64 | in eV, of the curves |
| `huang_rhys_absorption`, `huang_rhys_emission` | float64 | the relaxation energy after each transition over the quantum of the state it ends in |
| `residual` | float64 | the largest misfit of the curves in eV |
| `coordinates`, `ground_energies`, `excited_energies`, `ground_curve`, `excited_curve` | float64 | what was given, and the coefficients of the polynomials, from the constant upward |
| `luminescence(...)`, `absorption(...)` | `LineshapeResult` | the bands |
| **`LineshapeResult`** | | |
| `energies`, `intensity` | (P,) float64 | the photon energies in eV, and the photons emitted per time and energy, or the absorption cross-section, in 1/eV with an integral of 1 |
| `spectral` | (P,) float64 | the same without the factor of the photon energy |
| `debye_waller`, `zero_phonon_weight` | float64 | the part of the zero-phonon line in `spectral` and in `intensity` |
| `kind`, `zero_phonon_line`, `temperature` | | what was asked for |

A band measured as energy instead of photons, as many detectors do, has one more factor of
the photon energy. A measured weight of the zero-phonon line is that of the intensity,
`zero_phonon_weight`, larger in luminescence than e<sup>−S</sup>; compare the two like with
like.

## What it leaves out

- **Different phonons in the two states.** `huang_rhys` takes those of the ground state for
  both. That suits the luminescence, which ends in them; the absorption ends in the
  phonons of the excited state. For it, give the relaxed excited structure as `ground`, the
  force constants of the excited state and the ground structure as `excited`, or compare
  with the diagram, which has both curvatures.
- **The Jahn-Teller effect.** An electron in one of two e orbitals moves the atoms between
  several minima, and no one structure is that of the state. A half in each keeps the
  symmetry and leaves the effect out, as here and in
  [Alkauskas et al. (2014)](../reference/references.md#alkauskas2014).
- **The dependence of the transition dipole on the atoms** (the Condon approximation), and
  its size: the bands are normalized.
- **Molecules**, which turn as well as move: their rotations are no vibrations, and are
  refused.

## Errors

`InvalidParameter` is raised for structures in different boxes or with different atoms, for
atoms without a mass, for both or neither of `excited` and `force_difference`, for force
constants of another shape or not symmetric, and for those with a mode, besides the three
translations, that is imaginary or below 0.1 meV: the structure is no minimum of them.
`configuration_coordinate` raises it for a curve without a minimum near the path, and the
bands for a zero-phonon line, `width`, `smearing` or `temperature` out of range, a `width`
so small that the band takes more than some million points, and, of the diagram, an
oscillator so soft or so far displaced that more than 600 of its levels count.

## Definition

With $\mathbf e_k$ the polarization vectors of the ground state, $\hbar\omega_k$ their quanta
and $\Delta\mathbf R$ the displacement from the ground to the excited structure,

$$
q_k = \sum_i \sqrt{m_i}\, \mathbf e_{ki} \cdot \Delta\mathbf R_i
= \frac{1}{\omega_k^2} \sum_i \frac{\mathbf e_{ki} \cdot
(\mathbf F^e_i - \mathbf F^g_i)}{\sqrt{m_i}},
\qquad S_k = \frac{\omega_k q_k^2}{2\hbar}, \qquad S = \sum_k S_k,
$$

the second form that of the forces
([Huang and Rhys 1950](../reference/references.md#huang1950);
[Alkauskas et al. 2014](../reference/references.md#alkauskas2014)). The spectral function of
the transition, against the energy $\varepsilon$ that the phonons take, is the Fourier
transform of the generating function
([Lax 1952](../reference/references.md#lax1952);
[Kubo and Toyozawa 1955](../reference/references.md#kubo1955)):

$$
A(\varepsilon) = \frac{1}{2\pi\hbar} \int e^{i\varepsilon t/\hbar - w|t|/2\hbar}\,
\exp\Big\{\sum_k S_k \Big[ \big((n_k + 1)\, e^{-i\omega_k t} + n_k\, e^{i\omega_k t}\big)
e^{-\sigma^2 t^2/2\hbar^2} - 2n_k - 1 \Big]\Big\}\, dt,
$$

$n_k$ the mean number of phonons at the temperature, $w$ the `width` and $\sigma$ the
`smearing`. The luminescence at the photon energy $E$ is proportional to
$E^3 A(E_\text{ZPL} - E)$ and the absorption to $E\, A(E - E_\text{ZPL})$. The zero-phonon
line has the part $\exp[-\sum_k S_k (2n_k + 1)]$ of $A$. The mean of $\varepsilon$ is
$\sum_k S_k \hbar\omega_k$ at any temperature, and its variance
$\sum_k S_k [(\hbar\omega_k)^2 + \sigma^2] \coth(\hbar\omega_k / 2k_BT)$.

In one dimension the states are two oscillators of quanta $\hbar\Omega_i$ and
$\hbar\Omega_f$, $\Delta Q$ apart, and the band is the sum over their levels of the squares
of the overlaps, those of level $n$ of the initial one weighted by its occupation:

$$
A(\varepsilon) = \sum_{mn} p_n\, |\langle m_f | n_i \rangle|^2\,
\delta\big(\varepsilon - m\hbar\Omega_f + n\hbar\Omega_i\big),
$$

each line with the widths above. With equal quanta at 0 K these are
$e^{-S} S^m / m!$, the first formula with one mode. [How it was checked](../dft/verification.md#luminescence-of-defects).

!!! quote "Please cite"

    [Alkauskas et al. (2014)](../reference/references.md#alkauskas2014) for the bands from
    all phonons;
    [Alkauskas, McCluskey and Van de Walle (2016)](../reference/references.md#alkauskas2016)
    explain the configuration coordinate diagram.

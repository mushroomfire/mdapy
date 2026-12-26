# Luminescence of defects

When a point defect emits or absorbs light, the atoms around it move to new positions, and
part of the energy goes into phonons. The spectrum then shows a sharp zero-phonon line and a
broad sideband next to it. Two functions compute such spectra:

- `huang_rhys` takes all phonons of the cell into account and gives the coupling to each of
  them, with the luminescence and absorption bands.
- `configuration_coordinate` describes the motion by one coordinate. It needs only energies
  along the path between the two structures.

Both accept energies, structures, forces and force constants from any program or potential.
The example uses the [DFT](../dft/excited-states.md) of MDAPY.

The defect is the negative nitrogen-vacancy center in diamond, in the cubic cell of 64
sites. In the excited state a spin-down electron is moved to a higher level, half of it into
each of the two e orbitals. `center`, `options` and `halves` are defined in [Excited
states](../dft/excited-states.md#the-nitrogen-vacancy-centre). Both structures are relaxed
more tightly than energies alone would need. The force constants of the ground state come
from the forces on displaced atoms in the same cell:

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

This takes three minutes on a V100. The rest runs on any computer from the files it writes,
[`ground.xyz`](luminescence/ground.xyz), [`excited.xyz`](luminescence/excited.xyz) and
[`ground.npz`](luminescence/ground.npz):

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

![Huang–Rhys factors of the phonons, and luminescence and absorption bands of the nitrogen-vacancy center](images/luminescence.png)

*Left: coupling of the transition to the phonons of the cell. Each bar is the Huang–Rhys
factor of one mode, and the line is their spectral function, with a Gaussian of 6 meV for
each mode. Right: luminescence below the zero-phonon line and absorption above it. The peak
at the zero-phonon line is cut off.*

This is an example with 64 sites and PBE. It is [not the measured
band](#the-size-of-the-cell).

## In one dimension

The energies of both states along the straight path between the two structures form a
configuration coordinate diagram. `configuration_displacement` gives the structures on this
path:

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

![Configuration coordinate diagram, and the bands from all phonons and from one coordinate](images/luminescence-diagram.png)

*Left: energies of the two states along the path (points) and the fitted parabolas. Right:
the luminescence band from all phonons, and that of the single oscillator along the path.
The oscillator gives equally spaced replicas of the zero-phonon line.*

Here a single oscillator represents all phonons that move the atoms along the path. Its
quantum is an average over them and can also be computed from the force constants, as
`coupling.effective_energy`, which is 0.0784 eV. The two separate calculations agree within
0.3 %, and within 0.2 % with a polynomial of `degree=4`.

For strong coupling, with a Huang–Rhys factor of 10 or more, the replicas merge, and the
width of the band is about right. For weak coupling, as here, the sidebands need all
phonons. In return the diagram includes the different curvatures of the two states, which
`huang_rhys` does not.

## What to give

**Structures.** Both have the same atoms in the same order and the same box. A common shift
of all atoms or other periodic images make no difference, because the mean displacement,
weighted by mass, is subtracted. Relax tightly, to about 0.002 eV/Å, because ΔQ collects the
errors of all atoms.

**Force constants** of the ground state in the cell of the defect, in eV/Å². They can be the
`Phonons` of `phonons(ground, calculator, supercell=1)`, `ForceConstants`, or an array. Read
them from phonopy like this, where the cell of the defect was the unit cell and the
supercell was 1 × 1 × 1:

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

A cheaper functional can be enough for the force constants. [Alkauskas et al.
(2014)](../reference/references.md#alkauskas2014), whose method this is, combined those of
PBE with structures from HSE06.

**Forces instead of the excited structure.** In a harmonic crystal the forces of the excited
state minus those of the ground state, at one structure, are the force constants times the
displacement. They therefore give the same factors:

```python
by_forces = huang_rhys(ground, constants, force_difference=excited["force_difference"])
by_forces.total  # 1.48
```

Take these forces at the excited structure. There, only the ground state pulls the atoms
back, so the two results differ only by its anharmonicity, here 2 %. At the ground structure
the excited state pulls, with its own force constants. These are 10 % stiffer along the
path, and because the factor grows with their square, the result would be 1.88. The forces
decrease faster with the distance from the defect than the displacements do. You can
therefore also combine them with the force constants of a larger cell.

**The zero-phonon line** is the measured one, or the energy difference between the two
relaxed structures. The latter is `zero_phonon_line` of the diagram, here 1.750 eV. Neither
function includes the zero-point energies, which differ between the two states.

## The size of the cell

The phonons are those at Γ of the cell with the defect, so every periodic image vibrates in
the same way, and long acoustic waves are missing. The slowest mode with 64 sites has 58
meV, and with 216 sites 44 meV. Between this mode and the zero-phonon line the computed band
is empty, while the measured band rises there. `smearing` closes the gaps between the modes
but not this one.

The Huang–Rhys factor S also grows with the cell, because the displacements reach further
than its sides:

| Nitrogen-vacancy center, luminescence | ΔQ, amu<sup>1/2</sup> Å | S |
|---|---:|---:|
| 64 sites, PBE, Γ, as above | 0.414 | 1.50 |
| 216 sites, PBE, Γ, computed in the same way | 0.576 | 2.46 |
| 64 sites, HSE06, 2 × 2 × 2 k-points ([Alkauskas et al. 2014](../reference/references.md#alkauskas2014)) | | 3.02 |
| 216 sites, HSE06 (the same) | | 3.27 |
| 512 sites, PBE and HSE06 (the same) | 0.62, 0.71 | |
| converged, up to 10648 sites, PBE and HSE06 (the same) | | 2.78, 3.67 |
| measured (the same) | | 3.85 ± 0.05 |

One more reason for the small factor with 64 sites is that an excited state can only be
computed at Γ. In the paper the factor is within 1 % of the converged one from 512 sites on.
The shape of the spectral function needs thousands of sites.

To compare a band with a measured one, use large cells, and a hybrid functional for the
right strength of the coupling. `huang_rhys` accepts force constants for any number of
atoms. You can combine those of the crystal with those around the defect, but MDAPY has no
function for this.

## Parameters

| Function | Parameters |
|---|---|
| `configuration_displacement(ground, excited)` | the relaxed structures of the two states |
| `huang_rhys(ground, force_constants, *, excited=None, force_difference=None)` | `ground` is the relaxed ground structure, with an `element` or `mass` column. `force_constants` are those of the ground state in this cell: `Phonons`, `ForceConstants`, or an (N, N, 3, 3) or (3N, 3N) array in eV/Å². Give either `excited`, the excited structure, or `force_difference`, the (N, 3) forces of the excited state minus those of the ground state in eV/Å |
| `configuration_coordinate(coordinates, ground_energies, excited_energies, *, degree=2)` | `coordinates` are places on the path in amu<sup>1/2</sup> Å, and the energies are those of both states there in eV. `degree` is that of the fitted polynomials, from 2 to 6. The quanta follow from the curvature at the minima |

The methods `luminescence` and `absorption` of both results take these parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `zero_phonon_line` | | the energy of the zero-phonon line in eV. The diagram uses its own by default |
| `temperature` | 0 | the temperature in K of the phonons before the transition |
| `width` | 0.002 | the full width at half maximum of the zero-phonon line in eV, a Lorentzian. It widens the sidebands as well |
| `smearing` | 0.006 | the standard deviation in eV of the Gaussian that replaces each mode. For a sideband with n phonons it is √n times as wide. 0 leaves the modes sharp |

## Results

| Attribute | Type | Meaning |
|---|---|---|
| **`DisplacementResult`** | | |
| `displacement` | (N, 3) float64 | the displacement of each atom in Å, which `with_columns` can add to the system |
| `delta_r`, `delta_q` | float64 | the root of the sum of the squared displacements in Å, and the same weighted by the masses in amu<sup>1/2</sup> Å |
| `along(fractions)` | list of `System` | structures on the path, where 0 is the ground structure and 1 the excited one |
| **`HuangRhysResult`** | | |
| `energies`, `partial`, `q` | (3N − 3,) float64 | for each mode its quantum in eV, its Huang–Rhys factor, and the displacement along it in amu<sup>1/2</sup> Å |
| `vectors` | (3N − 3, N, 3) float64 | the polarization vector of each mode |
| `total` | float64 | the Huang–Rhys factor, which is the mean number of phonons created at 0 K |
| `delta_q`, `relaxation_energy` | float64 | the length of `q` in amu<sup>1/2</sup> Å, and the mean energy in eV that the phonons take |
| `effective_energy` | float64 | the quantum in eV of a single oscillator along the displacement |
| `spectral_function(energies, *, smearing=0.006)` | (P,) float64 | the Huang–Rhys factor per phonon energy in 1/eV |
| `debye_waller(temperature=0)` | float64 | the fraction of the zero-phonon line in the spectral function, without the factor of the photon energy |
| `luminescence(...)`, `absorption(...)` | `LineshapeResult` | the bands |
| **`ConfigurationCoordinateResult`** | | |
| `ground_minimum`, `excited_minimum`, `delta_q` | float64 | the minima and their distance in amu<sup>1/2</sup> Å |
| `ground_quantum`, `excited_quantum` | float64 | the quantum of each state in eV |
| `zero_phonon_line`, `vertical_absorption`, `vertical_emission` | float64 | the energy between the two minima, and between the two curves at the ground and at the excited minimum, in eV |
| `huang_rhys_absorption`, `huang_rhys_emission` | float64 | the relaxation energy after each transition divided by the quantum of the state in which it ends |
| `residual` | float64 | the largest deviation of the given energies from the curves in eV |
| `coordinates`, `ground_energies`, `excited_energies`, `ground_curve`, `excited_curve` | float64 | the input, and the coefficients of the polynomials with the constant first |
| `luminescence(...)`, `absorption(...)` | `LineshapeResult` | the bands |
| **`LineshapeResult`** | | |
| `energies`, `intensity` | (P,) float64 | the photon energies in eV, and the band in 1/eV with an integral of 1. The band is the number of photons emitted per time and energy, or the absorption cross-section |
| `spectral` | (P,) float64 | the band without the factor of the photon energy |
| `debye_waller`, `zero_phonon_weight` | float64 | the fraction of the zero-phonon line in `spectral` and in `intensity` |
| `kind`, `zero_phonon_line`, `temperature` | | what you asked for |

**Comparing with experiments.** Many detectors measure energy instead of photons. Such a
band has one more factor of the photon energy. The measured weight of the zero-phonon line
is the fraction of the intensity, so compare it with `zero_phonon_weight`. In luminescence
this is larger than e<sup>−S</sup>.

## What it leaves out

- **Different phonons in the two states.** `huang_rhys` uses those of the ground state for
  both. This suits luminescence, which ends in the ground state. Absorption ends in the
  excited state. For absorption, give the excited structure as `ground`, the force constants
  of the excited state, and the ground structure as `excited`. The diagram also shows how
  much this matters, because it has both curvatures.
- **The Jahn–Teller effect.** An electron in one of two e orbitals moves the atoms between
  several minima, so no single structure represents the state. Half an electron in each
  orbital keeps the symmetry and leaves the effect out, as here and in [Alkauskas et al.
  (2014)](../reference/references.md#alkauskas2014).
- **The transition dipole.** Its dependence on the positions of the atoms is neglected (the
  Condon approximation). Its size is not computed, and the bands are normalized.
- **Molecules.** They can rotate, and rotations are not vibrations. Molecules are therefore
  refused.

## Errors

`huang_rhys` and `configuration_displacement` raise `InvalidParameter` when

- the two structures have different boxes or different atoms, or an atom has no mass;
- both or neither of `excited` and `force_difference` are given;
- the force constants have the wrong shape, are not symmetric or belong to other atoms;
- a mode other than the three translations is imaginary or below 0.1 meV, so that the
  structure is not a minimum.

`configuration_coordinate` raises it when a curve has no minimum near the path, when
`degree` is not from 2 to 6, or when there are fewer coordinates than coefficients.
`luminescence` and `absorption` raise it when a parameter is out of range, or when `width`
is so small that the band needs more than about 1.4 million points. Those of the diagram
also raise it when an oscillator is so soft, or the two states so far apart, that more than
600 of its levels are needed.

## Definition

Let $\mathbf e_k$ be the polarization vectors of the phonons of the ground state,
$\hbar\omega_k$ their quanta, and $\Delta\mathbf R$ the displacement from the ground to the
excited structure. The displacement along mode $k$ and its Huang–Rhys factor are ([Huang and
Rhys 1950](../reference/references.md#huang1950); [Alkauskas et al.
2014](../reference/references.md#alkauskas2014))

$$
q_k = \sum_i \sqrt{m_i}\, \mathbf e_{ki} \cdot \Delta\mathbf R_i
= \frac{1}{\omega_k^2} \sum_i \frac{\mathbf e_{ki} \cdot
(\mathbf F^e_i - \mathbf F^g_i)}{\sqrt{m_i}},
\qquad S_k = \frac{\omega_k q_k^2}{2\hbar}, \qquad S = \sum_k S_k,
$$

where $m_i$ is the mass of atom $i$. The second form of $q_k$ uses the forces
$\mathbf F^e_i$ and $\mathbf F^g_i$ of the excited and the ground state.

The spectral function $A$ gives the probability that the phonons take the energy
$\varepsilon$. It is the Fourier transform of the generating function ([Lax
1952](../reference/references.md#lax1952); [Kubo and Toyozawa
1955](../reference/references.md#kubo1955)):

$$
A(\varepsilon) = \frac{1}{2\pi\hbar} \int e^{i\varepsilon t/\hbar - w|t|/2\hbar}\,
\exp\Big\{\sum_k S_k \Big[ \big((n_k + 1)\, e^{-i\omega_k t} + n_k\, e^{i\omega_k t}\big)
e^{-\sigma^2 t^2/2\hbar^2} - 2n_k - 1 \Big]\Big\}\, dt,
$$

where $n_k$ is the mean number of phonons at the temperature, $w$ the `width` and $\sigma$
the `smearing`. The luminescence at the photon energy $E$ is proportional to
$E^3 A(E_\text{ZPL} - E)$, and the absorption to $E\, A(E - E_\text{ZPL})$, where
$E_\text{ZPL}$ is the energy of the zero-phonon line.

The fraction of the zero-phonon line in $A$ is $\exp[-\sum_k S_k (2n_k + 1)]$. Without the
Lorentzian width, the mean of $\varepsilon$ is $\sum_k S_k \hbar\omega_k$ at any
temperature, and its variance is
$\sum_k S_k [(\hbar\omega_k)^2 + \sigma^2] \coth(\hbar\omega_k / 2k_BT)$.

In one dimension the two states are oscillators with the quanta $\hbar\Omega_i$ (initial)
and $\hbar\Omega_f$ (final), whose minima are $\Delta Q$ apart. The band is a sum over the
levels $n$ of the initial and $m$ of the final oscillator:

$$
A(\varepsilon) = \sum_{mn} p_n\, |\langle m_f | n_i \rangle|^2\,
\delta\big(\varepsilon - m\hbar\Omega_f + n\hbar\Omega_i\big),
$$

where $p_n$ is the occupation of level $n$. Each line gets the widths described above. With
equal quanta at 0 K the weights are $e^{-S} S^m / m!$, which is the first formula with a
single mode. See [how it was checked](../dft/verification.md#luminescence-of-defects).

!!! quote "Please cite"

    [Alkauskas et al. (2014)](../reference/references.md#alkauskas2014) for the bands from
    all phonons. [Alkauskas, McCluskey and Van de Walle
    (2016)](../reference/references.md#alkauskas2016) explain the configuration coordinate
    diagram.

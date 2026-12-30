# Free energy curvature

`SelfConsistentPhonons.curvature` tells you whether a crystal is stable at a temperature. It
computes how the free energy changes when the mean places of the atoms shift a little. If the
free energy rises for every shift, the crystal is stable. If it falls along one of them, the
crystal turns into another structure. When one squared frequency goes smoothly through zero as
the temperature changes, there is a phase transition of second order at that point.

[Self-consistent phonons](self-consistent-phonons.md) alone cannot tell you this, because they
belong to a harmonic crystal that exists, and so their frequencies are real even where the
crystal is not stable. The curvature adds what they leave out: the third and fourth derivatives
of the energy, averaged over the motion of the atoms. The result is again a set of
[`Phonons`](phonons.md#results), whose frequencies become imaginary where the crystal is
unstable. They are the static phonons of the crystal at the temperature.

The example is the cubic perovskite RbCaF<sub>3</sub>. Below 193 K, the CaF<sub>6</sub> octahedra
rotate against each other and the crystal becomes tetragonal ([Almairac et al.
(1977)](../reference/references.md#almairac1977)). The rotation is a phonon with the wave vector
R. The forces come from a universal [MIRAP](../simulation/potentials/mirap.md) model:

<!-- skip-test -->
```python
from mdapy import System
from mdapy.calculators import MIRAP
from mdapy.properties.phonons import self_consistent_phonons
from mdapy.simulation import minimize

# https://github.com/mushroomfire/MIRAP_models/releases/download/v1.0/mirap-m-omat.txt.xz
potential = MIRAP("mirap-m-omat.txt.xz")
places = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
crystal = System(
    [[4.5 * x for x in place] for place in places],
    4.5,
    elements=["Rb", "Ca", "F", "F", "F"],
)
cell = minimize(crystal, potential, cell="isotropic").system

temperatures, start = [500.0, 400.0, 300.0, 250.0, 200.0, 150.0], None
points = []
for temperature in temperatures:
    result = self_consistent_phonons(
        cell, potential, temperature, supercell=4, start=start, tolerance=0.01
    )
    start = result.phonons
    curvature = result.curvature(cutoff_third=4.6, cutoff_fourth=3.7)
    squares, errors = curvature.squared_frequencies([0.5, 0.5, 0.5])  # R
    points.append((start.frequencies([0.5, 0.5, 0.5])[0] ** 2, squares[0], errors[0]))
    print(temperature, points[-1])  # THz²
```

<!-- skip-test -->
```python
import numpy as np

from mdapy.visualization import plot

hot, squares, errors = np.array(points).T
with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(temperatures, hot, "s-", color="0.6", label="self-consistent phonons")
    ax.errorbar(
        temperatures, squares, errors, fmt="o-", color="#0072B2", label="curvature"
    )
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Squared frequency at R (THz²)")
    ax.legend(frameon=False)
    plot.save(fig, "images/free-energy-curvature", formats=("png",))
```

![Squared frequency of the soft mode of cubic rubidium calcium fluoride](images/free-energy-curvature.png)

*Squared frequency of the octahedral rotation at R in cubic RbCaF<sub>3</sub>, in the box of the
crystal at rest: self-consistent phonons (gray) and curvature (blue) with standard errors. The
self-consistent frequency stays real at all temperatures. The curvature passes through zero at
about 280 K, and below that the cubic crystal is unstable.*

The model puts the transition about 90 K above the measured one. The result depends on the model,
on the volume, which is that of the crystal at rest here, and on the supercell. The calculation
takes one to three minutes for each temperature on the processor of a laptop, about half of it
for the curvature.

## Parameters

`SelfConsistentPhonons.curvature(cutoff_third, cutoff_fourth=None, *, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `cutoff_third` | float64 | | Å | the third derivatives are computed for three atoms, each no farther than this from the other two. The largest value is half the shortest vector of the supercell, less 0.001 Å |
| `cutoff_fourth` | float64 or `None` | `None` | Å | the same for the fourth derivatives and four atoms. `None` leaves them out |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which raises `Cancelled` |

The method uses the supercells that `self_consistent_phonons` has already computed, so it needs
no new forces. The temperature and the statistics are those of the self-consistent phonons.

**Converge the self-consistent phonons first.** The curvature is right only for a result that is
`converged`. A soft mode needs a smaller `tolerance` than other properties, because the tolerance
is an average over all modes, and the error of a soft mode is larger than the average. Look at
the error of the squared frequency, and lower `tolerance` until the error is small enough for
your question.

**Check the supercell.** A soft mode depends on the motion of all other modes, and a small
supercell contains few of them. In a supercell of 2 × 2 × 2 cells, which also contains the wave
vector R, the transition in the example comes out at about 70 K instead of 280 K. The example
was not computed in a supercell of 6 × 6 × 6 cells, where the temperature may still change.
Repeat the calculation in a larger supercell before you trust a transition temperature.

**The cutoffs.** Start with the distance of the second neighbors, and increase it until the
squared frequencies no longer change. The number of free parameters grows quickly with the
cutoff, most of all for the fourth derivatives, so a shorter `cutoff_fourth` than `cutoff_third`
is often enough.

**With or without the fourth derivatives.** The term of the third derivatives alone is called the
bubble. It is cheaper and usually the larger part. Because it lowers the squared frequencies, it
can make a crystal look less stable than it is. Close to a transition, or when the atoms move
far, pass `cutoff_fourth` too. The result contains both, so you can compare them: `bubble` is
without the fourth derivatives and `phonons` is with them.

## Results

The method returns a `FreeEnergyCurvature`:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `phonons` | `Phonons` | | the phonons of the curvature. An imaginary frequency means that the crystal is not stable |
| `bubble` | `Phonons` | | the same without the fourth derivatives. Without `cutoff_fourth`, it is `phonons` itself |
| `squared_frequencies(q)` | two float64 arrays | THz² | the squares of the frequencies at one or several wave vectors, in ascending order, and their standard errors. A square is negative for an imaginary frequency |
| `wave_vectors` | (S, 3) float64 | | the wave vectors that fit into the supercell of S cells, the first one Γ, in units of the reciprocal lattice vectors |
| `frequency_error` | float64 | THz | the standard error of the frequencies, as a root mean square over the modes at `wave_vectors` |
| `constants` | `ForceConstants` | | the self-consistent force constants of second order, and the averaged third and fourth derivatives |
| `temperature`, `quantum` | float64, bool | K | the temperature and the statistics |

Look at the squared frequencies rather than at the frequencies near a transition. The square
changes smoothly through zero, and its error stays finite there. The errors of soft modes are
somewhat too large when the calculation took many rounds, by up to a factor of two in our tests.

To test the stability of a crystal, look for the lowest square at all wave vectors of the
supercell. The three modes at Γ that move the whole crystal are zero, so leave Γ out, or look at
its other modes separately. This example does so for body-centered cubic magnesium:

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import primitive_cell, self_consistent_phonons
from mdapy.simulation import minimize

potential = EAM.zhou(["Mg"])
crystal = build_crystal("bcc", 3.57, elements="Mg")
cell = primitive_cell(minimize(crystal, potential, cell="isotropic").system)
result = self_consistent_phonons(cell, potential, 100.0, supercell=4, tolerance=0.01)
curvature = result.curvature(3.7, 3.7)
squares, errors = curvature.squared_frequencies(curvature.wave_vectors)
print(squares[1:, 0].min())  # 0.3 THz²: stable against small shifts
```

!!! warning "A positive curvature covers small shifts only"
    The crystal may still have a structure of lower free energy behind a barrier. In molecular
    dynamics at 100 K with the same potential, this magnesium crystal leaves the bcc structure,
    although all squares are positive. A transition of first order therefore does not show in the
    curvature. To find it, compare the [free energies](free-energy.md) of the two structures.

### The averaged derivatives

`constants` contains averages over the motion of the atoms. They differ from the derivatives at
rest, which [`force_constants`](force-constants.md) fits to small displacements, and the
difference grows with the temperature. You can pass `constants` to other functions that need
third order force constants, such as [`thermal_conductivity`](thermal-conductivity.md).

### Compared with molecular dynamics

[`thermal_phonons`](thermal-phonons.md) finds the same curvature from the real density of the
atoms in classical molecular dynamics, without the approximation of a Gaussian density. The two
agree while the motion is weakly anharmonic. For copper at 300 K with an EAM potential and
`quantum=False`, they agree within 0.02 THz, whereas the self-consistent phonons lie up to 0.15
THz higher. For RbCaF<sub>3</sub> at 300 K in a supercell of 2 × 2 × 2 cells, the soft mode at R
has 1.4 THz in the self-consistent phonons, 1.0 THz in the curvature and 1.2 THz in the dynamics.
The difference that remains is that of the Gaussian density: computing the curvature in another
way, from the mean forces on shifted atoms, gives the same 1.0 THz.

## Errors

`curvature` raises

- `InvalidParameter` when a cutoff is not positive or is too long for the supercell, when there are
  too few frames for the free force constants, or when the cutoffs need more than 2 GB of memory;
- `InvalidParameter` when the self-consistent phonons are not a minimum of the free energy with these
  fourth derivatives. This happens when there are too few frames, or when the calculation is about
  to have no solution any more because the vibrations no longer hold the crystal in this structure;
- `Cancelled` when it is cancelled.

## Definition

Let $F(R)$ be the free energy of the self-consistent phonons when the mean places of the atoms
are held at $R$. Its slope is the mean slope of the potential energy, $\langle\partial V\rangle$.
The curvature follows from how the self-consistent density changes with $R$ ([Bianco et al.
(2017)](../reference/references.md#bianco2017)). With $\Phi$, $\Phi_3$ and $\Phi_4$ the averages
of the second, third and fourth derivatives over the density, and $C$ the covariance of the
displacements,

$$
\frac{\partial^2 F}{\partial R\,\partial R} = \Phi + \tfrac12\, \Phi_3 : \frac{\partial C}{\partial R},
\qquad
\frac{\partial C}{\partial R} = 2\Lambda : \Big(\Phi_3 + \tfrac12\, \Phi_4 : \frac{\partial C}{\partial R}\Big),
$$

which is $\Phi + \Phi_3\,\Lambda\,(1 - \Phi_4\Lambda)^{-1}\,\Phi_3$. The bubble is this
expression without $\Phi_4$. Between two modes $\mu$ and $\nu$ of the self-consistent phonons, in
mass-weighted coordinates,

$$
\Lambda_{\mu\nu} = \frac{\hbar}{4\,\omega_\mu\omega_\nu}
\left[ \frac{n_\mu - n_\nu}{\omega_\mu - \omega_\nu} - \frac{1 + n_\mu + n_\nu}{\omega_\mu + \omega_\nu} \right],
$$

with the occupation numbers $n$ of quantum statistics; for classical statistics it is $-k_B T /
(2\,\omega_\mu^2\omega_\nu^2)$.

MDAPY fits $\Phi_3$ and $\Phi_4$ to the forces by least squares, with the symmetry of the
crystal, and weights the frames as the self-consistent phonons do. For a Gaussian density, the
quadratic and cubic coefficients of the polynomial that fits the forces best are exactly the
averaged derivatives. The curvature is computed in the supercell. Its values are therefore exact
at `wave_vectors` and interpolated between them. The errors come from ten groups of frames, by
leaving out one group at a time.

The curvature is a static property. MDAPY does not compute how the third derivatives broaden the
lines at a finite frequency here.

!!! quote "Please cite"
    [Bianco et al. (2017)](../reference/references.md#bianco2017) for the curvature, and [Errea et al.
    (2014)](../reference/references.md#errea2014) for the self-consistent phonons.

# Masses, boundaries and the full solution

On the page about the [thermal conductivity from phonons](thermal-conductivity.md), phonons
scatter only with each other, and each one loses its heat on its own. This page adds what a
real sample has and that calculation leaves out: isotopes and alloying atoms, grain
boundaries, the fields of a polar crystal, the collisions that pass heat on instead of
stopping it, and the heat that waves carry between two modes. Each is one argument of
`thermal_conductivity`, or already part of its result.

The examples use copper with the force constants of that page:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize


def constants_of(cell, potential, supercell, count, cutoff_third):
    moved = displaced_supercells(
        cell, supercell=supercell, method="random", count=count, seed=1
    )
    frames = [
        s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
    ]
    return force_constants(cell, frames, cutoff_third=cutoff_third)


potential = EAM.zhou(["Cu"])
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
constants = constants_of(primitive_cell(crystal), potential, 4, 2, 4.5)
```

## Isotopes and alloys { #masses }

An atom that is heavier or lighter than its neighbors scatters phonons, even if its bonds are
the same. Natural copper contains two isotopes, and `mass_variances=True` includes the
natural isotopes of every element:

```python
plain = thermal_conductivity(constants, [100.0, 300.0], mesh=11)
natural = thermal_conductivity(constants, [100.0, 300.0], mesh=11, mass_variances=True)
plain.kappa[:, 0, 0]  # W/(m K): 21.9 at 100 K, 7.70 at 300 K
natural.kappa[:, 0, 0]  # 21.2 and 7.62
```

What counts is the variance of the mass at each site, relative to the square of its mean.
For isotopes of your own, pass one number for each element, such as `{"Cu": 0.0}`, or one for
each atom of the cell.

A random alloy can be treated in the same way, as a crystal whose atoms all have the mean
mass. `mdapy.elements.mass_variances` computes the variance from the composition of a site,
isotopes included. Here some atoms of copper are replaced by gold, which is three times as
heavy:

```python
from mdapy.elements import atomic_masses, mass_variances
from mdapy.properties.phonons import ForceConstants

copper, gold = atomic_masses(["Cu", "Au"])
parts = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]  # of gold
alloys = []
for part in parts:
    site = {"Cu": 1 - part, "Au": part} if part else "Cu"
    mean = (1 - part) * copper + part * gold
    mixed = ForceConstants(
        constants.cell.with_columns(mass=[mean]),
        constants.supercell,
        constants.second,
        constants.third,
    )
    alloys.append(
        thermal_conductivity(
            mixed, [100.0, 300.0], mesh=11, mass_variances=mass_variances([site])
        )
    )
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    for t, temperature in enumerate((100, 300)):
        kappa = [alloy.kappa[t, 0, 0] for alloy in alloys]
        left.plot(100 * np.array(parts), kappa, marker="o", label=f"{temperature} K")
    left.set(xlabel="Gold (at. %)", ylabel="κ (W/(m K))", ylim=(0, None))
    left.legend()
    alloy = alloys[3]  # 1 % of gold
    right.scatter(alloy.frequencies, alloy.gamma[1], s=4, label="phonons")
    right.scatter(alloy.frequencies, alloy.gamma_masses, s=4, label="masses")
    right.set(xlabel="Frequency (THz)", ylabel="Γ/2π at 300 K (THz)", ylim=(0, None))
    right.legend()
    plot.save(fig, "images/heat-masses", formats=("png",))
```

![Thermal conductivity of copper with some gold](images/heat-masses.png)

*Copper with atoms of the mass of gold. Left: the conductivity against the part of gold.
Right: half the linewidth of each mode at 300 K for 1 % of gold, from the scattering by other
phonons and by the masses. The masses scatter the modes of high frequency most.*

!!! warning "What this leaves out"
    Only the masses differ here. The force constants stay those of the crystal that you pass,
    although gold also stretches the bonds around it. The scattering is computed to lowest
    order, for atoms placed at random and one at a time.

## Boundaries { #boundaries }

In a small sample or in fine grains, phonons also scatter at the boundaries. With `boundary`,
a length in Å, each mode is stopped at the rate of its group velocity divided by this length:

```python
sizes = np.geomspace(10.0, 1e5, 9)
grains = [
    thermal_conductivity(constants, [300.0], mesh=11, boundary=size).kappa[0, 0, 0]
    for size in sizes
]  # 1.6 W/(m K) at 10 Å, 5.3 at 100 Å and 7.3 at 1000 Å
```

The length is that of the sample or the mean size of the grains. MDAPY does not distinguish
between directions. It treats every boundary as completely rough, so no phonon keeps its
direction along the surface.

## Which phonons carry the heat { #which-phonons }

To see how small a grain must be before it matters, look at how far the phonons travel.
`by_mean_free_path` returns the part of the conductivity that comes from the modes with a
mean free path up to each length, and `by_frequency` the part up to each frequency:

```python
lengths, shorter = plain.by_mean_free_path()  # Å, (T, 200, 3, 3) W/(m K)
frequencies, lower = plain.by_frequency()  # THz

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    for t, temperature in enumerate((100, 300)):
        total = plain.kappa[t, 0, 0]
        left.plot(lengths, shorter[t, :, 0, 0] / total)
        right.plot(frequencies, lower[t, :, 0, 0] / total, label=f"{temperature} K")
    left.plot(sizes, np.array(grains) / plain.kappa[1, 0, 0], "k:", label="grains")
    left.set(xlabel="Length (Å)", ylabel="Part of κ", xscale="log", ylim=(0, 1.05))
    left.legend(loc="lower right")
    right.set(xlabel="Frequency (THz)", ylabel="Part of κ", ylim=(0, 1.05))
    right.legend(loc="lower right")
    plot.save(fig, "images/heat-carriers", formats=("png",))
```

![Part of the conductivity by mean free path and frequency](images/heat-carriers.png)

*Copper. Left: the part of the conductivity from phonons with mean free paths up to a length,
and the conductivity of grains of that size at 300 K relative to the crystal. Right: the part from
phonons up to a frequency. At 300 K half of the heat travels less than 45 Å.*

## Polar crystals { #polar-crystals }

In a polar crystal, the electric fields of the vibrations change the frequencies and
velocities of the optical modes near Γ. Add this correction to the
[phonons](phonons.md#polar-crystals), and pass them:

<!-- skip-test -->
```python
# epsilon and born_charges: of the crystal, for example from MDAPY's DFT
phonons = constants.phonons().with_dielectric(epsilon, born_charges)
result = thermal_conductivity(constants, 300.0, mesh=11, phonons=phonons)
```

The frequencies, polarizations and velocities are then those of `phonons`. The third order
stays that of `constants`. At Γ itself the correction depends on the direction, and MDAPY
leaves it out there. This single point of the mesh matters less as the mesh gets finer.

## The full Boltzmann equation { #direct-solution }

The relaxation-time approximation counts every collision as a loss of heat. But when two
phonons merge into one that travels on in the same direction, the heat travels on too. The
collisions that really stop the heat are those in which the crystal takes up momentum, the
umklapp processes. `method="direct"` solves the linearized Boltzmann equation, with the
exchange between all modes:

```python
temperatures = np.arange(100.0, 801.0, 50.0)
relaxed = thermal_conductivity(constants, temperatures, mesh=11)
direct = thermal_conductivity(constants, temperatures, mesh=11, method="direct")
relaxed.kappa[4, 0, 0], direct.kappa[4, 0, 0]  # 7.70 and 10.34 W/(m K) at 300 K
```

For copper this adds a third. The difference is large in crystals of light atoms with strong
bonds, such as diamond, and at low temperature, where umklapp processes are rare. It is small
where these dominate.

The direct solution needs a matrix of (9 n Q)² numbers for each temperature, for n atoms in
the cell and Q irreducible wave vectors. For copper on a mesh of 19 that is 31 MB, and the
calculation takes 1.5 s instead of 0.9 s. When the matrices would need more than half of the
memory of the machine, MDAPY refuses before it starts. Take fewer temperatures at once or a
coarser mesh then. On a [GPU](thermal-conductivity.md#on-a-gpu) the matrices stay in the
memory of the card if they fit, and otherwise in that of the machine.

At a few kelvin, only phonons with very long waves are left, and a coarse mesh does not
contain them. The matrix then has no meaningful solution, and MDAPY raises an error instead
of returning a number.

## Coherences { #coherences }

So far each phonon is a particle that carries heat with its group velocity. In a crystal with
many modes close in frequency, a wave can also pass heat from one mode to another at the same
wave vector ([Simoncelli et al. (2022)](../reference/references.md#simoncelli2022)). This
part matters in complex crystals with a low conductivity, and it is what remains in a glass.
`kappa_coherences` contains it, with either method, and the total is the sum:

```python
alloy_potential = EAM.zhou(["Cu", "Ni"])
disordered = build_crystal("fcc", 3.58, elements="Cu", repeat=(2, 1, 1)).with_columns(
    element=["Ni", "Cu", "Cu", "Ni", "Cu", "Ni", "Ni", "Cu"]
)
disordered = minimize(
    disordered, alloy_potential, cell="full", max_stress=1e-4, max_force=1e-6
).system
result = thermal_conductivity(
    constants_of(disordered, alloy_potential, (2, 3, 3), 12, 2.8), temperatures, mesh=3
)
total = result.kappa + result.kappa_coherences

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(temperatures, direct.kappa[:, 0, 0], label="direct")
    left.plot(temperatures, relaxed.kappa[:, 0, 0], label="relaxation")
    left.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    left.legend()
    carried = np.trace(result.kappa, axis1=1, axis2=2) / 3
    coherent = np.trace(result.kappa_coherences, axis1=1, axis2=2) / 3
    right.plot(temperatures, carried, label="group velocities")
    right.plot(temperatures, coherent, label="coherences")
    right.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    right.legend()
    plot.save(fig, "images/heat-direct", formats=("png",))
```

![Direct solution for copper, coherences in an alloy](images/heat-direct.png)

*Left: copper in the relaxation-time approximation and by the direct solution. Right: a cell of
four copper and four nickel atoms. The heat carried with the group velocities falls as 1/T,
the part of the coherences more slowly. Its share of the total grows from 5 % at 100 K to 15 %
at 800 K.*

In a simple crystal such as copper the coherences are a small error of the mesh. A mesh of
high symmetry has many wave vectors at which two modes share one frequency, and MDAPY counts
the exchange between these two here. The number of these wave vectors falls with a finer mesh:
at 300 K the coherences of copper are 0.40 W/(m K) on a mesh of 9 and 0.21 on one of 19, of
which 0.12 are between modes of different frequencies.

## How these add up { #how-these-add-up }

The scattering by phonons, masses and boundaries adds up: the lifetime of a mode comes from
the sum of `gamma`, `gamma_masses` and `gamma_boundary`. All arguments work together and with
both methods. The [table of results](thermal-conductivity.md#results) lists where to find each
part.

## Definition { #definition }

With the notation of the [three-phonon scattering](thermal-conductivity.md#definition),
atoms $b$ of the cell with a variance $g_b = \langle (m_b/\langle m_b\rangle - 1)^2 \rangle$ of
their mass scatter a mode at the rate ([Tamura (1983)](../reference/references.md#tamura1983))

$$
2\Gamma^{\mathrm m}_\lambda = \frac{\pi}{2N}\, \omega_\lambda^2 \sum_{\lambda'}
\delta(\omega_\lambda - \omega_{\lambda'}) \sum_b g_b
\Big|\sum_\alpha e^*_{b\alpha}(\lambda)\, e_{b\alpha}(\lambda')\Big|^2 ,
$$

and boundaries at a distance $L$ at the rate $2\Gamma^{\mathrm b}_\lambda =
|\mathbf v_\lambda|/L$. The natural variances come from the isotopic compositions and masses
of the [NIST Standard Reference Database 144](https://www.nist.gov/pml/atomic-weights-and-isotopic-compositions-relative-atomic-masses),
whose compositions are those of IUPAC ([Berglund and Wieser
(2011)](../reference/references.md#berglund2011)).

In a gradient of the temperature, the occupation of each mode changes by
$-\,(\partial n_\lambda/\partial T)\,\mathbf F_\lambda\cdot\nabla T$. The vector
$\mathbf F_\lambda$, `mean_free_paths`, is $\mathbf v_\lambda \tau_\lambda$ in the
relaxation-time approximation. The direct solution finds it from ([Chaput
(2013)](../reference/references.md#chaput2013))

$$
\sum_{\lambda'} \Omega_{\lambda\lambda'}\, s_{\lambda'} \omega_{\lambda'} \mathbf F_{\lambda'}
= s_\lambda \omega_\lambda \mathbf v_\lambda, \qquad
s_\lambda = \sqrt{n_\lambda (n_\lambda + 1)},
$$

with the symmetric collision matrix $\Omega$, whose diagonal is $2\Gamma_\lambda$ and whose
other elements are those of the scattering from one mode to another. MDAPY reduces the
equation to the irreducible wave vectors and solves it with conjugate gradients. With either
method the conductivity is

$$
\kappa_{\alpha\beta} = \frac{1}{NV} \sum_\lambda C_\lambda\, v_{\lambda\alpha} F_{\lambda\beta} .
$$

Modes of the same frequency exchange their mean with others. Where their velocities differ
from this mean, as for opposite velocities at the boundary of the zone, the difference decays
with the lifetime.

The coherences follow from the velocity operator between two modes $s$ and $s'$ at one wave
vector ([Simoncelli et al. (2019)](../reference/references.md#simoncelli2019),
[(2022)](../reference/references.md#simoncelli2022)),

$$
\mathbf V_{ss'}(\mathbf q) = \frac{1}{\omega_s + \omega_{s'}}
\Big\langle e_s \Big| \frac{\partial D(\mathbf q)}{\partial \mathbf q} \Big| e_{s'} \Big\rangle ,
$$

where $D$ is the dynamical matrix whose phases are those of the positions of the atoms, not
those of their cells. With this choice the total does not depend on which cell you take for
the crystal. The total is

$$
\kappa^{\mathrm{total}}_{\alpha\beta} = \frac{1}{NV} \sum_{\mathbf q s s'}
\frac{\omega_s + \omega_{s'}}{4} \Big(\frac{C_s}{\omega_s} + \frac{C_{s'}}{\omega_{s'}}\Big)
\,\mathrm{Re}\big(V^\alpha_{ss'} V^{\beta *}_{ss'}\big)\,
\frac{\Gamma_s + \Gamma_{s'}}{(\omega_s - \omega_{s'})^2 + (\Gamma_s + \Gamma_{s'})^2} ,
$$

and `kappa_coherences` is this total less the conductivity of the group velocities in the
relaxation-time approximation.

!!! quote "Please cite"

    [Tamura (1983)](../reference/references.md#tamura1983) for scattering by masses,
    [Chaput (2013)](../reference/references.md#chaput2013) for the direct solution, and
    [Simoncelli et al. (2019)](../reference/references.md#simoncelli2019) for the coherences.

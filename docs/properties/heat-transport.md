# Masses, boundaries and the full solution

On the page about the [thermal conductivity from phonons](thermal-conductivity.md), phonons
scatter only with each other, and each one loses its heat on its own. This page adds what a
real sample has and that calculation leaves out: isotopes and alloying atoms, grain
boundaries, collisions of four phonons, the fields of a polar crystal, the collisions that
pass heat on instead of stopping it, and the heat that waves carry between two modes. Each is
one argument of `thermal_conductivity`, or already part of its result.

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

## Four phonons { #four-phonons }

At high temperature, collisions of four phonons become frequent too. One phonon can split into
three, three can merge into one, and two can turn into two others. `four_phonons=True` adds
them. They come from the [fourth order force constants](force-constants.md#fourth-order), so
the fit needs `cutoff_fourth`. This example uses silicon with the
[Stillinger–Weber potential](../simulation/potentials/stillinger-weber.md):

```python
from pathlib import Path

from mdapy.calculators import StillingerWeber

Path("Si.sw").write_text(
    "Si Si Si 2.1683 2.0951 1.80 21.0 1.20 -0.333333333333 7.049556277 0.6022245584 4.0 0.0 0.0\n"
)
sw = StillingerWeber("Si.sw")
crystal = minimize(
    build_crystal("diamond", 5.431, elements="Si"), sw, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)
moved = displaced_supercells(
    cell, supercell=4, method="random", displacement=0.03, count=10, seed=1
)
frames = [s.with_columns(forces=sw.compute(s, ("forces",)).forces) for s in moved]
silicon = force_constants(cell, frames, cutoff_third=4.0, cutoff_fourth=4.0)

hot = np.arange(300.0, 1301.0, 100.0)
three = thermal_conductivity(silicon, hot, mesh=7)
four = thermal_conductivity(silicon, hot, mesh=7, four_phonons=True)
three.kappa[[0, 9], 0, 0]  # W/(m K): 465 at 300 K, 103 at 1200 K
four.kappa[[0, 9], 0, 0]  # 430 and 75.8
```

```python
with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(hot, three.kappa[:, 0, 0], label="three phonons")
    left.plot(hot, four.kappa[:, 0, 0], label="and four")
    left.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    left.legend()
    right.scatter(four.frequencies, four.gamma[9], s=4, label="three phonons")
    right.scatter(four.frequencies, four.gamma_four[9], s=4, label="four phonons")
    right.set(
        xlabel="Frequency (THz)",
        ylabel="Γ/2π at 1200 K (THz)",
        yscale="log",
        ylim=(1e-5, None),
    )
    right.legend()
    plot.save(fig, "images/heat-four-phonons", formats=("png",))
```

![Thermal conductivity of silicon with and without four phonons](images/heat-four-phonons.png)

*Silicon with the Stillinger–Weber potential. Left: the conductivity with the scattering of
three phonons and with that of three and four. Right: half the linewidth of each mode at 1200 K
from both.*

Four phonons lower the conductivity by 8 % at 300 K and by 28 % at 1300 K. Their scattering
grows with the square of the temperature, and that of three phonons only with the temperature,
so the conductivity falls faster than 1/T. In crystals where few collisions of three phonons
can conserve the energy, such as BAs, four phonons matter already at 300 K ([Feng et al.
(2017)](../reference/references.md#feng2017)). The potential itself makes silicon conduct too
well: the measured conductivity is about 150 W/(m K) at 300 K.

**Choosing the mesh.** Four phonons need much more time than three, because the number of
collisions grows with the cube of the number of wave vectors. But their effect converges on a
coarser mesh. At 300 K, the conductivity of silicon is lower by 7.5 % on a mesh of 7, by 7.1 %
on one of 9 and by 7.0 % on one of 11. You can therefore take the ratio from a coarse mesh, and
the conductivity by three phonons from a fine one. A [GPU](thermal-conductivity.md#on-a-gpu)
helps here most. This table shows the time in s for one temperature, on six cores of an Intel
Xeon E5-2698 v4 and on two GPUs:

| Crystal | Mesh | 6 cores | V100 | A100 |
|---|---|---|---|---|
| Cu, 1 atom in the cell | 13 | 75 | 3.0 | 2.2 |
| Cu, 1 atom in the cell | 16 |  | 18 | 12 |
| Si, 2 atoms | 9 | 27 | 2.0 | 0.9 |
| Si, 2 atoms | 11 | 156 | 12 | 5.3 |
| Si, 2 atoms | 13 |  | 57 | 25 |

Compute all temperatures in one call, because they share most of the work. For silicon on a
mesh of 9, eleven temperatures take 1.4 times as long as one on the processor and 2.0 to 2.4
times as long on the GPUs. With [`precision="mixed"`](thermal-conductivity.md#on-a-gpu),
silicon on a mesh of 11 takes 5.6 s instead of 12 s on the V100.

**Conservation of energy.** For collisions of four phonons, MDAPY always uses Gaussians. It
chooses the width for each collision from the group velocities of the phonons and the distance
between the points of the mesh, so that it becomes narrower on a finer mesh. With `sigma`, all
Gaussians have this width, those of three and of four phonons alike.

!!! warning "What this leaves out"
    With `method="direct"`, the collisions of four phonons enter only as a loss: they shorten
    the lifetime of each phonon, but the exchange between the modes contains three phonons and
    the masses alone. Most collisions of four phonons turn two phonons into two others, and
    many of these pass their heat on. With four phonons, the direct solution therefore usually
    gives a somewhat too low conductivity.

    The force constants of third order also cause collisions of four phonons, in two steps
    through a phonon in between. MDAPY leaves this part out, as FourPhonon does ([Han et al.
    (2022)](../reference/references.md#han2022)). The fourth order also changes the frequencies
    with temperature. To include this, pass the [self-consistent
    phonons](self-consistent-phonons.md) of each temperature as `phonons`.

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

The scattering by three phonons, four phonons, masses and boundaries adds up: the lifetime of a
mode comes from the sum of `gamma`, `gamma_four`, `gamma_masses` and `gamma_boundary`. All
arguments work together and with both methods. The [table of
results](thermal-conductivity.md#results) lists where to find each part.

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

Four phonons $\lambda$, $\lambda_1$, $\lambda_2$ and $\lambda_3$ scatter when their wave vectors
fulfill $\mathbf q = s_1\mathbf q_1 + s_2\mathbf q_2 + s_3\mathbf q_3$ up to a reciprocal lattice
vector, where $s_i = 1$ for a phonon that is emitted and $-1$ for one that is absorbed. Half
their rate is ([Feng and Ruan (2016)](../reference/references.md#feng2016))

$$
\Gamma^{(4)}_\lambda = \frac{\pi\hbar^2}{96 N^2} \sum_{\lambda_1\lambda_2\lambda_3}
\sum_{s_1 s_2 s_3}
\frac{|V|^2}{\omega_\lambda \omega_{\lambda_1} \omega_{\lambda_2} \omega_{\lambda_3}}\,
\big(P_{\mathrm{out}} - P_{\mathrm{in}}\big)\,
\delta(\omega_\lambda - s_1\omega_{\lambda_1} - s_2\omega_{\lambda_2} - s_3\omega_{\lambda_3}) .
$$

$P_{\mathrm{out}}$ is the product of $n_i + 1$ for each phonon emitted and $n_i$ for each
absorbed, and $P_{\mathrm{in}}$ the same with the two exchanged. MDAPY computes their difference
as $(P_{\mathrm{out}} + P_{\mathrm{in}})/(2n_\lambda + 1)$. The two are equal when the energy is
conserved exactly, and with a Gaussian of finite width this one is never negative. The strength
is

$$
V = \sum_{a\alpha, b\beta, c\gamma, d\delta} \mathrm X_{a\alpha, b\beta, c\gamma, d\delta}\,
\frac{e^*_{a\alpha}(\lambda)\, e_{b\beta}(s_1\lambda_1)\, e_{c\gamma}(s_2\lambda_2)\,
e_{d\delta}(s_3\lambda_3)}{\sqrt{m_a m_b m_c m_d}}\;
e^{i(s_1\mathbf q_1\cdot\mathbf r_{ab} + s_2\mathbf q_2\cdot\mathbf r_{ac} + s_3\mathbf q_3\cdot\mathbf r_{ad})} ,
$$

with the fourth order force constants $\mathrm X$. A collision after which there are the same
phonons as before changes nothing, and MDAPY leaves it out. The $\delta$ function is a Gaussian
that ends at five times its width. The width is `sigma`. Without `sigma`, it is half the
standard deviation of the energy when the wave vectors vary within their cells of the mesh,
estimated from the group velocities. With this half, the rates of copper and silicon were
closest to their limit of fine meshes.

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
    [Feng and Ruan (2016)](../reference/references.md#feng2016) for four phonons,
    [Chaput (2013)](../reference/references.md#chaput2013) for the direct solution, and
    [Simoncelli et al. (2019)](../reference/references.md#simoncelli2019) for the coherences.

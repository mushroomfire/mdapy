# Positron lifetimes

A positron in a solid lives for 100 to 500 ps until it annihilates with an electron. An open
volume, such as a vacancy, attracts it, and because there are fewer electrons there, it lives
longer. A measured lifetime therefore tells which defects a sample contains.
`positron_lifetime` computes the lifetime for the atoms of any system, and
`positron_trapping` the spectrum that a sample with several kinds of defects gives.

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.properties.defects import positron_lifetime, positron_trapping

aluminium = build_crystal("fcc", 4.05, elements="Al")
bulk = positron_lifetime(aluminium)
bulk.lifetime  # 168.6 ps

# a vacancy: one atom of 256 taken out
crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(4, 4, 4))
vacancy = positron_lifetime(crystal.filter(np.arange(len(crystal)) > 0))
vacancy.lifetime  # 246.3 ps
vacancy.core  # 0.034 of the annihilations are with electrons of the cores, in bulk 0.083
```

Measured are about 165 ps in aluminium and 244 ps at its vacancies.

The positron occupies its state of lowest energy. In a perfect crystal this state spreads over
all atoms. In a system with defects it lies in the deepest trap. The electrons are those of
free atoms, placed at the positions of the atoms (the superposition of atoms). The function
needs no electronic structure calculation, so it also takes cells of a hundred thousand atoms
and more from molecular dynamics.

## Vacancy clusters

The larger the open volume, the longer the lifetime. This example takes more and more
neighboring atoms out of a crystal and shows the positron in the hole of six atoms:

```python
from mdapy.visualization import plot, render

crystal = build_crystal("fcc", 4.05, elements="Al", repeat=(6, 6, 6))
x = crystal["positions"]
center = x.mean(axis=0) + [0.4, 0.3, 0.2]
nearest = np.argsort(np.linalg.norm(x - center, axis=1))

sizes = [1, 2, 3, 4, 6, 8, 10, 13, 20, 30, 40]
lifetimes = []
for size in sizes:
    keep = np.ones(len(crystal), dtype=bool)
    keep[nearest[:size]] = False
    holed = crystal.filter(keep)
    result = positron_lifetime(holed)
    lifetimes.append(result.lifetime)  # 246 ps for one vacancy, 498 ps for 40
    if size == 6:
        shares = holed.with_columns(result)  # the column "annihilation"
        cloud = result.density.isosurface(0.1 * result.density.values.max())

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(sizes, lifetimes, "o-")
    ax.axhline(bulk.lifetime, ls="--", color="gray")
    ax.set_xlabel("vacancies in the cluster")
    ax.set_ylabel("positron lifetime (ps)")
    ax.set_ylim(150, 520)
    plot.save(fig, "images/positron-clusters", formats=("png",))

behind = shares["positions"][:, 1] > x[nearest[:6], 1].min() + 0.1
render(shares, "images/positron.png", atoms=behind, color="annihilation",
       value_range=(0, 0.09), legend=True, mesh=cloud, mesh_color="#c8a24a",
       view=(0.25, 1, -0.3), width=700, height=640)  # fmt: skip
```

![A positron in a hole of six vacancies in aluminium](images/positron.png){ width="49%" }
![Positron lifetime against the number of vacancies in a cluster](images/positron-clusters.png){ width="49%" }

*Left: the surface where the density of the positron is a tenth of its maximum (gold), and the
atoms behind it, colored by their share in the annihilation. Right: lifetime in clusters of
vacancies in aluminium. The dashed line is the perfect crystal.*

In a large hole the lifetime approaches 500 ps. Lifetimes of 1 ns and more, which are measured
in polymers and porous materials, come from positronium, an atom of an electron and a positron.
This method does not describe it.

## Which functional

The positron pulls electrons toward itself. By how much this raises the annihilation rate, and
lowers its energy, is an approximation, the functional. A difference of 10 ps between two
functionals is common, so **compare only lifetimes of the same functional**. Most published
lifetimes were computed with that of Boronski and Nieminen, `functional="bn"`.

Lifetimes in ps of perfect crystals and unrelaxed vacancies:

| | `qmc-gga` | `ap-gga` | `bn` | measured |
|---|---:|---:|---:|---:|
| Al | 169 | 159 | 168 | 165 |
| Al, vacancy | 246 | 230 | 244 | 244 |
| Ti | 152 | 152 | 147 | 150 |
| Fe | 109 | 112 | 102 | 111 |
| Fe, vacancy | 183 | 182 | 177 | 175 |
| Ni | 104 | 108 | 96 | 109 |
| Ni, vacancy | 173 | 176 | 166 | 180 |
| Cu | 119 | 129 | 108 | 120 |
| Cu, vacancy | 182 | 198 | 170 | 180 |
| Mo | 115 | 118 | 109 | 106 |
| Mo, vacancy | 206 | 205 | 200 | 170 |
| Ag | 137 | 149 | 125 | 130 |
| Ag, vacancy | 217 | 243 | 201 | 208 |
| W | 106 | 107 | 101 | 105 |
| W, vacancy | 198 | 195 | 194 | 195 |

The measured values are those that [Campillo Robles et al.
(2007)](../reference/references.md#campillorobles2007) collected. Values from different
laboratories differ by about 10 ps, so this table does not show which functional is best. To
identify a defect, compare the ratio of its lifetime to that of the crystal, which depends less
on the functional.

A semiconductor or an insulator screens the positron less than a metal. For `bn` and `bn-gga`,
give the dielectric constant of its electrons:

```python
silicon = build_crystal("diamond", 5.43, elements="Si")
metal = positron_lifetime(silicon, functional="bn")  # 210 ps
screened = positron_lifetime(
    silicon, functional="bn", high_frequency_dielectric=11.9
)  # 218 ps, measured 219
```

## One trap of several

The positron goes into the deepest trap of the whole system. To see another one, hold the
positron in a sphere around it. `region` is the center and the radius in Å. The sphere may
reach over a periodic boundary, and the atoms outside still count:

```python
holed = crystal.filter(~np.isin(np.arange(len(crystal)), nearest[:2]) & (x != 0).any(1))
positron_lifetime(holed).lifetime  # 268.7 ps, the two vacancies side by side
positron_lifetime(holed, region=((0, 0, 0), 7.0)).lifetime  # 246.5 ps, the single one
```

Choose the radius so that the positron does not reach the wall: a larger one then gives the same
lifetime. A particle or a slab in vacuum also needs a region, inside the material.

## A measured spectrum

A sample usually has positrons in the crystal and in traps, and the spectrum is a sum of
exponentials. In the standard trapping model each kind of trap captures positrons at a constant
rate, its concentration times its specific trapping rate, and does not release them:

```python
spectrum = positron_trapping(bulk.lifetime, [vacancy.lifetime], rates=[2.0])  # 2 per ns
spectrum.lifetimes  # 126 and 246 ps: the first is shorter than in the bulk
spectrum.intensities  # 0.48 and 0.52
spectrum.mean  # 188 ps, the least uncertain value of a measured spectrum
spectrum.trapped  # 0.25 of the positrons annihilate in vacancies
```

The rates are yours to give. MDAPY does not compute them.

## What the structure must contain

**Relaxation.** A potential or DFT without the positron moves the neighbors of a vacancy into
it. The positron pushes them out again: with it, the vacancy in aluminium is 9 % larger than in
the ideal crystal, without it 5 % smaller ([Makkonen and Puska
2007](../reference/references.md#makkonen2007)). For a vacancy in a metal the ideal positions are
therefore often the better choice. The difference is not small: relaxed with an EAM potential, the
vacancy in aluminium gives 232 instead of 246 ps.

**Size of the cell.** The positron must not reach the images of its trap. The lifetime of the
vacancy in aluminium with 32, 108, 256 and 500 sites is 242.2, 246.1, 246.3 and 246.4 ps.

**Motion.** In a snapshot of molecular dynamics the positron sees the displaced atoms. In
aluminium at 300 K the lifetime of the crystal rises by 6 ps in a cell of 256 atoms. In larger
cells of a perfect crystal it rises slightly further, because the state of lowest energy gathers
where the atoms happen to be farthest apart. Average over several snapshots.

**No vacuum.** Outside a surface the positron would leave the material. When much of it is in
an empty slab across the box, MDAPY warns. An empty volume inside the material does not cause
the warning.

## Parameters

`positron_lifetime(system, ...)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms with the column `element`, H to Lr, in a box periodic in all directions unless `region` is given |
| `functional` | str | `"qmc-gga"` | | `qmc-gga` from quantum Monte Carlo ([Drummond et al. 2011](../reference/references.md#drummond2011)) with the gradient correction of [Zhang et al. (2015)](../reference/references.md#zhang2015positron), and `qmc` without it. `ap-gga` ([Barbiellini et al. 1995](../reference/references.md#barbiellini1995)) and `ap` without the gradient. `bn` ([Boroński and Nieminen 1986](../reference/references.md#boronski1986)), and `bn-gga` with the gradient correction of `ap-gga` |
| `high_frequency_dielectric` | float64 | None | | the dielectric constant from the electrons alone, for `bn` and `bn-gga` in a semiconductor or insulator |
| `region` | (3,) float64, float64 | None | Å | center and radius of the sphere that holds the positron |
| `spacing` | float64 | 0.25 | Å | the largest distance of the points of the grid. The default is converged to about 0.1 ps. 0.35 Å is enough for most metals |
| `device` | str | `"cpu"` | | `"cuda"` for a GPU of NVIDIA or AMD |
| `precision` | str | `"mixed"` | | `"mixed"` finds the state in single precision, `"double"` in double. The lifetimes agree within 0.001 ps |
| `progress`, `cancel` | | None | | a function `progress(done, most)`, and a [`CancelToken`](../getting-started/learn/cheat-sheet.md) |

`positron_trapping(bulk, traps, rates)`

| Name | Type | Unit | Meaning |
|---|---|---|---|
| `bulk` | float64 | ps | the lifetime in the crystal without traps |
| `traps` | (K,) float64 | ps | the lifetime in each kind of trap |
| `rates` | (K,) float64 | 1/ns | the trapping rate of each kind |

## Results

`PositronLifetimeResult`

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `lifetime`, `rate` | float64 | ps, 1/ns | the lifetime, and the annihilation rate |
| `elements` | dict | | the share of each element in the annihilation. An element that is enriched around a trap has a larger share than in the crystal |
| `core` | float64 | | the share of the electrons of the cores, which grows with the atomic number and falls with the open volume |
| `atoms` | (N,) float64 | | the share of each atom. `system.with_columns(result)` adds it as `annihilation` |
| `density` | `VolumetricField` | 1/Å³ | the density of the positron, with `isosurface`, `at` and `integral` |
| `energy` | float64 | eV | the energy of the state, for comparing states of one calculation |
| `functional` | str | | the functional |

`PositronTrappingResult`

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `lifetimes`, `intensities` | (K + 1,) float64 | ps, 1 | the components of the spectrum. The first is that of the free positrons |
| `mean` | float64 | ps | the mean lifetime |
| `trapped` | (K,) float64 | | the fraction of the positrons that annihilates in each kind of trap |

!!! warning "Not for energies"

    Free atoms describe the density of the electrons well enough for lifetimes. Energies depend
    on how the electrons move into the defect, which free atoms do not do. Do not take the
    binding energy of a positron to a defect from the difference of two `energy` values.

## Errors

`positron_lifetime` raises `InvalidParameter` when

- the system has no atoms or no column `element`, or an element beyond Lr;
- the box is not periodic in all directions and there is no `region`;
- `region` is not a point and a positive radius, or there are no atoms near it;
- `functional`, `device` or `precision` is unknown, or `spacing` is not positive;
- `high_frequency_dielectric` is below 1, or given with a functional that does not use it.

It raises `CalculationFailed` when the state does not converge, `Cancelled` when `cancel` was
used, and `MemoryError` when the grid does not fit into the memory of the GPU. A larger
`spacing` or a `region` then helps. `positron_trapping` raises `InvalidParameter` when a lifetime is not positive, a rate
is negative, there are not as many rates as traps, or a trap has exactly the lifetime of the
first component.

## Definition

One positron is in the state $\psi_+$ of lowest energy of

$$
\Big[-\tfrac12 \nabla^2 + \sum_i V_i(|\mathbf r - \mathbf R_i|)
+ V_\text{corr}(n_-, \nabla n_-)\Big] \psi_+ = E\, \psi_+
$$

in Hartree atomic units. $V_i$ is the electrostatic potential of the free atom $i$, repulsive
for the positron, $n_-$ the sum of the densities of the free atoms, with their cores, and
$V_\text{corr}$ the energy of the correlation with the electrons ([Puska and Nieminen
1983](../reference/references.md#puska1983)). The free atoms are spherical and neutral, in the
ground-state configuration of the atom, from the Dirac equation in the local density
approximation. In a crystal an atom can have another configuration: for platinum,
$5d^{10}$ instead of the $5d^9 6s^1$ of the free atom raises the lifetime by 1 ps with `bn` and
by 5 ps with `ap-gga`.

The annihilation rate is

$$
\frac1\tau = \pi r_0^2 c \int |\psi_+|^2\, n_-\, \gamma(n_-, \nabla n_-)\, d\mathbf r ,
$$

where $r_0$ is the classical radius of the electron and $\gamma$ the enhancement of the
electron density at the positron. The gradient enters as

$$
\gamma = 1 + (\gamma_0 - 1)\, e^{-\alpha\epsilon}, \qquad
V_\text{corr} = V_0\, e^{-\alpha\epsilon/3}, \qquad
\epsilon = \frac{|\nabla n_-|^2}{(n_-\, q_\text{TF})^2},
$$

where $\gamma_0$ and $V_0$ are those of a uniform electron gas, $q_\text{TF}$ is the inverse
Thomas–Fermi screening length, and $\alpha$ is 0.063 for `qmc-gga` and 0.22 for `ap-gga` and
`bn-gga`. The share of an atom, or of the cores, replaces $n_-$ by its part of the density and
keeps $\gamma$.

In the trapping model with rates $\kappa_j$, the lifetimes and intensities are

$$
\frac{1}{\tau_1} = \frac{1}{\tau_b} + \sum_j \kappa_j, \qquad
I_j = \frac{\kappa_j}{1/\tau_1 - 1/\tau_j}, \qquad I_1 = 1 - \sum_j I_j ,
$$

where $\tau_b$ is the lifetime in the crystal and $\tau_j$ that in trap $j$ ([Tuomisto and
Makkonen 2013](../reference/references.md#tuomisto2013)).

!!! quote "Please cite"

    [Puska and Nieminen (1983)](../reference/references.md#puska1983) for the superposition of
    atoms, and the papers of the functional that you use, given under
    [Parameters](#parameters).

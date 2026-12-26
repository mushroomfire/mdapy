# Radiation damage in tungsten and MoNbTaVW

When a neutron hits a crystal, it knocks an atom out of its place. This atom is called the
primary knock-on atom (PKA). If its energy is below some tens of eV, it falls back. If the
energy is above the threshold displacement energy, the atom leaves a vacancy and an
interstitial behind, which together are a Frenkel pair. At kiloelectronvolts, the PKA
knocks out other atoms in turn. This cascade melts a small region for a few picoseconds,
and a few of its defects remain when the region cools.

Tungsten is the armor of fusion reactors. The equiatomic MoNbTaVW alloy, a high-entropy
alloy with the same bcc lattice, is a candidate that may withstand radiation better.

This page follows [Liu et al. (2025)](../reference/references.md#liu2025) and uses their
machine-learned potential. It computes two things:

- the threshold displacement energies over all directions, for the five pure metals and
  for each element in the alloy, as in their Figures 3 and 4;
- the Frenkel pairs that remain after cascades of 1 to 50 keV in tungsten and of 1 to 30
  keV in the alloy, compared with the NRT and arc-dpa models.

!!! note "The model"
    Liu et al. trained a NEP model of Mo, Nb, Ta, V and W on DFT data. It includes a ZBL
    repulsion at short range for the close collisions of cascades. The model is published
    under the AGPL-3.0 in [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard).
    MDAPY does not ship it, so the scripts on this page download it from there. MDAPY runs
    the MD with this model on a [GPU](../simulation/gpu.md), with `device="cuda"`.

## The crystal at 300 K

Every run starts from a crystal that has been relaxed at 300 K and zero pressure:

<!-- skip-test -->
```python
import urllib.request

import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.simulation import MolecularDynamics

URL = ("https://raw.githubusercontent.com/Jonsnow-willow/GPUMD-Wizard/main/tutorials/"
       "Calculatiing_Material_Properties/MoNbTaVW/potentials/nep.txt")  # fmt: skip
urllib.request.urlretrieve(URL, "nep_monbtavw.txt")
gpu = NEP("nep_monbtavw.txt", device="cuda")


def relaxed(cells, alloy=True, seed=0):
    """The random equiatomic alloy (or tungsten) of the bcc cells given, 10 ps at
    300 K and zero pressure; its mean lattice constant."""
    crystal = build_crystal("bcc", 3.18, elements="W", repeat=cells)
    if alloy:
        kinds = np.resize(np.array(["Mo", "Nb", "Ta", "V", "W"]), len(crystal))
        np.random.default_rng(seed).shuffle(kinds)
        crystal = crystal.with_columns(element=kinds)
    with MolecularDynamics(crystal, gpu, timestep=0.001) as md:
        md.velocities(600, seed=seed + 1)  # half of it goes into the potential energy
        md.run(10000, ensemble="npt", temperature=300, pressure=0.0)  # 10 ps
        warm = md.system
    return warm, (warm.box.volume / np.prod(cells)) ** (1 / 3)


warm, a = relaxed((12, 13, 14))  # 4368 atoms
```

## The knock-on atom

[`set_pka`](../simulation/running.md#a-knock-on-atom) gives one atom a kinetic energy
along a direction. You can choose the atom by its `index`. Otherwise, `set_pka` takes the
atom nearest to the center of the box, or the nearest one of an `element` if you name one.
The calculation of the thresholds needs a random PKA among the atoms of one element near
the center, and this function lists them:

<!-- skip-test -->
```python
from mdapy.simulation import set_pka


def central(system, element, count=400):
    """The atoms of an element among the count nearest the center of the box."""
    center = system.box.origin + system.box.matrix.sum(axis=0) / 2
    near = np.argsort(np.linalg.norm(system["positions"] - center, axis=1))[:count]
    return near[np.asarray(system["element"])[near] == element]
```

## Threshold displacement energies

The threshold displacement energy E_d of a direction is the lowest energy at which a PKA
moving in this direction leaves a stable Frenkel pair. It depends strongly on the
direction. Along the close-packed rows, the PKA pushes its neighbor on, and a chain of
replacements carries the interstitial away from the vacancy. In other directions, the PKA
has to break through a wall of atoms. The protocol of Liu et al. is as follows:

- The crystal is the one above, with 12 × 13 × 14 bcc cells at 300 K.
- The PKA is one of the atoms nearest to the center and moves in a random direction. In
  the alloy, it is an atom of the element studied.
- Each run lasts 6 ps. The only thermostat is a [`Langevin`](../simulation/controls.md)
  bath, which keeps the atoms within one lattice constant of the faces of the box at 300 K.
  The time step [adapts](../simulation/adaptive-timestep.md) to the fastest atom, and there
  is no electronic stopping.
- A pair is stable when the [Wigner–Seitz analysis](../analysis/wigner-seitz.md) against
  the perfect crystal still finds a vacancy at the end. E_d is 1 eV below the lowest
  energy that leaves one.

Liu et al. raise the energy in steps of 2 eV. To save runs, the search on this page starts
at 20 eV and climbs in steps of 10 eV. It then searches the last step again in steps of 2
eV:

<!-- skip-test -->
```python
from mdapy.analysis import WignerSeitz
from mdapy.simulation.controls import AdaptiveTimestep, Langevin

perfect = build_crystal("bcc", a, elements="W", repeat=(12, 13, 14))
sites = WignerSeitz(perfect.with_columns(element=np.asarray(warm["element"])))
L = warm.box.lengths
inside = warm.box.to_fractional(warm["positions"]) * L
border = ~((inside > a) & (inside < L - a)).all(axis=1)


def stays(energy, atom, direction, seed):
    """Whether a PKA of energy eV leaves a Frenkel pair after 6 ps."""
    controls = [
        AdaptiveTimestep(0.015),
        Langevin(border, 300.0, damping=0.1, seed=seed),
    ]
    shot = set_pka(warm, energy, direction, index=atom)
    with MolecularDynamics(shot, gpu, timestep=0.001) as md:
        for frame in md.iterate(
            10_000_000, ensemble="nve", save_every=500, controls=controls
        ):
            if frame.info["time"] >= 6.0:
                break
        last = md.system
    return sites.compute(last).vacancy_count > 0


def threshold(atom, direction, seed):
    """E_d of a direction: 10 eV steps from 20 eV, the last one again by 2 eV."""
    low, energy = None, 20.0
    while not stays(energy, atom, direction, seed):
        low, energy = energy, energy + 10.0
    if low is not None:
        for e in (low + 2.0, low + 4.0, low + 6.0, low + 8.0):
            if stays(e, atom, direction, seed):
                return e - 1.0
    return energy - 1.0
```

A run of 6 ps with 4368 atoms takes about 20 s on a V100, and one direction needs 1 to
about 35 runs, 9 on average. The 2000 directions on this page needed 18098 runs, which
took 47 GPU-hours with eight runs sharing each GPU.

### The pure metals

The script `tde.py` stores the directions and their thresholds, and the following code
draws maps of them. It takes each direction with its 47 images under the cubic point
group, projects them stereographically, interpolates linearly between them, and cuts the
map to the standard triangle:

<!-- skip-test -->
```python
from itertools import permutations, product

import matplotlib.tri as mtri
from matplotlib.patches import Polygon

from mdapy.visualization import plot


def images(v):
    """The 48 images of the directions v (n, 3) under the cubic point group,
    with the index of the direction of each."""
    out = [
        v[:, p] * s for p in permutations(range(3)) for s in product((1, -1), repeat=3)
    ]
    return np.vstack(out), np.tile(np.arange(len(v)), 48)


def project(v):
    """Stereographic projection from -z of unit vectors with z > 0."""
    return v[:, 0] / (1 + v[:, 2]), v[:, 1] / (1 + v[:, 2])


def triangle():
    """The outline [001]-[101]-[111]: y = 0, the arc x = z, back along x = y."""
    t = np.linspace(0, 1, 60)
    arc = np.stack([np.ones_like(t), t, np.ones_like(t)], axis=1)
    x, y = project(arc / np.linalg.norm(arc, axis=1)[:, None])
    return np.vstack([[[0.0, 0.0]], np.stack([x, y], axis=1), [[0.0, 0.0]]])


def draw_map(ax, v, e, levels):
    w, index = images(v / np.linalg.norm(v, axis=1)[:, None])
    up = w[:, 2] > 0.2
    x, y = project(w[up])
    near = (x > -0.15) & (x < 0.65) & (y > -0.15) & (y < 0.55)
    fill = ax.tricontourf(mtri.Triangulation(x[near], y[near]), e[index[up]][near],
                          levels=levels, cmap="viridis", extend="both")  # fmt: skip
    outline = triangle()
    fill.set_clip_path(Polygon(outline, closed=True, transform=ax.transData))
    ax.plot(outline[:, 0], outline[:, 1], c="k", lw=0.6)
    a = np.sort(np.abs(v), axis=1)  # the directions computed, in the triangle
    x, y = project(
        np.stack([a[:, 1], a[:, 0], a[:, 2]], axis=1)
        / np.linalg.norm(a, axis=1)[:, None]
    )
    ax.plot(x, y, ".", ms=1.5, c="w", alpha=0.6)
    for name, xy, ha, va in [("[001]", (0, 0), "right", "top"), ("[101]", (0.4142, 0), "left", "top"),
                             ("[111]", (0.366, 0.366), "left", "bottom")]:  # fmt: skip
        ax.annotate(name, xy, ha=ha, va=va, fontsize=6)
    ax.set(xlim=(-0.04, 0.46), ylim=(-0.04, 0.40), aspect="equal")
    ax.set_axis_off()
    return fill


# thresholds: of each element, (directions (n, 3), E_d (n,)) of the runs of tde.py
with plot.style():
    fig, axes = plot.figure("double", 110, nrows=2, ncols=3)
    for ax, element, label in zip(axes.ravel(), ["Mo", "Nb", "Ta", "V", "W"], "abcde"):
        v, e = thresholds[element]
        fill = draw_map(ax, v, e, np.linspace(20, 200, 19))
        ax.set_title(f"{element}: {e.mean():.0f} eV, {len(e)} directions", fontsize=7)
        plot.panel_label(ax, label)
    fig.colorbar(fill, ax=axes.ravel()[:5].tolist(), shrink=0.6, label="$E_d$ (eV)")
    for element, (v, e) in thresholds.items():
        axes[1, 2].hist(
            e, bins=np.arange(0, 260, 10), density=True, histtype="step", label=element
        )
    axes[1, 2].set(xlabel="$E_d$ (eV)", ylabel="probability density")
    axes[1, 2].legend()
    plot.panel_label(axes[1, 2], "f")
    plot.save(fig, "images/radiation-tde-metals", formats=("png",))
```

![The threshold displacement energies of Mo, Nb, Ta, V and W over the standard triangle of directions, and their distributions](images/radiation-tde-metals.png)

*The threshold displacement energies of the pure metals, as in Figure 3 of Liu et al. a–e:
E_d over the standard triangle [001]–[101]–[111], in stereographic projection. The
symmetry of the cubic crystal brings each computed direction (white dots) into this
triangle, and the colors are interpolated linearly between them. f: the distributions of
E_d.*

The table lists the thresholds of each metal. The mean is given with its standard error,
and the last column is the mean in Table 2 of Liu et al.:

| PKA | Directions | Mean E_d (eV) | Median | Least | Most | Liu et al. |
|---|---:|---:|---:|---:|---:|---:|
| Mo | 200 | 106 ± 4 | 99 | 29 | 301 | 99 |
| Nb | 200 | 72 ± 2 | 69 | 25 | 241 | 70 |
| Ta | 200 | 77 ± 3 | 69 | 27 | 205 | 77 |
| V | 200 | 52 ± 2 | 51 | 19 | 141 | 54 |
| W | 200 | 119 ± 4 | 110 | 39 | 251 | 109 |

- **The order** of the metals is that of Liu et al.: the thresholds are highest in
  tungsten and molybdenum and lowest in vanadium. The means of niobium, tantalum and
  vanadium agree with theirs within the error. Those of tungsten and molybdenum are 10 and
  7 eV higher, about two standard errors.
- **The maps** show the pattern of the bcc metals. The thresholds are lowest near ⟨100⟩
  and ⟨111⟩, the rows of atoms along which a chain of replacements carries the
  interstitial away from its vacancy. They are highest in the middle of the triangle,
  between these directions and ⟨110⟩, where the PKA meets a wall of neighbors. This region
  is widest in tungsten and molybdenum and hardly present in vanadium.
- **The search** explains why the means of tungsten and molybdenum are higher. At 300 K
  each run is a matter of chance, and near the threshold a pair remains in some runs and
  not in others. If the energy climbs by 2 eV from the start, every energy below the
  threshold is tried. The steps of 10 eV skip most of these energies, and with them the
  chance that a pair remains at one of them. This raises the result most for the metals
  whose thresholds are highest and most spread out.

### The alloy

![The threshold displacement energies of each element as the PKA in MoNbTaVW, and their distributions](images/radiation-tde-hea.png)

*The threshold displacement energies of PKAs of each element in the random equiatomic
alloy, as in Figure 4 of Liu et al.*

The table lists the thresholds of the PKAs of each element in the alloy, with the values
that Liu et al. give in their text:

| PKA | Directions | Mean E_d (eV) | Median | Least | Most | Liu et al. |
|---|---:|---:|---:|---:|---:|---:|
| Mo | 200 | 55 ± 2 | 49 | 19 | 181 | 54 |
| Nb | 200 | 54 ± 2 | 47 | 19 | 159 | 53 |
| Ta | 200 | 43 ± 2 | 37 | 19 | 111 | 45 |
| V | 200 | 65 ± 2 | 59 | 19 | 161 | 58 |
| W | 200 | 44 ± 2 | 39 | 19 | 183 | 45 |

- **Every element except vanadium** is displaced more easily in the alloy than in its own
  metal: the threshold is 44 eV instead of 119 eV for tungsten, and 43 eV instead of 77 eV
  for tantalum. The mean over the five elements is 52 eV, and Table 2 of Liu et al. gives
  51 eV.
- **The maps lose the pattern** of the pure metals. The random neighbors break the rows
  that carry the replacements in a crystal of one element, and also the walls. The
  thresholds are therefore low and similar in every direction.
- **Vanadium**, the lightest of the five, is the exception. Its threshold is 65 eV in the
  alloy and 52 eV in pure vanadium, and Liu et al. find 58 eV in the alloy. A vanadium
  atom passes less of its energy on to heavier neighbors.
- **The lowest value**, 19 eV, occurs for 7 % of the directions of the alloy. Because the
  search starts at 20 eV, 19 stands for any threshold of 20 eV or less, so the means are
  slightly too high.

## Cascades

The cascades follow the protocol of Liu et al., with energies of 1, 2, 5, 10, 20 and 30
keV, and also 50 keV in tungsten:

- Up to 10 keV, the crystal has 50 × 50 × 50 bcc cells, which are 250 000 atoms, and is 16
  nm wide. From 20 keV on, it has 100 × 100 × 100 cells, which are 2 000 000 atoms, and is
  32 nm wide. It is relaxed for 10 ps at 300 K and zero pressure. The alloy is relaxed
  once for each size, and its runs differ by their PKA.
- The PKA starts near the center along a ⟨135⟩ direction, away from the open channels of
  the lattice. The order and the signs of the indices change from run to run. In the
  alloy, each element is the PKA in turn.
- Each run lasts 50 ps. Only the atoms within 3 lattice constants of the faces have a
  thermostat, which keeps them at 300 K.
- Electronic stopping acts as a friction on the atoms above 10 eV. It follows Lindhard and
  Scharff ([1961](../reference/references.md#lindhard1961)), with Bragg's rule for each
  element in the alloy (see [electronic stopping](../simulation/electronic-stopping.md)).
- The time step adapts, so that no atom moves more than 0.015 Å in a step, and is at most
  1 fs.
- A Wigner–Seitz analysis counts the Frenkel pairs every picosecond. At the end, the
  defects are grouped into clusters. Two vacancies belong to the same cluster when they
  are within 1.2 a of each other, which lies between the second and third neighbors. For
  interstitials the distance is 1.55 a, between the third and fourth neighbors.

<!-- skip-test -->
```python
from mdapy import units
from mdapy.analysis import ClusterAnalysis
from mdapy.elements import atomic_masses, atomic_numbers
from mdapy.simulation.controls import ElectronicStopping


def stopping(system, elements, energy):
    """The electronic stopping power (eV/Å) of each element against its energy, of
    Lindhard and Scharff in the target by Bragg's rule."""
    e2, bohr, v0 = 14.399645, 0.529177, 21876.9  # eV Å, Å, Å/ps
    density = len(system) / system.box.volume
    names = np.asarray(system["element"])
    fractions = {el: float(np.mean(names == el)) for el in elements}
    grid = np.geomspace(1.0, 2.0 * energy, 200)
    table = {}
    for el in elements:
        z1, m1 = atomic_numbers([el])[0], atomic_masses([el])[0]
        k = sum(c * 8 * np.pi * e2 * bohr * z1 ** (7 / 6) * atomic_numbers([t])[0]
                / (z1 ** (2 / 3) + atomic_numbers([t])[0] ** (2 / 3)) ** 1.5
                for t, c in fractions.items())  # fmt: skip
        speeds = np.sqrt(2 * grid / (m1 * units.AMU_A2_PER_PS2_TO_EV))
        table[el] = (grid, density * k * speeds / v0)
    return table


big, a = relaxed((50, 50, 50))  # 250 000 atoms
perfect = build_crystal("bcc", a, elements="W", repeat=(50, 50, 50))
sites = WignerSeitz(perfect.with_columns(element=np.asarray(big["element"])))
shot = set_pka(big, 5000.0, (1, 3, 5), element="Ta")  # tantalum, 5 keV along [1 3 5]
L = shot.box.lengths
inside = shot.box.to_fractional(shot["positions"]) * L
core = ((inside > 3 * a) & (inside < L - 3 * a)).all(axis=1)
controls = [
    AdaptiveTimestep(0.015),
    Langevin(~core, 300.0, damping=0.1, seed=1),
    ElectronicStopping(
        stopping(shot, ["Mo", "Nb", "Ta", "V", "W"], 5000.0), min_energy=10.0
    ),
]
pairs = []
with MolecularDynamics(shot, gpu, timestep=0.001) as md:
    for frame in md.iterate(
        10_000_000, ensemble="nve", save_every=1000, controls=controls
    ):
        pairs.append(sites.compute(frame).vacancy_count)  # about every picosecond
        if frame.info["time"] >= 50.0:
            break
    damage = 5000.0 - md.thermo["electronic_loss"][-1]  # the damage energy, eV
```

A cascade of 5 keV takes about 19 minutes on one GPU, including the relaxation of the
crystal. One of 50 keV in 2 million atoms takes about 7 hours.

### The Frenkel pairs against the energy

The NRT model ([Norgett, Robinson and Torrens
1975](../reference/references.md#norgett1975)) predicts 0.8 T_d / (2 E_d) pairs for a
damage energy T_d, which is the energy of the PKA without the part that goes to the
electrons. Most of the atoms that a cascade knocks out fall back as it cools. The arc-dpa
model of [Nordlund et al. (2018)](../reference/references.md#nordlund2018) therefore
multiplies the NRT number by ξ = (1 − c) (2 E_d / 0.8)^−b T_d^b + c.

For tungsten, the parameters are those of Nordlund et al.: E_d = 70 eV, b = −0.56 and c =
0.12. For the alloy, b = −0.73 and c = 0.21 come from Liu et al. Their paper does not say
which E_d belongs to this fit. This page uses 51 eV, the mean threshold displacement
energy of the alloy in their Table 2, because the model then follows their cascades from 5
keV on. Liu et al. also give an effective threshold of 108 eV for alloys, but with it the
model lies a factor of two below their cascades.

The script `cascade.py` stores the result of each run. For the figure, the runs are
gathered into `rows`, with one row for each material and energy. A row contains the energy
of the PKA, the mean damage energy, and the mean number of Frenkel pairs with its standard
error:

<!-- skip-test -->
```python
from matplotlib.ticker import FuncFormatter

# rows: a dict for each material and energy: material, energy, damage, pairs, error
# arc-dpa: E_d (eV), b and c; the power laws N = a E^b of Liu et al., E in keV,
# for tungsten in two parts that cross at 29 keV
ARC = {"W": (70.0, -0.56, 0.12), "HEA": (51.0, -0.73, 0.21)}
POWER = {"W": [(2.14, 0.58), (0.16, 1.35)], "HEA": [(1.67, 0.94)]}


def nrt(t, e_d):
    return np.where(t < e_d, 0.0, np.where(t < 2 * e_d / 0.8, 1.0, 0.8 * t / (2 * e_d)))


def arc_dpa(t, e_d, b, c):
    xi = (1 - c) / (2 * e_d / 0.8) ** b * t**b + c
    return np.where(t < 2 * e_d / 0.8, nrt(t, e_d), nrt(t, e_d) * xi)


with plot.style():
    fig, (left, right) = plot.figure("double", 70, nrows=1, ncols=2)
    for material, marker, name in [("W", "o", "W"), ("HEA", "s", "MoNbTaVW")]:
        mine = [r for r in rows if r["material"] == material]
        e = np.array([r["energy"] for r in mine]) / 1e3  # keV
        t = np.array([r["damage"] for r in mine])  # eV
        n, err = (
            np.array([r["pairs"] for r in mine]),
            np.array([r["error"] for r in mine]),
        )
        line = left.errorbar(
            e, n, err, fmt=marker, ms=4, capsize=2, label=f"{name}, MDAPY"
        )[0]
        grid = np.geomspace(0.8, 1.2 * e.max(), 80)
        fit = np.max([a * grid**b for a, b in POWER[material]], axis=0)
        left.plot(
            grid,
            fit,
            "--",
            c=line.get_color(),
            lw=0.8,
            label=f"{name}, fit of Liu et al.",
        )
        right.errorbar(
            t / 1e3, n, err, fmt=marker, ms=4, capsize=2, c=line.get_color(), label=name
        )
        g = np.geomspace(300, 1.2 * t.max(), 80)
        e_d, b, c = ARC[material]
        right.plot(g / 1e3, arc_dpa(g, e_d, b, c), "-", c=line.get_color(), lw=0.8,
                   label=f"arc-dpa, $E_d$ = {e_d:.0f} eV")  # fmt: skip
        right.plot(g / 1e3, nrt(g, e_d), ":", c=line.get_color(), lw=0.8, label="NRT")
    left.set(
        xscale="log",
        yscale="log",
        xlabel="energy of the PKA (keV)",
        ylabel="Frenkel pairs",
    )
    right.set(
        xscale="log", yscale="log", xlabel="damage energy (keV)", ylabel="Frenkel pairs"
    )
    # plain numbers on the logarithmic axes, the first digits 1, 2, 3 and 5
    plain = FuncFormatter(lambda x, _: f"{x:g}" if f"{x:g}"[0] in "1235" else "")
    for ax in (left, right):
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(plain)
            axis.set_minor_formatter(plain)
    left.legend(fontsize=6)
    right.legend(fontsize=6)
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    plot.save(fig, "images/radiation-cascades", formats=("png",))
```

![The Frenkel pairs left by the cascades against the energy of the PKA and against the damage energy](images/radiation-cascades.png)

*The Frenkel pairs that remain after 50 ps, as the mean over the runs with its standard
error. a: against the energy of the PKA, with the power laws that Liu et al. fitted to
their cascades of 1 to 150 keV. b: against the damage energy, with the NRT and arc-dpa
models.*

The table lists, for each energy, the number of runs, their mean damage energy, and the
Frenkel pairs after 50 ps with their standard error. It also lists the largest number of
pairs at the peak of the cascade, and the share of the vacancies and of the interstitials
that are in clusters of two or more:

| Material | E_PKA (keV) | Runs | T_d (keV) | Frenkel pairs | Peak | Vacancies in clusters | Interstitials in clusters |
|---|---:|---:|---:|---:|---:|---:|---:|
| MoNbTaVW | 1 | 20 | 0.79 | 4.1 ± 0.3 | 41 | 34 % | 14 % |
| MoNbTaVW | 2 | 20 | 1.53 | 5.0 ± 0.4 | 105 | 22 % | 10 % |
| MoNbTaVW | 5 | 20 | 3.73 | 9.1 ± 0.7 | 406 | 36 % | 13 % |
| MoNbTaVW | 10 | 20 | 7.35 | 13.8 ± 1.1 | 1128 | 45 % | 18 % |
| MoNbTaVW | 20 | 5 | 13.66 | 31.6 ± 2.1 | 2994 | 38 % | 15 % |
| MoNbTaVW | 30 | 5 | 20.97 | 38.0 ± 5.7 | 7962 | 38 % | 25 % |
| W | 1 | 10 | 0.78 | 1.6 ± 0.3 | 9 | 8 % | 27 % |
| W | 2 | 10 | 1.51 | 2.2 ± 0.2 | 44 | 13 % | 10 % |
| W | 5 | 10 | 3.63 | 5.1 ± 0.7 | 135 | 13 % | 57 % |
| W | 10 | 10 | 7.09 | 7.9 ± 0.5 | 403 | 10 % | 54 % |
| W | 20 | 6 | 13.57 | 14.8 ± 1.4 | 1601 | 17 % | 69 % |
| W | 30 | 6 | 20.79 | 18.7 ± 2.2 | 3689 | 10 % | 56 % |
| W | 50 | 6 | 33.25 | 29.8 ± 1.9 | 5842 | 11 % | 70 % |

- **Tungsten** follows the two parts of the power law of Liu et al. within two standard
  errors from 5 keV on. At 50 keV it has reached the steeper part, with 29.8 pairs where
  the law gives 31.5, after 18.7 pairs at 30 keV. At 1 and 2 keV fewer pairs remain than
  in the law, 1.6 and 2.2 instead of 2.1 and 3.2. The arc-dpa model, whose parameters
  Nordlund et al. fitted to other potentials, is 3 to 18 % higher from 5 keV on, and 40 to
  50 % higher at 1 and 2 keV. At the peak there are hundreds to thousands of pairs (135 at
  5 keV, 5800 at 50 keV), and all but 5 to 30 of them recombine as the cascade cools.
- **The alloy** retains more Frenkel pairs than tungsten at every energy, 1.7 to 2.6 times
  as many. Liu et al. find the same over 1 to 150 keV. The peak in the alloy is two to
  five times that in tungsten. From 5 keV on, the number of pairs is within about two
  standard errors of the power law of Liu et al. (31.6 ± 2.1 against 27.9 at 20 keV, 38.0
  ± 5.7 against 40.9 at 30 keV). At 1 and 2 keV, 4.1 and 5.0 pairs remain, while the law,
  a fit from 1 to 150 keV, gives 1.7 and 3.2. At these low energies the thresholds matter
  most, and those of the alloy are half those of tungsten.
- **The defects** cluster differently in the two materials. In tungsten, 54 to 70 % of the
  interstitials and 10 to 17 % of the vacancies are in clusters from 5 keV on. In the
  alloy, it is 13 to 25 % of the interstitials and 36 to 45 % of the vacancies. Liu et al.
  also find fewer clustered interstitials in the alloy, under a quarter, and more
  clustered vacancies.
- **The damage energies** follow from the stopping of Lindhard and Scharff. At 1, 5 and 10
  keV they are 0.78, 3.6 and 7.1 keV in tungsten, where Liu et al. obtain 0.77, 3.9 and
  7.7 keV from SRIM. In the alloy they are 0.79, 3.7 and 7.4 keV, compared with 0.84, 4.2
  and 8.4 keV.

## Running it

Four scripts produced the results on this page. The first two run the protocols above,
each on one GPU:

- [`tde.py`](radiation/tde.py) `MATERIAL ELEMENT COUNT SEED out.json` computes the
  threshold displacement energies of `COUNT` random directions.
- [`cascade.py`](radiation/cascade.py) `MATERIAL ENERGY RUN out.json [SIZE] [PS]` runs one
  cascade in SIZE × SIZE × SIZE cells (50 by default) for PS picoseconds (50 by default).
- [`tde_figures.py`](radiation/tde_figures.py) and
  [`cascade_figures.py`](radiation/cascade_figures.py) make the figures and the tables
  from their results.

The thresholds took about 47 GPU-hours and the 148 cascades about 245 GPU-hours. A cascade
took 20 to 40 minutes up to 10 keV, and 6 to 8 hours from 20 keV on. The runs used V100,
A100, H100 and H200 GPUs of the Triton cluster of Aalto University.

## See also

- [Wigner–Seitz analysis](../analysis/wigner-seitz.md) and
  [clusters](../analysis/clusters.md).
- [Molecular dynamics](../simulation/running.md), [adaptive time
  step](../simulation/adaptive-timestep.md), [groups and
  controls](../simulation/controls.md) and [on the GPU](../simulation/gpu.md).

!!! quote "Please cite"
    The potential and the protocols: [Liu et al.
    (2025)](../reference/references.md#liu2025); arc-dpa: [Nordlund et al.
    (2018)](../reference/references.md#nordlund2018).

Next: [Isotopes of lithium hydride](lih-isotopes.md).

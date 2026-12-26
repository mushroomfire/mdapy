# A machine-learned potential for CrCoNi

Before you use a machine-learned potential, compare it with the first-principles
calculations it was trained on, and with measurements. This page does so for a
[MIRAP](../simulation/potentials/mirap.md) model of CrCoNi alloys. The model was trained
by [mirap](https://github.com/mushroomfire/mirap) on the DFT training set of [Wu et al.
(2026)](../reference/references.md#wu2026).

The page computes two properties:

- the phonon dispersions of bcc Cr, hcp Co and fcc Ni, compared with the DFT dispersions
  (VASP and phonopy) of the same paper;
- the elastic constants of the CrCoNi alloy from 0 to 1000 K, compared with measurements.

The functions themselves are described in [Phonons](../properties/phonons.md),
[Quasi-harmonic approximation](../properties/quasi-harmonic.md) and [Elastic constants at
finite temperature](../properties/thermal-elastic.md).

!!! note "Cite the model and the data"

    The training set and the DFT dispersions come from [Wu et al.
    (2026)](../reference/references.md#wu2026). The model was trained on that set with the
    tutorial of mirap, `mirap train examples/crconi/input.toml`. When you use them, cite
    that paper and the paper of MIRAP, [Wu et al.
    (2026)](../reference/references.md#wu2026mirap).

<!-- files: crconi -->

Download these files into the working directory:

- the model [`mirap.txt.xz`](crconi/mirap.txt.xz), whose training data are in the
  [NEP-CrCoNi repository](https://github.com/mushroomfire/NEP-CrCoNi);
- the DFT dispersions [`Cr.band.dat`](crconi/Cr.band.dat),
  [`Co.band.dat`](crconi/Co.band.dat) and [`Ni.band.dat`](crconi/Ni.band.dat);
- [`SQS.xyz`](crconi/SQS.xyz), a special quasirandom structure (SQS) of equiatomic CrCoNi
  with 108 atoms.

The page needs one GPU. On an NVIDIA GH200 with 32 cores, it took 5 hours: 21 minutes for
the quasi-harmonic approximation, 85 minutes for the MD under strains and 3.2 hours for
the fluctuations of the stress.

## Phonons of Cr, Co and Ni

### The crystals

First, relax the conventional cell of each metal at zero pressure with the model, and
reduce it to its primitive cell:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.properties.phonons import phonons, primitive_cell
from mdapy.simulation import minimize

mirap = MIRAP("mirap.txt.xz")


def relaxed(element, structure, a):
    """The conventional cell of a metal, relaxed at zero pressure."""
    start = build_crystal(structure, a, elements=element)
    return minimize(start, mirap, cell="full", max_force=1e-6, max_stress=1e-5).system


conventional = {
    "Cr": relaxed("Cr", "bcc", 2.84),
    "Co": relaxed("Co", "hcp", 2.49),
    "Ni": relaxed("Ni", "fcc", 3.52),
}
primitive = {element: primitive_cell(cell) for element, cell in conventional.items()}
for element, cell in conventional.items():
    print(element, np.round(np.linalg.norm(cell.box.matrix, axis=1), 4))
```

```text
Cr [2.8433 2.8433 2.8433]
Co [2.4942 2.4942 4.0191]
Ni [3.5165 3.5165 3.5165]
```

### Phonons

`phonons` computes the force constants from displacements of the atoms in a supercell. By
default, it takes the most nearly cubic supercell that is at least twice as wide as the
cutoff of the model:

```python
results = {element: phonons(cell, mirap) for element, cell in primitive.items()}
for element, result in results.items():
    print(element, result)
```

```text
Cr Phonons(1 atom, supercell of 250 cells)
Co Phonons(2 atoms, supercell of 90 cells)
Ni Phonons(1 atom, supercell of 256 cells)
```

### Along the paths of the DFT calculations

The following paths are those of the DFT dispersions. Their special points are given in
units of the reciprocal vectors of the conventional cells, and a matrix converts them to
those of the primitive cells. The DFT path of Ni contains a separate line from U to K,
although these two points of the Brillouin zone are equivalent. Here the path stops at U
and starts again at K.

```python
paths = {
    "Cr": [[("N", [0.5, 0.5, 0]), ("Γ", [0, 0, 0]), ("H", [0, 1, 0]),
            ("P", [0.5, 0.5, 0.5]), ("Γ", [0, 0, 0])]],
    "Co": [[("Γ", [0, 0, 0]), ("K", [1 / 3, 1 / 3, 0]), ("M", [0.5, 0, 0]),
            ("Γ", [0, 0, 0]), ("A", [0, 0, 0.5])]],
    "Ni": [[("Γ", [0, 0, 0]), ("X", [0, 1, 0]), ("U", [0.25, 1, 0.25])],
           [("K", [0.75, 0.75, 0]), ("Γ", [0, 0, 0]), ("L", [0.5, 0.5, 0.5])]],
}  # fmt: skip

sections, bands = {}, {}
for element, path in paths.items():
    to_primitive = primitive[element].box.matrix @ np.linalg.inv(
        conventional[element].box.matrix
    )
    sections[element] = [[(name, to_primitive @ q) for name, q in s] for s in path]
    bands[element] = results[element].band_structure(sections[element], points=101)
```

### Against DFT

`read_band_structure` reads the `band.dat` files of phonopy. In both data sets, each line
between two special points has 101 wave vectors, so the frequencies can be compared point
by point. The lattice constants of the model differ a little from those of DFT, so the
code stretches the DFT lines to the length of the model's lines.

```python
from mdapy.properties.phonons import read_band_structure

dft = {element: read_band_structure(f"{element}.band.dat") for element in paths}


def lines(bands):
    """The distances and frequencies of each line between two special points."""
    n = len(bands.distances) // 101
    return list(zip(np.split(bands.distances, n), np.split(bands.frequencies, n)))


on_path = {}
for element in paths:
    theirs = lines(dft[element])
    if element == "Ni":
        del theirs[2]  # the line from U to K
    on_path[element] = [
        (np.interp(d, d[[0, -1]], x[[0, -1]]), frequencies)
        for (x, _), (d, frequencies) in zip(lines(bands[element]), theirs)
    ]
    difference = np.concatenate(
        [f - g for (_, f), (_, g) in zip(lines(bands[element]), on_path[element])]
    )
    print(f"{element}: {np.sqrt(np.mean(difference**2)):.2f} THz root mean square")
```

```text
Cr: 0.23 THz root mean square
Co: 0.21 THz root mean square
Ni: 0.10 THz root mean square
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, axes = plot.figure("double", ncols=3)
    for ax, element, title in zip(axes, paths, ("bcc Cr", "hcp Co", "fcc Ni")):
        plot.band_structure(bands[element], ax=ax, color="#2a78d6")
        for x, frequencies in on_path[element]:
            ax.plot(x, frequencies, color="#eb6834", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_ylim(0, None)
    axes[0].plot([], [], color="#2a78d6", label="MIRAP")
    axes[0].plot([], [], color="#eb6834", lw=0.8, ls="--", label="DFT")
    axes[0].legend(frameon=False)
    plot.save(fig, "images/crconi-phonons", formats=("png",))
```

![Phonon dispersions of bcc Cr, hcp Co and fcc Ni: the MIRAP model against DFT](images/crconi-phonons.png)

*The phonon dispersions of the three metals from the MIRAP model (solid) and from DFT
(dashed).*

### Converged with the supercell?

The calculation leaves out the force constants that reach beyond the supercell. To see how
much this matters, compute the dispersion of Ni again in a supercell of 6 × 6 × 6
conventional cells, given as an integer matrix in units of the primitive cell:

```python
matrix = 6 * conventional["Ni"].box.matrix @ np.linalg.inv(primitive["Ni"].box.matrix)
larger = phonons(primitive["Ni"], mirap, supercell=np.rint(matrix).astype(int))
again = larger.band_structure(sections["Ni"], points=101)
change = np.abs(again.frequencies - bands["Ni"].frequencies).max()
print(larger, f"{change:.3f} THz")
```

```text
Phonons(1 atom, supercell of 864 cells) 0.024 THz
```

With the default supercell, the frequencies are converged to a few hundredths of a THz.
This is well below the differences from DFT, so those differences come from the model
itself.

## Elastic constants of CrCoNi

### At 0 K

Relax the special quasirandom structure at zero pressure and compute its elastic constants
from the stress under small strains, with the atoms relaxed under each strain. The alloy
is cubic on average, so take the mean of each constant over the three equivalent
directions:

```python
from mdapy.io import read
from mdapy.properties.elastic import ElasticResult, elastic_constants

start = read("SQS.xyz")
sqs = minimize(
    start, mirap, cell="full", max_force=1e-6, max_stress=1e-5, max_steps=20000
).system


def cubic(c):
    """C11, C12 and C44 averaged over the equivalent directions."""
    return (
        np.mean(np.diag(c)[:3]),
        np.mean(c[[0, 0, 1], [1, 2, 2]]),
        np.mean(np.diag(c)[3:]),
    )


static = elastic_constants(sqs, mirap, max_force=1e-6)
print("C11 %.1f, C12 %.1f, C44 %.1f GPa" % cubic(static.constants))
```

```text
C11 286.7, C12 173.7, C44 144.5 GPa
```

### From 0 to 1000 K

The [quasi-harmonic approximation](../properties/quasi-harmonic.md) finds the volume of
the crystal at each temperature from the free energy of its vibrations.
[`thermal_elastic_constants`](../properties/thermal-elastic.md) then computes the elastic
constants at that volume. They are the second derivatives of the static energy and of the
free energy of the vibrations with respect to strain. The structure is 10.6 Å wide, and it
serves as its own supercell to keep the calculation affordable.

The range of volumes needs some care here. The sixth neighbors in the crystal lie near the
cutoff of the model, 6 Å, and some pairs of them cross it from one volume to another. At
the cutoff, the functions of MIRAP and their first derivatives vanish, but their second
derivatives do not. The free energy therefore jumps a little where a pair crosses.

[`quasi_harmonic` compares this jump](../properties/quasi-harmonic.md#crossing-the-cutoff)
with the change of the static energy (its second difference) over an eighth of the range
of volumes, and accepts up to 2 %. With the default volumes, 0.97 to 1.09 times that of
the cell, the jump is 3 %. With 0.96 to 1.11, it is within the limit, so the code uses
this range. Volumes from 0.95 to 1.13 give the same thermal expansion to 0.01 %.

<!-- skip-test -->
```python
from mdapy.properties.elastic import thermal_elastic_constants
from mdapy.properties.thermodynamics import quasi_harmonic

temperatures = np.arange(0, 1001, 100.0)
volumes = np.linspace(0.96, 1.11, 9)
qha = quasi_harmonic(sqs, mirap, temperatures, volumes=volumes, supercell=1, mesh=4)
thermal = thermal_elastic_constants(qha, mirap, supercell=1, mesh=4)
print("0 K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % cubic(thermal.isothermal[0]))
print(
    f"{qha.volume[0] * len(sqs) / sqs.box.volume - 1:.2%} larger than the static cell"
)
```

```text
0 K: C11 278.9, C12 171.2, C44 140.7 GPa
0.55% larger than the static cell
```

The results at 0 K are 1.4 to 2.7 % lower than those of `elastic_constants` for the same
structure. The reason is the zero-point vibration of the atoms. It expands the volume by
0.55 % and softens the crystal, while `elastic_constants` strains the static crystal.

### From molecular dynamics

In the quasi-harmonic approximation, the frequencies depend on the volume and the shape of
the cell, but in a given cell the vibrations are harmonic. Molecular dynamics includes all
of the anharmonicity. [`md_elastic_constants`](../properties/md-elastic.md) computes the
elastic constants from the mean stress of MD runs under small strains.

Here MDAPY runs the model on a [GPU](../simulation/gpu.md) with 4 × 4 × 4 copies of the
structure, 6912 atoms, for 120 ps under each of the 12 strains. Each temperature takes
about 11 minutes on a GH200 (22 on a V100):

<!-- skip-test -->
```python
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

gpu = MIRAP("mirap.txt.xz", device="cuda")
crystal = replicate(sqs, (4, 4, 4))
hot = np.arange(300, 1001, 100.0)
md = [
    md_elastic_constants(
        crystal, gpu, t, timestep=0.002, equilibration=10000, production=50000
    )
    for t in hot
]
for t, result in zip(hot[::3], md[::3]):
    print("%.0f K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % (t, *cubic(result.constants)))
```

```text
300 K: C11 262.7, C12 164.0, C44 132.8 GPa
600 K: C11 239.2, C12 154.2, C44 120.5 GPa
900 K: C11 215.5, C12 144.2, C44 107.6 GPa
```

With `method="fluctuation"`, the constants come from the [fluctuations of the
stress](../properties/md-elastic.md#from-the-fluctuations-of-the-stress) instead, and no
strains are needed. At each temperature, the crystal first runs for 1 ns at zero pressure
to find its mean box and then for 1 ns in that box. This takes about 24 minutes per
temperature on a GH200:

<!-- skip-test -->
```python
fluctuating = [
    md_elastic_constants(
        crystal, gpu, t, timestep=0.002, equilibration=10000, production=500000,
        method="fluctuation",
    )
    for t in hot
]  # fmt: skip
for t, result in zip(hot[::3], fluctuating[::3]):
    print("%.0f K: C11 %.1f, C12 %.1f, C44 %.1f GPa" % (t, *cubic(result.constants)))
```

```text
300 K: C11 263.0, C12 164.0, C44 133.0 GPa
600 K: C11 239.2, C12 154.0, C44 120.6 GPa
900 K: C11 215.6, C12 143.9, C44 107.7 GPa
```

At 300, 600 and 900 K, the two methods agree within 0.3 GPa.

The next figure compares both with the isothermal constants of the quasi-harmonic
approximation:

<!-- skip-test -->
```python
quasi = np.array([cubic(c) for c in thermal.isothermal])
dynamic = np.array([cubic(result.constants) for result in md])
spread = np.array([cubic(result.errors) for result in md])
fluctuation = np.array([cubic(result.constants) for result in fluctuating])
with plot.style():
    fig, ax = plot.figure("single")
    columns = [[], [], []]  # of the legend: each row one constant
    for k, name in enumerate(("C$_{11}$", "C$_{12}$", "C$_{44}$")):
        (line,) = ax.plot(temperatures, quasi[:, k], label=f"{name}, quasi-harmonic")
        bars = ax.errorbar(hot, dynamic[:, k], spread[:, k], fmt="o",
                           color=line.get_color(), capsize=2,
                           label=f"{name}, MD, strains")  # fmt: skip
        (boxes,) = ax.plot(hot, fluctuation[:, k], "s", ms=9, mfc="none",
                           color=line.get_color(),
                           label=f"{name}, MD, fluctuations")  # fmt: skip
        for column, handle in zip(columns, (line, bars, boxes)):
            column.append(handle)
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel("elastic constants (GPa)")
    ax.legend(handles=sum(columns, []), ncol=3, fontsize="x-small", markerscale=0.7)
    plot.save(fig, "images/crconi-md", formats=("png",))
```

![Isothermal elastic constants of CrCoNi: quasi-harmonic against molecular dynamics](images/crconi-md.png)

*The isothermal elastic constants of CrCoNi with the MIRAP model. Lines are from the
quasi-harmonic approximation, filled points from MD under strains (their standard errors
are smaller than the points), and open squares from the fluctuations in MD.*

At 300 K, the values from MD are higher than those of the quasi-harmonic approximation, by
2.5 GPa for C11 and by 1 GPa for C12 and C44. When the temperature rises, C11 and C12
decrease more slowly in MD, so the difference grows. At 600 K, C11 is 239.2 GPa in MD
against 235.3 GPa, and C12 is 154.2 against 151.1 GPa. C44 stays close, at 120.5 against
119.3 GPa.

MD treats the atoms as classical particles. The quasi-harmonic approximation is quantum
mechanical and includes the zero-point vibrations. From 300 K on, this difference has
little effect on the constants. Below 300 K, use the quasi-harmonic constants.

### Against measurements

[Laplanche et al. (2018)](../reference/references.md#laplanche2018) measured the elastic
moduli of CrCoNi by resonant ultrasound and fitted them as functions of temperature.
Ultrasound is too fast for heat to flow, so these moduli are adiabatic. The model must
therefore be compared through its adiabatic constants, averaged over the orientations of a
polycrystal by the Voigt–Reuss–Hill method.

MD gives isothermal constants. The adiabatic ones differ by the effect of the heat that a
strain releases, which the code takes from the quasi-harmonic approximation at the same
temperature. In a cubic crystal, this correction is the same for C11 and C12 and zero for
C44. It therefore raises the bulk modulus and leaves the shear modulus unchanged:

<!-- skip-test -->
```python
def moduli(constants):
    """Young's and shear moduli of a polycrystal, Hill averages, of each (6, 6)
    constants."""
    results = [ElasticResult(c) for c in constants]
    return np.array([[r.young_modulus(), r.shear_modulus()] for r in results])


# the heat that a strain releases, added to the isothermal constants of MD
at = np.searchsorted(temperatures, hot)
heat = thermal.adiabatic[at] - thermal.isothermal[at]
quasi = moduli(thermal.adiabatic)
strains = moduli(np.array([r.constants for r in md]) + heat)
fluctuations = moduli(np.array([r.constants for r in fluctuating]) + heat)
einstein = 1 / (np.exp(362 / hot) - 1)
measured = np.stack([244.9 - 32 * einstein, 93.6 - 11.9 * einstein], axis=1)

for k, name in enumerate(("Young's modulus", "shear modulus")):
    print(f"{name} (GPa): quasi-harmonic, MD by strains, by fluctuations, measured")
    for t in (300, 600, 900):
        i, j = np.flatnonzero(temperatures == t)[0], np.flatnonzero(hot == t)[0]
        print(
            f"  {t:.0f} K: {quasi[i, k]:.1f}, {strains[j, k]:.1f}, "
            f"{fluctuations[j, k]:.1f}, {measured[j, k]:.1f}"
        )

with plot.style():
    fig, axes = plot.figure("double", ncols=2)
    for k, (ax, name) in enumerate(
        zip(axes, ("Young's modulus (GPa)", "shear modulus (GPa)"))
    ):
        ax.plot(
            temperatures,
            quasi[:, k],
            "-o",
            color="#2a78d6",
            label="MIRAP, quasi-harmonic",
        )
        ax.plot(hot, strains[:, k], "o", color="#d55e00", markersize=4,
                label="MIRAP, MD, strains")  # fmt: skip
        ax.plot(hot, fluctuations[:, k], "s", color="#d55e00", markerfacecolor="none",
                markersize=7, label="MIRAP, MD, fluctuations")  # fmt: skip
        ax.plot(hot, measured[:, k], "X", color="#1f1f1e", label="Exp.")
        ax.set_xlabel("temperature (K)")
        ax.set_ylabel(name)
    axes[1].legend(frameon=False)
    plot.save(fig, "images/crconi-moduli", formats=("png",))
```

```text
Young's modulus (GPa): quasi-harmonic, MD by strains, by fluctuations, measured
  300 K: 230.7, 233.3, 233.7, 231.2
  600 K: 207.0, 209.3, 209.6, 206.3
  900 K: 184.3, 184.3, 184.8, 180.3
shear modulus (GPa): quasi-harmonic, MD by strains, by fluctuations, measured
  300 K: 88.2, 89.2, 89.4, 88.5
  600 K: 78.5, 79.3, 79.4, 79.2
  900 K: 69.3, 69.1, 69.3, 69.6
```

![Young's and shear moduli of CrCoNi against temperature: the MIRAP model in the quasi-harmonic approximation and in molecular dynamics, by strains and by fluctuations, against measurements](images/crconi-moduli.png)

*Young's modulus and the shear modulus of polycrystalline CrCoNi against temperature, from
the MIRAP model by the three methods and from the fits to the measurements (crosses).*

At 300, 600 and 900 K, the quasi-harmonic approximation and MD agree within 3.0 GPa, and
the two MD methods within 0.5 GPa. The shear modulus agrees with the measurements within
0.9 GPa. Young's modulus deviates more as the temperature rises, and is 2 to 2.5 % too
high at 900 K.

## See also

- [Elastic constants](../properties/elastic-constants.md), [Elastic constants from
  molecular dynamics](../properties/md-elastic.md) and [Elastic constants at finite
  temperature](../properties/thermal-elastic.md).
- [Phonons](../properties/phonons.md) and [Quasi-harmonic
  approximation](../properties/quasi-harmonic.md).
- [MIRAP](../simulation/potentials/mirap.md) and [On the GPU](../simulation/gpu.md).

Next: [Generated training sets for aluminum](aluminium-training.md).

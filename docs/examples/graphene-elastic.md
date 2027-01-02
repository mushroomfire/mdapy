# Elastic constants of graphene

A sheet of graphene is stiff in its plane and soft across it. At any temperature,
vibrations across the plane, whose frequency is quadratic in the wave vector, ripple the
sheet, and the ripples make it softer in its plane.

This page computes the elastic constants of graphene in three ways: for the static sheet,
in the quasi-harmonic approximation, and with MD from 100 to 1000 K. It then shows how
they depend on the size of the sheet. The potential is a
[NEP](../simulation/potentials/nep.md) model of carbon, trained with TorchNEP on the
GAP-2017 data. The [graphene polycrystal](graphene-polycrystal.md) uses the same model.

The functions themselves are described in [Sheets](../properties/sheets.md),
[Quasi-harmonic approximation](../properties/quasi-harmonic.md) and [Elastic constants
from molecular dynamics](../properties/md-elastic.md).

!!! note "Cite the model and the data"

    The model comes from [Wu et al. (2026),
    TorchNEP](../reference/references.md#wu2026torchnep), and was trained on the data of
    [Deringer and Csányi (2017)](../reference/references.md#deringer2017). Cite both when
    you use it.

Download the model [`nep.txt`](carbon/nep.txt) into the working directory.

## At 0 K

<!-- skip-test -->
```python
import numpy as np
import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import NEP
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

potential = NEP("nep.txt")
crystal = build_crystal("graphene", 2.46, c=20.0, elements="C")
sheet = crystal.with_box(mdapy.Box(crystal.box.matrix, pbc=(True, True, False)))
sheet = minimize(sheet, potential, cell="full", max_stress=1e-3).system


def hexagonal(c):
    """C11, averaged over xx and yy, C12 and C66 of a sheet, in N/m."""
    return np.mean(np.diag(c)[:2]), c[0, 1], c[2, 2]


static = elastic_constants(sheet, potential)
print("C11 %.1f, C12 %.1f, C66 %.1f N/m" % hexagonal(static.constants))
print(f"area modulus {static.area_modulus():.1f} N/m")
```

```text
C11 359.2, C12 51.2, C66 154.0 N/m
area modulus 205.2 N/m
```

The area modulus is the tension per relative change of the area. For a hexagonal sheet, it
is $(C_{11} + C_{12})/2$.

## The quasi-harmonic approximation

[`quasi_harmonic`](../properties/quasi-harmonic.md) finds the area of the sheet at each
temperature from the free energy of its vibrations, and computes the area modulus at this
area. This takes a second:

<!-- skip-test -->
```python
from mdapy.properties.thermodynamics import quasi_harmonic

temperatures = np.arange(0, 951, 25.0)
qha = quasi_harmonic(sheet, potential, temperatures, mesh=100)
for t, area, modulus in zip(temperatures[::8], qha.area[::8], qha.area_modulus[::8]):
    print(f"{t:3.0f} K: area {area:.4f} Å² per atom, area modulus {modulus:.1f} N/m")
```

```text
  0 K: area 2.5940 Å² per atom, area modulus 194.2 N/m
200 K: area 2.5919 Å² per atom, area modulus 187.1 N/m
400 K: area 2.5887 Å² per atom, area modulus 177.7 N/m
600 K: area 2.5856 Å² per atom, area modulus 166.7 N/m
800 K: area 2.5827 Å² per atom, area modulus 154.5 N/m
```

The static sheet has an area of 2.581 Å² per atom. The zero-point vibrations stretch it by
0.5 %, which lowers its modulus to 194 N/m at 0 K. When the sheet is heated, the
vibrations across it make it shrink and soften. Near 950 K its area falls to the static
one. In a sheet smaller than that, these vibrations have imaginary frequencies, so the
approximation ends there, as
[Sheets](../properties/sheets.md#quasi-harmonic-approximation) explains.

## From molecular dynamics

[`md_elastic_constants`](../properties/md-elastic.md) includes all the anharmonic
vibrations. For a sheet, its default method uses the fluctuations of the stress at the
mean area of the sheet. In this example, the sheet has 16 × 16 cells, which are 512 atoms,
and the time step is 0.5 fs. At each temperature, the first 500 ps at zero pressure give
the mean area, and 500 ps at that area give the fluctuations.

The model runs on a [GPU](../simulation/gpu.md) in double precision. This is needed for
the Born term, which is computed from differences of the virial under strains of 10⁻⁵:

<!-- skip-test -->
```python
from mdapy.properties.elastic import md_elastic_constants
from mdapy.transform import replicate

gpu = NEP("nep.txt", device="cuda", precision="double")
big = replicate(sheet, (16, 16, 1))
hot = [100, 200, 300, 400, 600, 800, 1000]
md = [
    md_elastic_constants(
        big, gpu, t, timestep=0.0005, equilibration=20000, production=1000000
    )
    for t in hot
]
for t, result in zip(hot, md):
    print(
        "%4d K: C11 %.1f, C12 %.1f, C66 %.1f N/m" % (t, *hexagonal(result.constants)),
        f"area modulus {result.area_modulus():.1f} N/m",
    )
```

```text
 100 K: C11 349.4, C12 46.0, C66 151.4 N/m area modulus 197.7 N/m
 200 K: C11 341.0, C12 41.8, C66 148.3 N/m area modulus 191.4 N/m
 300 K: C11 332.2, C12 36.7, C66 146.4 N/m area modulus 184.5 N/m
 400 K: C11 326.1, C12 34.4, C66 144.1 N/m area modulus 180.3 N/m
 600 K: C11 309.2, C12 27.0, C66 138.9 N/m area modulus 168.0 N/m
 800 K: C11 303.4, C12 25.6, C66 137.2 N/m area modulus 164.5 N/m
1000 K: C11 298.4, C12 26.0, C66 134.2 N/m area modulus 162.2 N/m
```

Each temperature took about an hour on one V100. The standard errors are 1 to 3 N/m for
C11, 0.6 to 2 N/m for C12 and 0.2 to 1.2 N/m for C66. Long runs are needed because the
vibrations across the sheet change slowly.

## Why not strains

`method="strain"` uses the mean stress under strains of +1 % and −1 %. For a sheet, this
gives wrong constants, because a compressed sheet wrinkles. It bends out of its plane
instead of becoming shorter, and so it resists less than when it is stretched.

The same 512 atoms at 100 K show this. A stretch of 1 % along x raises the tension by 3.4
N/m, but a compression of 1 % lowers it by only 2.5 N/m. The heights of the atoms spread
by 0.1 Å without strain and under the stretch, and by 0.5 Å under the compression. The
method averages the two responses. At 100 K, it gives a C11 of about 300 N/m along x and
250 N/m along y, although the two are equal by the symmetry of graphene. With strains
of only ±0.2 % the same runs give 349 N/m along x and 348 N/m along y, and the
fluctuations give 349 N/m for both. This is why `md_elastic_constants` uses the fluctuations
for a sheet, unless you set `method="strain"`.

## Molecular dynamics and the quasi-harmonic approximation

For a fair comparison, both methods must include the same vibrations. Therefore, give the
approximation a `mesh` with as many cells as the sheet in MD. With 16 × 16 cells, the two
then agree within 5 % from 100 to 800 K, as the figure below shows. The remaining
difference has two causes:

- Below about 250 K, MD gives the stiffer sheet. Its atoms are classical, so it lacks the
  zero-point vibrations that soften the sheet in the approximation.
- Above this temperature, MD gives the softer sheet, because it includes the anharmonic
  vibrations that the approximation leaves out.

The effect of the anharmonic vibrations grows with the size of the sheet. The frequency of
the vibrations across the sheet falls as the square of the wave vector. The longest
vibrations, which are as long as the sheet, therefore have the largest amplitude, and they
ripple the sheet. When a rippled sheet is stretched, its ripples flatten first, which
costs little energy. The sheet is therefore softer in its plane than a flat one. A larger
sheet has room for longer ripples and is softer still.

The quasi-harmonic approximation treats the vibrations as harmonic at each area. It
includes that they stiffen when the sheet is stretched, which softens the sheet on
heating. It does not include that ripples of different wavelengths affect each other. MD
includes both. The next code compares the two at 300 K for four sizes:

<!-- skip-test -->
```python
cells = [8, 16, 24, 32]
by_size = [
    md_elastic_constants(
        replicate(sheet, (n, n, 1)), gpu, 300.0, timestep=0.0005,
        equilibration=20000, production=1000000,
    )
    for n in cells
]  # fmt: skip
by_mesh = [
    quasi_harmonic(sheet, potential, [300.0], mesh=n).area_modulus[0] for n in cells
]
```

| Sheet | Atoms | Area modulus, molecular dynamics | Area modulus, quasi-harmonic |
|---|---:|---:|---:|
| 8 × 8 | 128 | 195.5 ± 0.1 N/m | 190.3 N/m |
| 16 × 16 | 512 | 184.5 ± 1.2 N/m | 186.5 N/m |
| 24 × 24 | 1152 | 167.6 ± 2.1 N/m | 184.8 N/m |
| 32 × 32 | 2048 | 158.6 ± 4.8 N/m | 184.0 N/m |

With 8 × 8 cells, the modulus from MD is 3 % higher than in the approximation. At 100 K it
is 4 % higher, 201.4 ± 0.1 N/m against 193.5 N/m. This is the effect of the zero-point
vibrations, which only the approximation includes. In MD, the modulus continues to fall
for larger sheets, by 19 % from 8 × 8 to 32 × 32 cells. In the approximation, it levels
off, at 183 N/m for a mesh of 100. The constants that MD gives for a free sheet therefore
belong to the size of that sheet.

A bulk crystal has no such soft vibrations, and the two methods agree within 5 % up to
1000 K, for example for [CrCoNi](crconi.md#from-molecular-dynamics).

<!-- skip-test -->
```python
from mdapy.visualization import plot

strained = [
    md_elastic_constants(
        big, gpu, t, timestep=0.0005, equilibration=20000, production=200000,
        method="strain",
    )
    for t in hot
]  # fmt: skip
small = quasi_harmonic(sheet, potential, temperatures, mesh=16)


def spread(result):
    """The standard error of the area modulus, the errors taken as independent."""
    e = result.errors
    return np.sqrt(e[0, 0] ** 2 + e[1, 1] ** 2 + 4 * e[0, 1] ** 2) / 4


with plot.style():
    fig, (left, right) = plot.figure("double", ncols=2)
    left.plot(temperatures, qha.area_modulus, label="quasi-harmonic, mesh 100")
    left.plot(temperatures, small.area_modulus, "--", label="quasi-harmonic, mesh 16")
    left.errorbar(hot, [r.area_modulus() for r in md], [spread(r) for r in md],
                  fmt="o", capsize=2, label="MD, fluctuations")  # fmt: skip
    left.plot(hot, [r.area_modulus() for r in strained], "x", color="0.5",
              label="MD, strains")  # fmt: skip
    left.plot(0, static.area_modulus(), "s", color="0.2", label="static")
    left.set_xlabel("temperature (K)")
    left.set_ylabel("area modulus (N/m)")
    left.legend()
    right.plot(cells, by_mesh, "--", marker="^", color="C1", label="quasi-harmonic")
    right.errorbar(cells, [r.area_modulus() for r in by_size],
                   [spread(r) for r in by_size], fmt="o", color="C2", capsize=2,
                   label="MD, fluctuations")  # fmt: skip
    right.set_xticks(cells, [f"{n} × {n}" for n in cells])
    right.set_xlabel("cells of the sheet, and of the mesh")
    right.set_ylabel("area modulus at 300 K (N/m)")
    right.legend()
    plot.save(fig, "images/graphene-elastic", formats=("png",))
```

![The area modulus of graphene against the temperature and the size of the sheet](images/graphene-elastic.png)

*The area modulus of graphene with the NEP model. Left: against the temperature. The lines
are the quasi-harmonic approximation, with a mesh of 100 cells and with one of 16, as many
as in the sheet in MD. The green points are MD with 16 × 16 cells, from the fluctuations
of the stress, with their standard errors. The gray crosses are MD with strains, whose
values are too low because the compressed sheet wrinkles. Right: at 300 K against the size
of the sheet. The two methods agree for the smaller sheets and differ more and more as the
sheet grows.*

## What to keep in mind

- **Molecular dynamics is classical.** The quasi-harmonic approximation includes the
  zero-point vibrations, which stretch the sheet and soften it by 5 % at 0 K. Below about
  250 K, MD therefore gives the stiffer sheet.
- **The quasi-harmonic approximation ends near 950 K** for this model, where the sheet
  shrinks to its static area. A tension, which you set with `pressure`, keeps the sheet
  stretched.
- **Fluctuations need long runs for a sheet.** A million steps of 0.5 fs give errors of 1
  to 3 N/m for 512 atoms, and the errors grow with the size of the sheet.
- **The size is part of the result.** When you report the constants of a free sheet, also
  give the number of cells.

## See also

- [Two-dimensional materials](../properties/sheets.md) and [Elastic
  constants](../properties/elastic-constants.md).
- [Elastic constants from molecular dynamics](../properties/md-elastic.md) and
  [Quasi-harmonic approximation](../properties/quasi-harmonic.md).
- [NEP](../simulation/potentials/nep.md) and [On the GPU](../simulation/gpu.md).

Next, in Machine-learned potentials and DFT: [A machine-learned potential for
CrCoNi](crconi.md).

# Thermal conductivity from phonons

In a crystal, phonons carry heat until they scatter with other phonons.
`thermal_conductivity` computes how far each phonon gets, from the scattering of three
phonons with each other, and adds up the heat that all of them carry. This is the
relaxation-time approximation. It needs the second and third order [force
constants](force-constants.md) of the crystal and no molecular dynamics. [Masses, boundaries
and the full solution](heat-transport.md) shows how to include isotopes, alloying atoms,
grain boundaries, the scattering of four phonons and polar crystals, and how to go beyond this
approximation.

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

potential = EAM.zhou(["Cu"])
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)
moved = displaced_supercells(cell, supercell=4, method="random", count=2, seed=1)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames, cutoff_third=4.5)  # three shells

temperatures = np.arange(100.0, 801.0, 50.0)
result = thermal_conductivity(constants, temperatures, mesh=11)
result.kappa[:, 0, 0]  # W/(m K): 22.0 at 100 K, 7.7 at 300 K
```

This plots the conductivity against the temperature, and the lifetimes of the phonons at 300
K:

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(temperatures, result.kappa[:, 0, 0], marker="o")
    left.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    at = list(temperatures).index(300.0)
    right.scatter(result.frequencies, result.lifetimes[at], s=4)
    right.set(xlabel="Frequency (THz)", ylabel="Lifetime at 300 K (ps)", ylim=(0, None))
    plot.save(fig, "images/thermal-conductivity", formats=("png",))
```

![Thermal conductivity of copper](images/thermal-conductivity.png)

*Copper with `EAM.zhou`. Left: thermal conductivity of the phonons. Above the Debye
temperature it falls as 1/T. Right: lifetime of each mode at the irreducible wave vectors at
300 K. The modes with the highest frequencies live shortest.*

!!! note "Metals"
    The result is the conductivity of the phonons alone. In a metal such as copper the
    electrons carry most of the heat, about 400 W/(m K), and this calculation does not
    include them.

## Parameters

`thermal_conductivity(constants, temperatures, *, mesh, method="relaxation", sigma=None, four_phonons=False, phonons=None, mass_variances=None, boundary=None, thickness=None, symmetry=None, device="cpu", precision=None, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `constants` | `ForceConstants` | | | the second and third order force constants of the crystal, for example from [`force_constants`](force-constants.md) with `cutoff_third`, and the fourth order too for `four_phonons`. The crystal must be periodic in every direction or be a [sheet](sheets.md#thermal-conductivity), and each atom needs an element or a mass |
| `temperatures` | float64 or (T,) float64 | | K | the temperatures, positive |
| `mesh` | int32 or (3,) int32 | | | the number of wave vectors along each reciprocal lattice vector. The mesh contains Γ. For a sheet, one integer applies to its plane |
| `method` | str | `"relaxation"` | | `"relaxation"` for the relaxation-time approximation, or `"direct"` for the [full Boltzmann equation](heat-transport.md#direct-solution) |
| `sigma` | float64 or `None` | `None` | THz | the width of the Gaussians that replace the conservation of energy, see [below](#conservation-of-energy). By default MDAPY uses the linear tetrahedron method |
| `four_phonons` | bool | `False` | | whether to add the scattering of [four phonons](heat-transport.md#four-phonons). `constants` must contain the fourth order |
| `phonons` | `Phonons` or `None` | `None` | | phonons of the same cell to use instead of those of the second order, for example those of a [polar crystal](heat-transport.md#polar-crystals) |
| `mass_variances` | bool, dict or (n,) float64 | `None` | | scattering by [isotopes and alloying atoms](heat-transport.md#masses): `True` for natural isotopes, or the variance of the mass relative to its mean squared, for each element or each atom of the cell. `None` means none |
| `boundary` | float64 or `None` | `None` | Å | the size of the sample or of its grains, whose [boundaries](heat-transport.md#boundaries) scatter the phonons. `None` means none |
| `thickness` | float64 or `None` | `None` | Å | the thickness of a [sheet](sheets.md#thermal-conductivity). A sheet needs it, and a crystal does not accept it |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry of the crystal, found by [spglib](../analysis/space-group.md), to compute only the irreducible wave vectors. `None` means `True` |
| `device` | str | `"cpu"` | | `"cpu"` for the processor or `"cuda"` for a [GPU](#on-a-gpu) |
| `precision` | str or `None` | `None` | | `"double"` or, on a GPU only, [`"mixed"`](#on-a-gpu). `None` means `"double"` |
| `progress` | callable | `None` | | called as `progress(done, total)` with the number of finished pieces of the calculation |
| `cancel` | `CancelToken` | `None` | | stops the calculation at the next piece, which raises `Cancelled` |

### Converging the result

Three choices change the result, and you should converge each of them. The numbers are for
copper with `EAM.zhou` at 300 K, in W/(m K):

- **`cutoff_third`** of the force constants: 12.0 with the nearest neighbors, 11.6 with two
  shells, 7.67 with three (4.5 Å) and 7.71 within 6 Å, on a mesh of 11 and in a supercell of
  5 × 5 × 5 primitive cells.
- **The supercell** of the force constants: 7.72 with 4 × 4 × 4 primitive cells and 7.67
  with 5 × 5 × 5.
- **`mesh`**: 7.72 with 11, 7.89 with 15 and 7.96 with 19.

The time grows with the number of irreducible wave vectors times the number of all wave
vectors, and in large cells with the fourth power of the number of modes. On an Apple M5 with
10 cores, copper takes 0.08 s with a mesh of 11, 0.3 s with 15 and 0.9 s with 19. A cell of 64
atoms takes 10 s with a mesh of 3.

### On a GPU { #on-a-gpu }

Fine meshes and large cells are much faster on a [GPU](../getting-started/installation.md#on-a-gpu).
Set `device="cuda"`:

<!-- skip-test -->
```python
result = thermal_conductivity(constants, temperatures, mesh=19, device="cuda")
```

The GPU computes the scattering, including that of [four
phonons](heat-transport.md#four-phonons) and that by masses, and solves the [full
Boltzmann equation](heat-transport.md#direct-solution). The processor computes the phonons
of the mesh and the group velocities. The results are the same as on the processor to
rounding. The table shows the time in s for one temperature on two GPUs and on six cores of
an Intel Xeon E5-2698 v4:

| Crystal | Mesh | 6 cores | V100 | A100 |
|---|---|---|---|---|
| Cu, 1 atom in the cell | 19 | 3.6 | 0.3 | 0.2 |
| Cu<sub>3</sub>Ni, 4 atoms | 19 | 55 | 1.0 | 0.7 |
| alloy, 8 atoms | 9 | 17 | 0.5 | 0.3 |
| alloy, 36 atoms | 4 | 51 | 1.3 | 0.8 |
| alloy, 72 atoms | 3 | 153 | 2.7 | 1.8 |

These times are in double precision, the default here. Most consumer GPUs are slow in double
precision. On an RTX A2000, the cell of 4 atoms takes longer than on the processor of the
same computer. With `precision="mixed"`, the GPU computes the strength of each scattering in
single precision and everything else in double. The conductivity and the lifetimes then
change by less than 1e-6 of their value, and on that card the cell of 36 atoms takes 7 s
instead of 20 s.

### Conservation of energy

Three phonons can scatter only if their energies match. On a mesh of wave vectors they never
match exactly, so the condition has to be spread over a range of energies.

By default MDAPY interpolates the frequencies between the points of the mesh with the linear
tetrahedron method ([Togo et al. (2015)](../reference/references.md#togo2015)). It averages
over the tetrahedra that the symmetry operations of the crystal produce, and over modes of
the same frequency, so that the result keeps the symmetry of the crystal.

With `sigma`, the condition becomes a Gaussian of this width. This is faster, but on a
coarse mesh a narrow Gaussian misses most scatterings, and the conductivity comes out much
too large. For copper at 300 K and a width of 0.1 THz, it is 222 W/(m K) on a mesh of 5,
where the tetrahedra give 8.6. On a mesh of 7 it is 8.1, against 7.4.

The mesh of a [sheet](sheets.md#thermal-conductivity) lies in its plane, and linear triangles take
the place of the tetrahedra.

### Without symmetry

With `symmetry=False`, MDAPY still uses that q and −q have the same phonons. The group
velocities of modes with the same frequency are then not averaged over the rotations of the
crystal. On a coarse mesh, the conductivity may therefore deviate from the symmetry of the
crystal.

## Results

`thermal_conductivity` returns a `ThermalConductivity`. Besides the conductivity, it
contains the modes at the irreducible wave vectors. All attributes are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `method` | str | | `"relaxation"` or `"direct"` |
| `temperatures` | (T,) float64 | K | the temperatures |
| `kappa` | (T, 3, 3) float64 | W/(m K) | the thermal conductivity, from the heat that phonons carry with their group velocities |
| `thickness` | float64 or `None` | Å | the thickness of a sheet, over which its conductivity is taken. `None` for a crystal |
| `kappa_coherences` | (T, 3, 3) float64 | W/(m K) | what the [coherences](heat-transport.md#coherences) between modes add to it |
| `q` | (Q, 3) float64 | | the irreducible wave vectors, in units of the reciprocal lattice vectors of the cell |
| `weights` | (Q,) int64 | | how many wave vectors of the mesh each irreducible one stands for |
| `frequencies` | (Q, 3n) float64 | THz | the frequencies |
| `group_velocities` | (Q, 3n, 3) float64 | Å/ps | the group velocities, as from [`Phonons.group_velocities`](phonons.md#group-velocities) |
| `gamma` | (T, Q, 3n) float64 | THz | the imaginary part of the self energy of each mode from the scattering of three phonons, which is half its linewidth |
| `gamma_four` | (T, Q, 3n) float64 | THz | the same from the scattering of four phonons. It is zero without `four_phonons` |
| `gamma_masses`, `gamma_boundary` | (Q, 3n) float64 | THz | the same from the masses and the boundaries. They are zero without these |
| `lifetimes` | (T, Q, 3n) float64 | ps | the lifetime of each mode, 1/(4π γ), with γ the sum of these four. It is infinite for modes that do not scatter, and these are left out of the conductivity |
| `heat_capacities` | (T, Q, 3n) float64 | eV/K | the heat capacity of each mode |
| `mean_free_paths` | (T, Q, 3n, 3) float64 | Å | how far each mode carries its heat, as a vector. This is the group velocity times the lifetime, and in the direct solution what replaces it. It is zero for modes that do not scatter |
| `by_mean_free_path(lengths=None)` | (M,) and (T, M, 3, 3) float64 | Å, W/(m K) | the lengths, and the [part of `kappa`](heat-transport.md#which-phonons) from modes whose mean free path is no longer than each. By default, 200 lengths between the shortest and the longest |
| `by_frequency(frequencies=None)` | (M,) and (T, M, 3, 3) float64 | THz, W/(m K) | the same up to each frequency. By default, 200 frequencies from zero to the highest |

## Errors

`thermal_conductivity` raises `InvalidParameter` when

- the force constants have no third order, or no fourth order for `four_phonons`;
- the box is neither periodic in every direction nor that of a [sheet](sheets.md);
- `thickness` is missing for a sheet or given for a crystal, or the `mesh` of a sheet has
  more than one wave vector along z;
- an atom has neither element nor mass;
- a temperature, `sigma`, `boundary` or `thickness` is not positive, or `mesh` does not consist of
  positive integers;
- `method` is neither of the two, or `phonons` are those of another cell;
- `mass_variances` are negative, lack an element, or are not one for each atom of the cell;
- the direct solution would need more than half of the memory of the machine;
- `device` or `precision` has another value, `precision` is `"mixed"` on the processor, or
  there is no GPU for `device="cuda"`;
- the collision matrix of the direct solution is not positive definite, because the mesh is
  too coarse for the temperature or `sigma` is too small.

The methods `by_mean_free_path` and `by_frequency` raise it when the limits are not a list of
numbers.

It raises `Cancelled` when it is cancelled, and `MemoryError` when the phonons of the mesh do
not fit in the memory of the GPU.

## Definition

A mode $\lambda = (\mathbf q, s)$ is the branch $s$ at the wave vector $\mathbf q$, with the
angular frequency $\omega_\lambda$. It scatters with two others,
$\lambda' = (\mathbf q', s')$ and $\lambda'' = (\mathbf q'', s'')$, for which
$\mathbf q = \mathbf q' + \mathbf q''$ up to a reciprocal lattice vector. Half the rate at
which it scatters is

$$
\Gamma_\lambda = \frac{18\pi}{\hbar^2} \sum_{\lambda'\lambda''}
\left|\Phi_{-\lambda\lambda'\lambda''}\right|^2
\Big[(n_{\lambda'} + n_{\lambda''} + 1)\,\delta(\omega_\lambda - \omega_{\lambda'} - \omega_{\lambda''})
+ (n_{\lambda'} - n_{\lambda''})\big(\delta(\omega_\lambda + \omega_{\lambda'} - \omega_{\lambda''})
- \delta(\omega_\lambda - \omega_{\lambda'} + \omega_{\lambda''})\big)\Big],
$$

where $\hbar$ is the reduced Planck constant, $n_\lambda$ the Bose–Einstein occupation at
the temperature and $-\lambda$ the mode $(-\mathbf q, s)$. The delta functions $\delta$ are
integrated over the tetrahedra of the mesh, or replaced by Gaussians of width `sigma`. The
strength of the scattering is

$$
\Phi_{\lambda\lambda'\lambda''} = \frac{1}{\sqrt N}\frac{1}{3!}
\sum_{a\alpha, b\beta, c\gamma} \Psi_{a\alpha, b\beta, c\gamma}
\frac{e_{a\alpha}(\lambda)\, e_{b\beta}(\lambda')\, e_{c\gamma}(\lambda'')}
{\sqrt{m_a m_b m_c}}
\sqrt{\frac{\hbar^3}{8\,\omega_\lambda\omega_{\lambda'}\omega_{\lambda''}}}\;
e^{i(\mathbf q'\cdot\mathbf r_{ab} + \mathbf q''\cdot\mathbf r_{ac})}.
$$

Here $\Psi$ are the third order force constants of an atom $a$ of the cell and the atoms $b$
and $c$ of the crystal, along the Cartesian directions $\alpha$, $\beta$ and $\gamma$.
$m_a$, $m_b$ and $m_c$ are the masses, and $e_{a\alpha}(\lambda)$ is the component $\alpha$
of the polarization of atom $a$ in the mode $\lambda$. $\mathbf r_{ab}$ and $\mathbf r_{ac}$
are the shortest vectors from atom $a$ to $b$ and $c$ through the periodic boundaries, $N$
is the number of wave vectors of the mesh, and $i$ in the exponent is the imaginary unit
([Togo et al. (2015)](../reference/references.md#togo2015)).

`gamma` is Γ<sub>λ</sub>/2π, and the lifetime is τ<sub>λ</sub> = 1/(2Γ<sub>λ</sub>). Modes
of the same frequency get the mean of their Γ. The conductivity is

$$
\kappa_{\alpha\beta} = \frac{1}{N V} \sum_\lambda C_\lambda\,
v_{\lambda\alpha} v_{\lambda\beta}\, \tau_\lambda ,
$$

where $V$ is the volume of the cell, for a sheet its area times `thickness`, $C_\lambda$ the heat capacity of the mode,
$v_{\lambda\alpha}$ the component $\alpha$ of its group velocity and $\tau_\lambda$ its
lifetime. MDAPY sums over the irreducible wave vectors with their weights, and averages
$v_\alpha v_\beta$ over the rotations of the crystal ([Togo et al.
(2023)](../reference/references.md#togo2023)).

!!! quote "Please cite"

    [Togo et al. (2015)](../reference/references.md#togo2015), whose method MDAPY follows.

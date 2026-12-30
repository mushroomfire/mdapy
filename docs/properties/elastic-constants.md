# Elastic constants

The elastic constants tell how much stress a crystal builds up when you strain it.
`elastic_constants` computes them at 0 K: it strains the crystal a little in each direction,
relaxes the atoms, and measures the stress. From the result you get the bulk, shear and
Young's moduli, for a polycrystal or along any direction of the crystal.

<!-- skip-test -->
```python
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

relaxed = minimize(crystal, potential, cell="full", max_stress=1e-4).system
result = elastic_constants(relaxed, potential)
result.constants  # (6, 6) GPa
result.bulk_modulus(), result.shear_modulus("voigt")
```

!!! warning "Relax the box first"
    The function does not relax the box. If the box is under stress, you get the constants
    of a strained crystal, so relax it to zero stress first, as above.

For the constants under pressure and those of third order, see [Elastic constants under
pressure](elastic-pressure.md). For the constants at a temperature, see [the quasi-harmonic
approximation](thermal-elastic.md) or [molecular dynamics](md-elastic.md).

## Along directions

A crystal is stiffer along some directions than along others. The methods of the result take
one direction or an array of directions and return

- the Young's modulus and the linear compressibility along a direction;
- the shear modulus on a plane along a direction;
- the Poisson ratio for a stretch along one direction and the contraction along another;
- the anisotropy as a single number, which is zero for an isotropic crystal.

[`plot.elastic_surface`](../analysis/visualization/plots.md) draws a quantity along every
direction, and `plot.elastic_section` along the directions in a plane. The example [Elastic
anisotropy of copper and titanium](../examples/elastic-anisotropy.md) explains such results
in detail.

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize
from mdapy.visualization import plot


def constants(structure, a, element, repeat, c=None):
    potential = EAM.zhou([element])
    crystal = build_crystal(structure, a, c=c, elements=element, repeat=repeat)
    relaxed = minimize(crystal, potential, cell="full", max_stress=1e-4).system
    return elastic_constants(relaxed, potential)


copper = constants("fcc", 3.615, "Cu", (3, 3, 3))
titanium = constants("hcp", 2.95, "Ti", (4, 4, 3), c=4.68)  # c along z
print(copper.young_modulus([[1, 0, 0], [1, 1, 0], [1, 1, 1]]))  # GPa
print(copper.universal_anisotropy(), titanium.universal_anisotropy())
print(titanium.linear_compressibility([[1, 0, 0], [0, 0, 1]]))  # 1/GPa

with plot.style():
    fig, (left, right) = plot.figure(
        "double", nrows=1, ncols=2, subplot_kw={"projection": "3d"}
    )
    plot.elastic_surface(copper, ax=left)
    plot.elastic_surface(titanium, ax=right)
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    fig.savefig("images/elastic-surfaces.png", dpi=200)
```

```text
[ 66.63540948 130.30363359 191.19854312]
1.8275734112530406 0.3528895390792597
[0.00347453 0.00256451]
```

![The Young's modulus of copper and of titanium along every direction](images/elastic-surfaces.png)

*The Young's modulus along every direction, computed with the EAM potentials of Zhou et al.
a: Copper is cubic, stiffest along ⟨111⟩ and softest along ⟨100⟩. b: Titanium is hexagonal,
stiffest along its c axis, and has the same modulus in all directions around this axis.*

The directions refer to the x, y and z axes of the box. If you built the crystal with an
`orientation`, its crystal directions are turned accordingly.

## Parameters

`elastic_constants(system, calculator, *, strain=1e-3, relax=True, max_force=1e-4, max_steps=5000, symmetry=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal, periodic in every direction, or a [sheet](sheets.md). To relax the positions, it needs a `mass` or an `element` column |
| `calculator` | `Calculator` | | | computes the virial, and to relax the positions also energies and forces |
| `strain` | float64 | 1e-3 | | the size $\delta$ of the strains |
| `relax` | bool | `True` | | whether the atoms relax in each strained box (relaxed-ion constants) or keep their places in it (clamped-ion constants) |
| `max_force` | float64 | 1e-4 | eV/Å | the largest force left at the end of each relaxation. The limit is 10<sup>−4</sup> of the largest force that the strain makes, if this is smaller than `max_force`, but never below 10<sup>−3</sup> `max_force` |
| `max_steps` | int32 | 5000 | | the largest number of steps of each relaxation |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry operations of the crystal, found by [spglib](../analysis/space-group.md), to compute fewer strains. `None` means `True` |

With symmetry, a cubic crystal needs 3 strains instead of 12: a stretch, a compression and a
shear. Magnetic moments lower the symmetry, and if they are vectors there is no symmetry to
use, as in [`phonons`](phonons.md).

If the box is periodic along two vectors in the x-y plane only, the system is a
[sheet](sheets.md), and its constants are in N/m.

**With DFT.** The constants of a metal need a [dense k-point
mesh](../dft/convergence.md#elastic-constants-of-a-metal). All strained cells must use the
same mesh:

- [`DFT`](../dft/dft.md) keeps the mesh of the unstrained crystal for all of them, also when
  you set `kspacing`.
- `VASP` does not do this, so give it `kpoints`.
- With `kspacing`, `DFT` starts every strained cell from the atoms and their `magmoms`, even
  with `restart=True`. If the calculator has reached a magnetic state from which it should
  continue, give `kpoints` and `restart=True`.

**With a potential that ends abruptly at its cutoff**, the constants can depend on `strain`,
because neighbors near the cutoff enter or leave it. This happens for fcc metals with the
[Zhou potentials](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley).

## Results

`elastic_constants` returns an `ElasticResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `constants` | (6, 6) float64 | the elastic constants $C$ in GPa, in Voigt order xx, yy, zz, yz, xz, xy; read-only |
| `bulk_modulus(average="hill")` | float64 | the bulk modulus in GPa, as the `"voigt"`, `"reuss"` or `"hill"` average |
| `shear_modulus(average="hill", *, normal=None, direction=None)` | float64 or (N,) float64 | the shear modulus in GPa, with the same averages. With `normal` and `direction`, the modulus for a shear on the plane normal to `normal` along `direction`. The two must be perpendicular, each (3,) float64, or (N, 3) float64 for N pairs |
| `young_modulus(direction=None, *, average="hill")` | float64 or (N,) float64 | the Young's modulus in GPa along a direction (3,) float64 of any length, or along each of (N, 3) float64. Without a direction, that of a polycrystal, from the bulk and shear moduli of `average` |
| `poisson_ratio(direction=None, transverse=None, *, average="hill")` | float64 or (N,) float64 | the Poisson ratio for a stretch along `direction` and the contraction along `transverse`, which must be perpendicular, for one pair or N pairs. Without them, that of a polycrystal |
| `linear_compressibility(direction)` | float64 or (N,) float64 | the linear compressibility in 1/GPa along one or N directions |
| `universal_anisotropy()` | float64 | the universal anisotropy index $A^\mathrm U$ |
| `sound_velocities(system, direction)` | (3,) or (N, 3) float64 | the velocities in km/s of the three sound waves along one or N directions, from the softest to the stiffest. The density comes from `system`, the crystal of these constants, which needs a `mass` or an `element` column. A wave against which the crystal is unstable has NaN |
| `strain_modes()` | (6,) float64, (6, 3, 3) float64 | the eigenvalues of the elastic constants in GPa, ascending, and the strain tensor of each. A crystal pushed along one of these strains answers with a stress along the same strain |
| `is_stable()` | bool | whether the crystal is stable against every small strain, which means that all six eigenvalues are positive |
| `errors` | (6, 6) float64 or `None` | the standard errors in GPa when the constants come from [molecular dynamics](md-elastic.md); `None` here |

For a sheet it returns a [`SheetElasticResult`](sheets.md).

## Definition

The box and the atoms are strained by $\pm\delta$ in each of the six components $k$ of the
strain, in Voigt order xx, yy, zz, yz, xz, xy. The shears are engineering strains, with half
of the strain on each off-diagonal entry. The constants are the central differences of the
stress $\sigma$, which is positive under tension:

$$
C_{jk} = \frac{\sigma_j(+\delta\, \mathbf e_k) - \sigma_j(-\delta\, \mathbf e_k)}{2\delta}.
$$

Here $\delta$ is `strain`, $\mathbf e_k$ is the unit strain of component $k$ alone, and
$\sigma_j(\pm\delta\, \mathbf e_k)$ is component $j$ of the stress of the strained, relaxed
crystal. Both $j$ and $k$ run over the six Voigt components.

If the crystal is under a pressure, these are the stress–strain coefficients, which are the right
ones for the moduli, the sound velocities and the stability ([more on
this](elastic-pressure.md#which-constants-these-are)). Under a stress that is not hydrostatic,
the matrix is not symmetric, and you should not use the methods of the result.

**Moduli of a polycrystal.** Let $S = C^{-1}$ be the compliances, and number the entries
$S_{jk}$ and $C_{jk}$ from 1 to 6 in Voigt order. The Voigt (V) and Reuss (R) averages are
bounds of the bulk modulus $K$ and the shear modulus $G$, and the Hill (H) average is their
mean ([Hill (1952)](../reference/references.md#hill1952)):

$$
\begin{aligned}
K_\mathrm V &= \tfrac19\left[C_{11} + C_{22} + C_{33} + 2(C_{12} + C_{13} + C_{23})\right], &
K_\mathrm R &= \left[S_{11} + S_{22} + S_{33} + 2(S_{12} + S_{13} + S_{23})\right]^{-1}, \\
G_\mathrm V &= \tfrac1{15}\left[C_{11} + C_{22} + C_{33} - (C_{12} + C_{13} + C_{23}) + 3(C_{44} + C_{55} + C_{66})\right], &
G_\mathrm R &= 15\left[4(S_{11} + S_{22} + S_{33}) - 4(S_{12} + S_{13} + S_{23}) + 3(S_{44} + S_{55} + S_{66})\right]^{-1}, \\
K_\mathrm H &= \tfrac12 (K_\mathrm V + K_\mathrm R), &
G_\mathrm H &= \tfrac12 (G_\mathrm V + G_\mathrm R).
\end{aligned}
$$

If the grains of a polycrystal have all orientations, it is isotropic. Its Young's modulus
and Poisson ratio follow from $K$ and $G$ of one of the averages:

$$
E = \frac{9KG}{3K + G}, \qquad \nu = \frac{3K - 2G}{2(3K + G)}.
$$

**Along a direction.** The Young's modulus $E$ along a unit vector $\mathbf n$ is the stress
divided by the strain when the crystal is stretched along $\mathbf n$ and is free to
contract across it. The linear compressibility $\beta$ is the relative shortening along
$\mathbf n$ per unit of hydrostatic pressure. With a sum over repeated indices,

$$
E(\mathbf n) = \left(s_{ijkl}\, n_i n_j n_k n_l\right)^{-1}, \qquad
\beta(\mathbf n) = s_{ijkk}\, n_i n_j.
$$

The compliance tensor $s_{ijkl}$ is the entry of $S$ for the Voigt components of the pairs
$ij$ and $kl$, divided by 2 for each pair that is a shear ([Nye
(1985)](../reference/references.md#nye1985)).

The shear modulus $G$ belongs to the plane normal to $\mathbf n$ and a direction $\mathbf m$
in this plane. The Poisson ratio $\nu$ is the contraction along $\mathbf m$ divided by the
stretch along $\mathbf n$:

$$
G(\mathbf n, \mathbf m) = \left(4\, s_{ijkl}\, n_i m_j n_k m_l\right)^{-1}, \qquad
\nu(\mathbf n, \mathbf m) = -\frac{s_{ijkl}\, n_i n_j m_k m_l}{s_{ijkl}\, n_i n_j n_k n_l}.
$$

**Anisotropy.** The universal anisotropy index ([Ranganathan and Ostoja-Starzewski
(2008)](../reference/references.md#ranganathan2008))

$$
A^\mathrm U = 5\,\frac{G_\mathrm V}{G_\mathrm R} + \frac{K_\mathrm V}{K_\mathrm R} - 6
$$

is zero for an isotropic crystal and positive for any other.

## Errors

`elastic_constants` raises `InvalidParameter` when

- the box is neither periodic in every direction nor that of a [sheet](sheets.md);
- `strain` is not positive;
- the calculator does not compute the properties that are needed;
- a relaxation does not converge within `max_steps`.

The methods of the result raise it when

- `average` is unknown, or is given together with directions;
- only one of two directions is given, or the two are not perpendicular or have different
  shapes;
- a direction is zero, not finite, or not of shape (3,) or (N, 3);
- the elastic constants cannot be inverted.

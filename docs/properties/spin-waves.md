# Spin waves

<p class="runs-on" markdown>**Runs on** the processor, with a [`SpinHamiltonian`](../simulation/spin-lattice.md#parameters)</p>

When one magnetic moment of a crystal turns a little, its neighbors follow, and a wave runs through the
crystal. Its quantum is the magnon. `spin_waves` computes the energies of the magnons from the
interactions between the moments, in linear spin-wave theory. It also computes what neutrons see of
them, so that you can compare a set of interactions with an experiment. The magnet may be a
ferromagnet, an antiferromagnet, a ferrimagnet, a canted structure or a spiral.

To see the spin waves at high temperature, or those of moving atoms, compute the [spin structure
factor](../analysis/spin-structure-factor.md) of a simulation instead.

The example is MnF<sub>2</sub>, an antiferromagnet whose moments point along c. Its exchange
interactions were fitted to neutron scattering by [Morano et al.
(2025)](../reference/references.md#morano2025):

```python
import numpy as np

import mdapy as mp
from mdapy.calculators import SpinHamiltonian
from mdapy.properties.magnetism import spin_waves

a, c, u = 4.874, 3.31, 0.305  # Å, and the place of fluorine in the cell
places = [[0, 0, 0], [0.5, 0.5, 0.5], [u, u, 0], [-u, -u, 0],
          [0.5 + u, 0.5 - u, 0.5], [0.5 - u, 0.5 + u, 0.5]]  # fmt: skip
moments = np.zeros((6, 3))
moments[:2, 2] = 5.0, -5.0  # μB, spin 5/2 on each manganese
crystal = mp.System(
    np.array(places) * [a, a, c],
    mp.Box(np.diag([a, a, c])),
    elements=["Mn", "Mn", "F", "F", "F", "F"],
).with_columns(magmoms=moments)

S = 5 / 2
paper = np.array([-67.7e-6, 302.2e-6, -4.4e-6])  # eV, in H = Σ J S·S, each pair once
distances = [c, np.sqrt(a**2 / 2 + c**2 / 4), a]  # Å
easy = 26.7e-6 * S**2  # eV, the easy axis along c
model = SpinHamiltonian((distances, -paper * S**2 / 2), 5.0, anisotropy=easy)

waves = spin_waves(crystal, model)
waves.energies([[0, 0, 0], [0.5, 0, 0]])  # meV: 1.28 at Γ and 6.22 at X, each twice
```

!!! warning "Most papers count each pair once"
    The `exchange` of a [`SpinHamiltonian`](../simulation/spin-lattice.md#the-energy) multiplies unit
    vectors, counts every pair twice and is positive for a ferromagnet. Most papers write the spins S
    instead, count every pair once, and often choose the other sign. For H = Σ J S·S over pairs counted
    once, pass −J S²/2, as above. A wrong factor of two doubles all energies.

Now draw what a neutron sees along a path, and the density of states beside it. The path starts at the
magnetic Bragg point (1, 0, 0), where the waves are brightest:

```python
from mdapy.visualization import plot

points = {"Γ": (0, 0, 0), "X": (0.5, 0, 0), "M": (0.5, 0.5, 0),
          "Z": (0, 0, 0.5), "R": (0.5, 0, 0.5), "A": (0.5, 0.5, 0.5)}  # fmt: skip
path = [[(name, np.add(points[name], (1, 0, 0))) for name in "ΓXMΓZRAZ"]]
bands = waves.band_structure(path)
lines = waves.scattering(bands, temperature=5, form_factors={"Mn": "Mn2+"})
spectrum = lines.spectrum(np.linspace(0, 8, 321), resolution=0.3)
dos = waves.dos(mesh=24)

with plot.style():
    fig, (left, right) = plot.figure(
        "double", 65, nrows=1, ncols=2, width_ratios=(3, 1)
    )
    plot.magnon_spectrum(spectrum, ax=left, vmax=10)
    left.plot(bands.distances, bands.energies[:, 0], "w:", lw=0.8)
    plot.phonon_dos(dos, ax=right)
    right.set(ylim=(0, 8), ylabel="energy (meV)")
    for ax, label in zip((left, right), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-waves", formats=("png",))
```

![The intensity of neutrons scattered by the spin waves of manganese fluoride along a path of its zone, and the density of states](images/spin-waves.png)

*a: Intensity of unpolarized neutrons at 5 K, with a resolution of 0.3 meV. The dotted line is the energy
of the magnons. They are brightest near the magnetic Bragg point, and the gap of 1.3 meV there comes from
the easy axis. b: Density of states.*

## A field that turns the moments

The theory expands the energy around moments at rest, so the structure must be a minimum of the energy.
When a field cants the moments, you do not know their directions beforehand. With `relax=True`,
`spin_waves` first turns them to the nearest structure at rest. The attribute `system` of the result
contains the moments that it found. Here the field is 10 T across the easy axis:

```python
across = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
in_field = SpinHamiltonian(
    (distances, -paper * S**2 / 2), 5.0, anisotropy=easy, field=10 * across
)
canted = spin_waves(crystal, in_field, relax=True)
canted.system["magmoms"][:2] @ across  # μB, 0.47 along the field
canted.energies([0, 0, 0])  # 1.27 and 1.72 meV, now two energies

near = [
    [("(0.1, 0, 0)", (0.1, 0, 0)), ("Γ", (0, 0, 0)), ("(0, 0, 0.15)", (0, 0, 0.15))]
]
powder = waves.powder(
    np.linspace(0.3, 3.5, 65),  # 1/Å
    np.linspace(0, 8, 161),
    resolution=0.3,
    temperature=5,
    form_factors={"Mn": "Mn2+"},
)
with plot.style():
    fig, (left, right) = plot.figure("double", 65, nrows=1, ncols=2)
    plot.band_structure(canted.band_structure(near), ax=left, color="C0")
    free = waves.band_structure(near)
    left.plot(free.distances, free.energies[:, 0], "k--", lw=0.8)
    left.set_ylim(0, 4)
    plot.magnon_spectrum(powder, ax=right)
    for ax, label in zip((left, right), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spin-waves-field", formats=("png",))
```

![The energies of the magnons of manganese fluoride near the zone center with and without a field, and the spectrum of a powder](images/spin-waves-field.png)

*a: Magnons near Γ without a field (dashed) and in 10 T across the easy axis (blue). The field separates the
two magnons, and one of them keeps nearly the energy that both had before. b: Spectrum of a powder without a field at 5 K.*

`relax=True` also helps when the directions come from a file with few digits. It finds the nearest
minimum and does not search for the ground state. To find the ground state, cool the magnet with [Monte
Carlo](../simulation/spin-monte-carlo.md).

## Spirals

For a spiral, pass the wave vector **q** as `spiral`. The moments of the cell at the lattice vector **R**
are then those of `system`, turned about `axis` by 2π **q** · **R**. The spiral does not need to fit
any supercell. In this chain the second neighbors oppose the first ones, so that the moments turn:

```python
J1, J2 = 3e-3, -1.9e-3  # eV
turn = np.arccos(-J1 / (4 * J2)) / (2 * np.pi)  # 0.185 of a full turn from cell to cell
chain = mp.System(np.zeros((1, 3)), mp.Box(np.diag([3.0, 20.0, 20.0])), elements=["Mn"])
chain = chain.with_columns(magmoms=np.array([[5.0, 0.0, 0.0]]))
helix = spin_waves(
    chain, SpinHamiltonian(([3.0, 6.0], [J1, J2]), 6.1), spiral=(turn, 0, 0)
)
helix.energies(
    [[0, 0, 0], [turn, 0, 0], [0.5, 0, 0]]
)  # zero at Γ and at the q of the spiral
```

`energies`, `band_structure` and `dos` use the wave vectors of the frame that turns with the moments.
`scattering` and `powder` use those of the neutron, which sees each magnon at **q** and displaced by the
wave vector of the spiral to both sides.

This works only when the turns leave the Hamiltonian unchanged. The **D** vectors, the axes of the
anisotropy and the field must then lie along `axis`. If the spiral turns by exactly half a turn from
cell to cell, the axes of the anisotropy may also lie across it. In all other cases `spin_waves` raises an
error. Make a supercell with
[`spiral_supercell`](../dft/spin-spirals.md) then, and pass it without `spiral`. It can have every term.

## Interactions from DFT

[`exchange`](../dft/exchange.md) computes the exchange of a ferromagnet with one magnetic atom in the
cell. Pass its result as `SpinHamiltonian(result, cutoff)`. The energies are those of
`Exchange.magnons`, and you can add an anisotropy, a field and a Dzyaloshinskii–Moriya interaction.

For an antiferromagnet, a ferrimagnet or another cell with several magnetic atoms use
[`pair_exchange`](../dft/pair-exchange.md). Its `system` contains the magnetic atoms with their moments:

<!-- skip-test -->
```python
from mdapy.properties.magnetism import pair_exchange

# antiferromagnet: the magnetic cell; dft: a DFT with its magmoms
result = pair_exchange(antiferromagnet, dft, mesh=3)
waves = spin_waves(result.system, SpinHamiltonian(result, 7.0))
```

[`spiralization`](../dft/dmi.md) returns one tensor for slowly varying moments and not the **D** vector
of each bond. If you place it on one shell of neighbors, the result is right for long waves, while that
for short waves depends on the shell you chose:

<!-- skip-test -->
```python
import numpy as np

from mdapy.calculators import SpinHamiltonian

# found: a Spiralization of one magnetic atom in the cell
# result: its Exchange
# bonds: (B, 3) Å, the vectors from an atom to all neighbors of one shell
d = -1e-3 * bonds @ np.linalg.inv(bonds.T @ bonds) @ found.tensor.T  # (B, 3) eV
model = SpinHamiltonian(result, 8.0, dmi=(bonds, d))
```

The `anisotropy` K is the energy per atom of the hard direction minus that of the easy direction, see
[Magnetic anisotropy](../dft/magnetic-anisotropy.md).

## Parameters

`spin_waves(system, hamiltonian, *, spiral=None, axis=(0, 0, 1), relax=False)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | System | | | the magnetic cell, with the moments in the column `magmoms` (μ<sub>B</sub>). Atoms with a zero moment take no part |
| `hamiltonian` | SpinHamiltonian | | | the energy of the moments. Every term is used except `landau`, because the sizes of the moments are fixed here |
| `spiral` | (3,) float64 | `None` | | the wave vector of a spiral, in units of the reciprocal lattice vectors |
| `axis` | (3,) float64 | `(0, 0, 1)` | | the axis about which the moments of the spiral turn, of any length |
| `relax` | bool | `False` | | turn the moments to the nearest structure at rest first |

## Results

`spin_waves` returns a `SpinWaves`. Wave vectors are in units of the reciprocal lattice vectors of the
cell, and energies in meV.

| Attribute or method | Returns |
|---|---|
| `system`, `spiral`, `axis` | the cell with the moments that were used, and the spiral |
| `energies(q)` | (Q, N) float64, ascending, one for each of the N magnetic atoms of the cell |
| `band_structure(path, *, points=51)` | a `MagnonBandStructure` with `q`, `distances`, `energies` and `labels`. The `path` is one of those of [`Phonons.band_structure`](phonons.md). `"auto"` follows the crystal and does not see the moments |
| `dos(mesh=20, *, energies=None)` | a `MagnonDOS` with `energies` and `dos`, in states per meV for each magnetic atom |
| `moments(temperatures, mesh=32)` | a `MagnonMoments`, see [below](#the-moment-at-low-temperature) |
| `scattering(q, temperature=0.0, *, form_factors=None)` | a `MagnonScattering`: each magnon as a line without width |
| `powder(lengths, energies, resolution, temperature=0.0, *, form_factors=None, directions=1000)` | a `MagnonSpectrum`, the mean over directions of **q** for each length in 1/Å |

`scattering` takes wave vectors, in any Brillouin zone, or a `MagnonBandStructure` for those of its path.
It returns these attributes:

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `energies` | (Q, L) float64 | meV | the energy that the neutron loses. It is negative for lines where the neutron takes up a magnon |
| `tensor` | (Q, L, 3, 3) complex128 | μ<sub>B</sub>² per atom | the correlation of the x, y and z components of the moments |
| `intensity` | (Q, L) float64 | μ<sub>B</sub>² per atom | what unpolarized neutrons see of it |
| `lengths` | (Q,) float64 | 1/Å | the length of **q** |
| `distances`, `labels` | | 1/Å | those of the path, or `None` |

Its method `spectrum(energies, resolution)` draws each line as a Gaussian, `resolution` being the full
width at half maximum in meV, and returns a `MagnonSpectrum` with `energies`, `intensity` (Q, E) in
μ<sub>B</sub>²/meV, `lengths`, `distances` and `labels`.

To draw the results, use `plot.band_structure`, `plot.phonon_dos` and `plot.magnon_spectrum`.

**Magnons of zero energy.** Without anisotropy and field, turning all moments together costs nothing, and
a magnon has zero energy at Γ or at the wave vector of a magnetic Bragg point. Its intensity has no limit
there, so it is NaN for this line alone, and `spectrum` and `powder` leave the line out. Take a wave
vector a little beside that point. The energy itself is zero only to about 10⁻⁷ of the highest one.

### Form factors

The magnetization of an ion has an extent, so its scattering falls with the length of **q**. With
`form_factors`, you name the ion of each magnetic element, such as `{"Mn": "Mn2+"}`. MDAPY knows 95 ions
and neutral atoms (`"Fe"`) of the 3d, 4d, 4f and 5f elements. Their coefficients are those of [Brown
(2006)](../reference/references.md#brown2006), taken from the package
[periodictable](https://github.com/python-periodictable/periodictable). For any other ion, such as
Ni3+, pass the coefficients (A, a, B, b, C, c, D) of

$$
f(s) = A e^{-a s^2} + B e^{-b s^2} + C e^{-c s^2} + D, \qquad s = \frac{q}{4\pi}.
$$

This is the form factor of a spin. The orbital moment, which matters for rare earths, is not included.

### The moment at low temperature

Magnons reduce the ordered moment, in an antiferromagnet even at 0 K. `moments` computes what is left:

```python
left = waves.moments([0, 10, 20, 30])
left.moments[:, 0]  # μB, of the first atom: 4.90, 4.89, 4.80 and 4.61
left.settled.all()  # True
```

| Attribute | Type | Meaning |
|---|---|---|
| `temperatures` | (T,) float64 | K |
| `moments` | (T, N) float64 | the mean moment of each atom along its direction, μ<sub>B</sub> |
| `errors` | (T, N) float64 | how much the moments change when they are computed from meshes half as fine, μ<sub>B</sub> |
| `settled` | (T, N) bool | whether the loss of moment has a limit on finer meshes |
| `losses` | (3, T, N) float64 | the loss on a quarter, a half and the whole of `mesh`, μ<sub>B</sub> |
| `mesh` | (3,) int64 | the wave vectors along each reciprocal lattice vector |

The loss changes slowly with the mesh. Therefore `moments` computes it on three meshes and extrapolates. In
a plane or a chain of moments without anisotropy and field, the loss grows without limit above 0 K, and
there is no long-range order. `settled` is then `False` and the moment NaN. For a single plane in a tall
box, pass a mesh such as `(64, 64, 1)`. Each number of the mesh is a multiple of 4, or 1.

## What linear theory leaves out

- **Magnons do not act on each other.** The energies are those at 0 K. In a real magnet they fall with
  temperature, and the lines broaden. Here the temperature changes only the intensities and the mean
  moments. Do not read a Curie or Néel temperature from `moments`, but use [Monte
  Carlo](../simulation/spin-monte-carlo.md).
- **There is no damping.** The width of a line in a spectrum is the `resolution` you set.
- **Two magnons at once** are not in the intensities, nor is the Bragg scattering of the ordered moments.
- The g factor is 2, as in the [dynamics of the moments](../simulation/spin-lattice.md). There is no
  dipole-dipole interaction.

## Errors

| Raised | When |
|---|---|
| `InvalidParameter` | the moments are not at rest. The message tells you the torque and the atom. A torque above 10⁻⁶ of the largest field is refused, which already happens with directions rounded to three digits. Pass `relax=True` |
| `InvalidParameter` | waves of one of the wave vectors lower the energy. The structure is then not a minimum, and the message names **q**. This is found only at the wave vectors you ask for, so compute a whole path or a mesh to test a structure |
| `InvalidParameter` | the exchange, the anisotropy or the field changes when the moments of a spiral turn |
| `InvalidParameter` | no atom has a moment, nothing acts on the moments, the calculator is not a `SpinHamiltonian`, a magnetic element has no form factor, or an option is out of range |
| `MissingProperty` | the system has no column `magmoms`, no `type` although the Hamiltonian goes by type, or no `element` although form factors are given |
| `CalculationFailed` | `relax` does not bring the moments to rest |

## Definition

With the energy of a [`SpinHamiltonian`](../simulation/spin-lattice.md#the-energy), the field on moment
*i* of the structure **v** is $\mathbf h_i = -\partial E / \partial \mathbf e_i$. For small turns of the
moments with the wave vector **k**, the energy changes with the second derivative

$$
H_{ij}(\mathbf k) = -2 \sum_{\mathbf R} J_{ij}(\mathbf R)\, e^{i \mathbf k \cdot \mathbf r_{ij}}
+ \delta_{ij} \left( \mathbf h_i \cdot \mathbf v_i - 2 K_i \mathbf n_i \mathbf n_i^T \right),
$$

where $J_{ij}$ is the 3 × 3 tensor of a bond, including its **D** vector. Each turn is written with the operators
$b$ and $b^\dagger$ that remove and add a quantum of the spin S = m/2. This makes the energy a Hermitian
matrix M(**k**) of twice the number of moments, acting on $(b_{\mathbf k}, b^\dagger_{-\mathbf k})$. The
energies of the magnons are the eigenvalues of gM, with g = diag(1, −1). For a ferromagnet with one atom in
the cell this is $4\,[J(0) - J(\mathbf q)]/m$. [Toth and Lake
(2015)](../reference/references.md#toth2015) describe the method, also for spirals.

The intensity is that of the moments $\mathbf M_{\mathbf q} = \sum_i f_i\, \mathbf m_i\, e^{-i \mathbf q \cdot \mathbf r_i}$.
A magnon that the neutron makes has the weight n + 1, and one that it takes up the weight n, where n is the
Bose factor at the temperature. Unpolarized neutrons see only the components across **q**,

$$
I = \sum_{ab} \left( \delta_{ab} - \frac{q_a q_b}{q^2} \right) \mathrm{Re}\, S^{ab}(\mathbf q, E).
$$

The cross section is 0.0727 barn/μ<sub>B</sub>² times this, times the ratio of the final to the initial wave
vector of the neutron. Neither factor is included, and nor is the Debye–Waller factor.

!!! quote "Please cite"
    [Toth and Lake (2015)](../reference/references.md#toth2015) for the method, and with form factors
    [Brown (2006)](../reference/references.md#brown2006).

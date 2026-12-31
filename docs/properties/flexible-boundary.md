# Dislocation cores with few atoms

The atoms around a dislocation are displaced far into the crystal, so a cell of a few
hundred atoms has its boundary close to the core. If the atoms at this boundary are held at
their places in the elastic field, they press on the core. `relax_dislocation` lets them
follow instead, exactly as the atoms of an infinite harmonic crystal would. The core then
needs only a small part of the atoms, so that you can relax it with [DFT](../dft/dft.md) or
another expensive calculator.

This is called a flexible boundary. The function needs the elastic constants and the [force
constants](force-constants.md) of the crystal, which are small calculations with the same
calculator:

```python
import numpy as np
from mdapy.build import DISLOCATIONS, build_crystal, dislocation_cylinder
from mdapy.calculators import EAM
from mdapy.properties.defects import relax_dislocation
from mdapy.properties.phonons import phonons

name, potential = "bcc screw", EAM.zhou(["W"])
a, elastic = 3.1648, (522.5, 204.2, 160.8)  # tungsten: Å and GPa, of this potential

# force constants of a cell with the axes of the dislocation, one period long
axes = DISLOCATIONS[name].orientation
cell = build_crystal("bcc", a, elements="W", orientation=axes)
constants = phonons(cell, potential, supercell=(4, 6, 1))

# 12 Å of free atoms around the line, and a shell of 12 Å that follows them
options = {"elements": "W", "fixed": 12.0}
elastic_field = dislocation_cylinder(name, a, elastic, 24.0, **options)
perfect = dislocation_cylinder(name, a, elastic, 24.0, **options, displaced=False)

# begin with the atoms near the line moved a little, so that the core can lose its symmetry
kick = np.random.default_rng(1).normal(0, 0.05, (len(perfect), 3))
start = elastic_field.with_columns(positions=elastic_field["positions"] + kick)

core = relax_dislocation(elastic_field, perfect, potential, constants, start=start)
len(core.system), core.steps  # 309 atoms, about 12 steps
```

`core.system` contains the relaxed atoms. The next example draws them and compares them with
a cylinder of 5400 atoms, for cells of different sizes, with the flexible and with a fixed
boundary:

```python
from mdapy.analysis import DifferentialDisplacement
from mdapy.simulation import minimize
from mdapy.visualization import plot

burgers = np.array([0, 0, -a * np.sqrt(3) / 2])
displacements = DifferentialDisplacement(perfect, burgers, cutoff=1.2 * a)


def cylinder(radius, fixed):
    # The elastic field, the perfect crystal and a start with a core of low symmetry
    model = {"radius": radius, "elements": "W", "fixed": fixed}
    field = dislocation_cylinder(name, a, elastic, **model)
    crystal = dislocation_cylinder(name, a, elastic, **model, displaced=False)
    x = crystal["positions"] - crystal.box.origin - crystal.box.matrix.sum(axis=0) / 2
    near = 0.1 * np.exp(-(x[:, 0] ** 2 + x[:, 1] ** 2) / 10)[:, None]
    move = near * np.sin(x[:, :1] + 2 * x[:, 1:2] + [0, 1, 2])
    return field, crystal, field.with_columns(positions=field["positions"] + move), x


def near_line(system, crystal, x):
    # The displacements of the atoms within 6 Å of the line, in a fixed order
    near = np.flatnonzero(np.hypot(x[:, 0], x[:, 1]) < 6)
    near = near[np.lexsort(np.round(x[near], 3).T)]
    u = (system["positions"] - crystal["positions"])[near]
    return u - u.mean(axis=0)


_, crystal, begin, x = cylinder(100.0, 12.0)
large = near_line(minimize(begin, potential, max_force=1e-4).system, crystal, x)
radii, off = [6, 8, 10, 12, 16, 20, 26], []
for radius in radii:
    field, crystal, begin, x = cylinder(radius + 12.0, 12.0)
    flexible = relax_dislocation(field, crystal, potential, constants, start=begin)
    fixed = minimize(begin, potential, max_force=1e-3)
    cores = [near_line(r.system, crystal, x) for r in (fixed, flexible)]
    off.append([np.sqrt(((u - large) ** 2).sum(axis=1).mean()) for u in cores])

with plot.style():
    fig, axs = plot.figure("double", ncols=2)
    plot.differential_displacement(displacements.compute(core.system), ax=axs[0])
    middle = perfect.box.origin + perfect.box.matrix.sum(axis=0) / 2
    axs[0].set(xlim=middle[0] + [-9, 9], ylim=middle[1] + [-7, 7])
    for line, label in zip(np.transpose(off), ("fixed", "flexible")):
        axs[1].semilogy(radii, line, "o-", label=label)
    axs[1].set(xlabel="radius of the free atoms (Å)", ylabel="error of the places (Å)")
    axs[1].legend()
    plot.save(fig, "images/flexible-boundary", formats=("png",))
```

![A screw dislocation in tungsten with a flexible boundary](images/flexible-boundary.png)

*Left: the core of the 1/2⟨111⟩ screw dislocation in tungsten, relaxed in the small cylinder
and drawn as [differential displacements](../analysis/dislocation-cores.md). Right: how far
the atoms within 6 Å of the line are from their places in the large cylinder, as a root mean
square. With the flexible boundary the error falls much faster with the size of the cell.*

## Choose the cell

`dislocation_cylinder` divides the atoms into two regions. The atoms up to `radius - fixed`
from the line are free: the calculator moves them until their forces vanish. The outer atoms,
those of the shell of thickness `fixed`, follow them.

**The free atoms.** Leave at least 10 Å between the line and the outer atoms. If the dislocation
splits, leave this distance beyond each partial. The outer atoms cannot follow a partial that
comes close to them. For the edge dislocation of nickel, whose partials are 29 Å apart in the
potential of Angelo et al., the distance came out as 25 Å with 20 Å of free atoms, 28.6 Å with
28 Å, and 29.3 Å with 40 Å; it is 29.4 Å in a large cylinder.

**The shell.** The outer end of the shell is a surface, and its forces must not reach the free
atoms. Twice the cutoff is always enough for a potential of short range. For a calculator
without a cutoff, look at `surface_force` in the result: this is the largest force of the
surface on the free atoms, measured in the perfect cylinder. It is subtracted in every step,
which removes most of its effect, so the shell can be thinner. In a cylinder of tungsten with a
shell of only 4.6 Å, this lowered the error of the atoms from 2.4e-3 to 6e-5 Å.

**With DFT in a metal.** The surface acts much deeper here. In slabs of aluminum 33 Å thick, the
forces of the undisplaced atoms were still about 0.02 eV/Å at a depth of 14 Å, so no shell of
reasonable size keeps them away, and the subtraction is essential. It is not exact: beyond 7 Å
from the surface, 1e-3 to 8e-3 eV/Å were left when the slab was sheared by 2 to 5 %. When its
inner atoms were displaced at random by 0.05 Å, 0.01 eV/Å was left, about 1 % of the forces that
the displacements made. Forces much smaller than this mean little, so use `max_force` of about
3e-3 eV/Å, and repeat the relaxation with a larger `radius` to see what changes.

The elastic constants also need a [dense k-point
mesh](../dft/convergence.md#elastic-constants-of-a-metal), and the cylinder needs one along its
line. For aluminum, 12 k-points along the period of 2.85 Å left errors of up to 15 GPa in the
elastic constants, and 20 left up to 6 GPa.

The picture shows the screw dislocation of aluminum with PBE: 218 atoms, 80 of them free,
relaxed to 3e-3 eV/Å in 10 steps. A step took about 6 minutes on one NVIDIA A100 when it
continued from the bands of the step before (`restart=True`), and 15 from free atoms. The core
became wider than in the elastic field it started from. Its two partials overlap, so the
distance between them depends on how it is measured, and it is close to that in the literature
([how it compares](../dft/verification.md#a-dislocation-core-in-aluminum)).

![The screw dislocation of aluminum with DFT](images/flexible-boundary-dft.png)

*Left: the core as differential displacements. Right: the disregistry across the glide plane
before and after the relaxation. The gray lines mark a quarter and three quarters of the Burgers
vector.*

**The force constants.** They only decide how the outer atoms follow, so they need not be very
accurate. For the screw dislocation in aluminum, a supercell so small that the elastic
constants came out wrong by 13 GPa changed the atoms by 1e-3 Å. An error of 5 % in one of the
`elastic` constants has a larger effect, 1.3e-3 to 2.5e-3 Å. The supercell needs a single
period along the line.

**The force to stop at.** A core has soft directions, so a small force can still mean a large
distance. The table shows how far the atoms were from the end when all forces were below
`max_force`, for the split screw dislocation of aluminum (potential of Mendelev et al.) and
the compact one of tungsten:

| `max_force` (eV/Å) | Al: steps | Al: root mean square / largest error (Å) | W: steps | W: root mean square / largest error (Å) |
|---|---|---|---|---|
| 1e-2 | 8 | 3.7e-2 / 9.2e-2 | 12 | 1.9e-4 / 7.1e-4 |
| 3e-3 | 14 | 9.9e-4 / 4.1e-3 | 13 | 8.9e-5 / 3.5e-4 |
| 1e-3 | 16 | 1.5e-4 / 4.0e-4 | 14 | 3.3e-5 / 1.3e-4 |
| 1e-4 | 18 | 1.0e-5 / 3.3e-5 | 16 | 4.3e-6 / 1.5e-5 |

!!! warning "Dislocations that glide easily can leave the middle"
    The outer atoms are harmonic. The small anharmonic forces that this leaves out pull at the
    dislocation, and an edge dislocation of an fcc metal is hardly held in its place by the
    lattice. In aluminum (potential of Mendelev et al.), with partials 13 Å apart, it stopped 4
    to 8 Å off the middle with 14 or 16 Å of free atoms, and within about 1 Å with 18 Å or more.
    The distance between the partials was right to 1.5 % in all these cells. So check the center
    after a relaxation, for example where the
    [disregistry](../analysis/dislocation-cores.md) reaches half of the Burgers vector. If it has
    moved by more than one row of atoms, take more free atoms: at least 12 Å beyond each partial.

On a GPU, the potentials compute in mixed precision by default, and rounding then keeps the
largest force from falling below about 1e-4 eV/Å. For a smaller `max_force` use
`precision="double"`.

## Another start

A core often has several structures, and a symmetric start can stay symmetric. To begin with
another configuration, pass it as `start` and leave `system` as `dislocation_cylinder` built
it. Only the places of the free atoms in `start` count. The outer atoms are moved with them,
so they do not depend on where the relaxation began.

Do not change the positions in `system`: the outer atoms would then keep a wrong field for the
whole relaxation. To continue an earlier relaxation, pass its `system` as `start`.

For a solute, change the elements of `system` and leave `perfect` and the force constants as
they are.

## Silicon and other crystals of several sublattices

In diamond, a strain shifts the two sublattices against each other. The elastic field does not
contain this shift, but the force constants do. Give them to `dislocation_cylinder` as well:

<!-- skip-test -->
```python
model = ("diamond 60", a, elastic, 26.0)
options = {"elements": "Si", "fixed": 10.0}
elastic_field = dislocation_cylinder(*model, **options, force_constants=constants)
perfect = dislocation_cylinder(*model, **options, displaced=False)
```

Without them `relax_dislocation` refuses such a crystal, because the core would be worse than
with a fixed boundary.

## Parameters

`relax_dislocation(system, reference, calculator, force_constants, *, start=None,
max_force=1e-3, max_steps=200, max_step=0.2, callback=None, log=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the cylinder of [`dislocation_cylinder`](../structures/build/dislocations.md), in the elastic field. The atoms whose `movable` is `True` are free, the others follow them |
| `reference` | `System` | | | the same cylinder with `displaced=False` |
| `calculator` | `Calculator` | | | computes the forces, on the processor or on a GPU |
| `force_constants` | `Phonons` or `ForceConstants` | | | the force constants of the crystal, in a cell with the axes and the period along z of the cylinder |
| `start` | `System` | `system` | | the configuration to begin with. Only the free atoms count |
| `max_force` | float64 | 1e-3 | eV/Å | the relaxation has converged when the force on every free atom is below this |
| `max_steps` | int32 | 200 | | the most steps, each with one calculation of the forces |
| `max_step` | float64 | 0.2 | Å | the largest displacement of an atom in one step |
| `callback` | callable | `None` | | called after every step as `callback(step, system, max_force)`. Returning `True` stops the relaxation |
| `log` | path or stream | `None` | | where to write the largest force of every step |

## Results

The function returns a `RelaxedDislocationResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `system` | `System` | the relaxed cylinder with all its atoms |
| `converged` | bool | whether every force on the free atoms fell below `max_force` |
| `steps` | int32 | the number of steps |
| `forces` | (N, 3) float64 | the last forces in eV/Å, without those of the surface. They are NaN for the outer atoms |
| `max_forces` | (steps + 1,) float64 | the largest force on a free atom in eV/Å, at the start and after each step |
| `surface_force` | float64 | the largest force in eV/Å of the surface on a free atom of the perfect cylinder |

There is no energy. The energy of the calculator contains the surface of the cylinder, which
changes when the outer atoms move, and the elastic energy of a dislocation in an infinite
crystal is infinite.

If the relaxation reaches `max_steps`, the function warns and returns what it has.

The crystal may have any number of atoms per cell. The Green function is computed once at the
beginning, in seconds. It needs 72 bytes of memory for each pair of a free atom and any
atom: 0.1 GB for 900 free atoms among 1500.

## Errors

`relax_dislocation` raises `InvalidParameter` when

- `system` and `reference` are not the same cylinder, or `start` has other atoms or another box;
- all atoms are free, or none;
- the cell of the force constants has other axes, another lattice constant or another period
  along z than the cylinder;
- the crystal is unstable, which means that a wave lowers its energy;
- the force constants contain long-range dipoles (`with_dielectric`);
- the sublattices of the crystal shift under a strain and `dislocation_cylinder` was not given
  the force constants;
- the Green function would need more than half of the memory of the machine.

## Definition

In a harmonic crystal, forces $\mathbf f$ on the atoms displace them by

$$\mathbf u_i = \sum_j \mathbf G_{ij}\,\mathbf f_j, \qquad \sum_j \mathbf G_{ij}\mathbf D_{jk} = \mathbf 1\,\delta_{ik},$$

where $\mathbf D$ are the force constants and $\mathbf G$ is the Green function of the
lattice. Because nothing changes along the line, all of them are sums over the periods along z.
Far away, $\mathbf G$ becomes the logarithm of elasticity.

MDAPY computes $\mathbf G$ for lattices that repeat after $N \times N$ cells, with the inverse
of the dynamical matrix at each wave vector except zero, relative to the displacement at the
force itself. The error of this is a series in $1/N^2$, so four sizes $N$ give the value of the
infinite lattice by extrapolation. No separate treatment of the elastic part is needed.

All atoms are displaced by the elastic field and by $\mathbf G$ times forces on the free
atoms. These forces are found by a quasi-Newton method (L-BFGS) whose first guess for the
inverse of the second derivatives is $\mathbf G$. A step therefore moves the free atoms and
the outer atoms together, and the number of steps hardly depends on the size of the cell.

The method in the literature ([Sinclair et al. 1978](../reference/references.md#sinclair1978),
[Trinkle 2008](../reference/references.md#trinkle2008), [Tan and Trinkle
2016](../reference/references.md#tan2016)) has three regions. It relaxes the innermost atoms
with fixed surroundings, then removes the forces on the atoms around them with $\mathbf G$, and
repeats this. Both ways end at the same core: for screw dislocations in iron and tungsten they
agreed to 2e-6 Å.


# HNEMD conductivity

<p class="runs-on" markdown>**Runs on** the processor · the [GPU](../simulation/gpu.md) with a potential there, EAM, a pair potential, NEP, MIRAP of at most one message layer, Stillinger–Weber or Tersoff · not in LAMMPS</p>

!!! note "With a LAMMPS potential"
    HNEMD runs only in MDAPY's own dynamics, and `hnemd` refuses a LAMMPS calculator, also
    with `engine="mdapy"`. The method needs the centroid stress of each atom, which this
    calculator does not pass on. Use MDAPY's own calculator for the same potential, such as
    `EAM` for an EAM file or `NEP` for a NEP model.

`hnemd` computes the thermal conductivity by homogeneous nonequilibrium molecular dynamics
([Fan et al. (2019)](../reference/references.md#fan2019)). A small driving field pushes the
atoms so that heat flows along it, while a thermostat keeps the temperature constant. The
conductivity is the mean heat flux divided by the field and the temperature.

You average the heat flux directly here, and need no integral of its fluctuations as in the
[Green–Kubo](green-kubo.md) method. There are also no hot and cold regions as in
[NEMD](nemd.md), so there is no distance between them that limits the phonons.

The example is solid argon at 40 K with the
[Lennard-Jones](../simulation/potentials/pair-potentials.md) potential and the field along
x:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import LennardJones
from mdapy.properties.transport import hnemd

argon = LennardJones({"Ar": (0.0104, 3.405)}, 8.5, shift=True)
crystal = build_crystal("fcc", 5.28, elements="Ar", repeat=4)  # 256 atoms

result = hnemd(
    crystal,
    argon,
    40.0,
    field=(2e-3, 0.0, 0.0),  # 1/Å
    timestep=0.004,
    equilibration=5000,
    production=100000,
)
result  # HNEMD(0.596 ± 0.089 W/(m K) along the field at 39.9303 K)
result.kappa  # the conductivity tensor times the direction of the field, W/(m K)
```

The 105 000 steps take about two minutes. Plot the mean of the flux up to each time to see
whether it has settled:

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(result.times, result.running[:, 0], label="along the field, x")
    ax.plot(result.times, result.running[:, 1], label="y")
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set(xlabel="Time (ps)", ylabel="κ (W/(m K))", ylim=(-0.5, 1.5))
    ax.legend()
    plot.save(fig, "images/hnemd", formats=("png",))
```

![The running HNEMD conductivity of solid argon](images/hnemd.png)

*Thermal conductivity of solid argon at 40 K from the mean heat flux up to each time, along
the field (x) and across it (y). Along the field it settles, and across it goes to zero. One
run of 400 ps with 256 atoms.*

## Parameters

`hnemd(system, potential, temperature, *, field, timestep=0.001, equilibration=10000, production=1000000, every=10, blocks=5, thermostat_damping=None, seed=1, convective=False, progress=None, cancel=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the atoms, with an `element` column, in a box periodic in every direction. The box is not changed, so it must have the size that belongs to the temperature |
| `potential` | `Calculator` | | | [EAM](../simulation/potentials/eam.md), a [pair potential](../simulation/potentials/pair-potentials.md), [NEP](../simulation/potentials/nep.md), [MIRAP](../simulation/potentials/mirap.md) with at most one message layer (not MIRAP-X), [Stillinger–Weber](../simulation/potentials/stillinger-weber.md) or [Tersoff](../simulation/potentials/tersoff.md), on the processor or the [GPU](../simulation/gpu.md) |
| `temperature` | float64 | | K | the temperature that the thermostat keeps |
| `field` | (3,) float64 | | 1/Å | the driving field, see [below](#choosing-the-field) |
| `timestep` | float64 | 0.001 | ps | the time step |
| `equilibration` | int32 | 10000 | | the number of steps at the temperature before the field is switched on |
| `production` | int32 | 1000000 | | the number of steps with the field, over which the heat flux is averaged |
| `every` | int32 | 10 | | the heat flux is recorded every so many steps |
| `blocks` | int32 | 5 | | into how many parts the run is divided to estimate the error, at least 2 |
| `thermostat_damping` | float64 | 100 time steps | ps | the damping time of the Nosé–Hoover thermostat |
| `seed` | int32 | 1 | | the seed of the starting velocities |
| `convective` | bool | `False` | | whether to include the energy that the moving atoms carry with them, see [below](#liquids-and-hot-solids) |
| `progress` | callable | `None` | | called as `progress(done, total)` with the steps run |
| `cancel` | `CancelToken` | `None` | | stops the calculation, which raises `Cancelled` |

### Choosing the field

The heat flux grows with the field and its noise does not, so a larger field gives a smaller
error. If the field is too large, the flux is no longer proportional to it, and the
conductivity is wrong. Check that half the field gives the same conductivity.

For argon at 40 K, four runs of 400 ps with 2e-3 1/Å gave 0.67 ± 0.08 W/(m K), in agreement
with 0.56 ± 0.08 W/(m K) from Green–Kubo with the same flux. With 4e-3 and 8e-3 1/Å the
values rose to 0.74 and 0.89 W/(m K), so these fields are too large. For crystals that
conduct well, such as silicon or graphene, use fields of 1e-5 to 1e-4 1/Å.

### Liquids and hot solids

Heat flows in two ways: the atoms do work on each other, and they carry their own energy
when they move. By default `hnemd` includes only the first part, as GPUMD does. In solids
the second part is small. For argon at 40 K, leaving it out makes the Green–Kubo
conductivity about 8 % smaller.

In liquids it matters. Set `convective=True` to include it. For liquid argon at 87 K with
2048 atoms:

| Method | κ of the whole flux (W/(m K)) | Without the energy that the atoms carry (W/(m K)) |
|---|---|---|
| HNEMD | 0.132 ± 0.001 | 0.107 ± 0.001 |
| Green–Kubo, four runs of 5 ns | 0.130 ± 0.004 | 0.104 ± 0.003 |
| Green–Kubo with `compute heat/flux` of LAMMPS | 0.134 ± 0.005 | |

HNEMD gave the same value for fields of 0.006, 0.015 and 0.029 1/Å. For liquid silicon with
the Stillinger–Weber potential at 2000 K, HNEMD gave 1.13 W/(m K) for the whole flux and
1.07 W/(m K) without the energy that the atoms carry. Green–Kubo gave 1.13 ± 0.05 and
1.09 ± 0.05 W/(m K).

`convective=True` works only if all atoms have the same element and mass. In a mixture, the
field would drive the elements against each other, because their atoms have different
energies.

## Results

`hnemd` returns an `HNEMD`. All arrays are read-only.

| Attribute | Type | Unit | Meaning |
|---|---|---|---|
| `temperature` | float64 | K | the mean temperature of the run with the field |
| `volume` | float64 | Å³ | the volume |
| `field` | (3,) float64 | 1/Å | the field |
| `times` | (S,) float64 | ps | the time of each record, counted from when the field is switched on |
| `running` | (S, 3) float64 | W/(m K) | the conductivity from the mean flux up to each time |
| `kappa` | (3,) float64 | W/(m K) | the conductivity from the whole run: the conductivity tensor times the unit vector along the field |
| `errors` | (3,) float64 | W/(m K) | the standard errors of `kappa`, from the blocks |
| `flux` | (S, 3) float64 | eV Å/ps | the recorded heat flux times the volume, with the energy that the atoms carry only if `convective` is set |
| `along` | float64 | W/(m K) | the conductivity along the field |

## Errors

`hnemd` raises `InvalidParameter` when

- the box is not periodic in every direction;
- the temperature or a number of steps is not positive;
- `field` is not three finite numbers, or is zero;
- `blocks` is below 2, or there are fewer records than blocks;
- the virials of the potential do not give the heat flux, as with ADP and MEAM, or the
  potential is a LAMMPS calculator;
- `convective` is used with several elements or masses.

It also raises the errors of [`MolecularDynamics`](../simulation/running.md), and
`Cancelled` when it is cancelled.

## Definition

The field $\mathbf F_e$ adds the force $\mathsf W_i^\mathsf T \mathbf F_e$ to each atom $i$,
where $\mathsf W_i$ is the virial of the atom that gives the [heat
flux](green-kubo.md#the-heat-flux). The mean of these forces is subtracted, so that the
total momentum does not change. The field does the work $\mathbf F_e \cdot \mathbf J$ on the
atoms per time, with $\mathbf J = \sum_i \mathsf W_i \mathbf v_i$ and the velocities
$\mathbf v_i$, and the thermostat removes this heat. For small fields,

$$
\kappa_{\mu\nu} F_{e,\nu} = \frac{\langle J_\mu \rangle}{T V},
$$

where $T$ is the temperature, $V$ the volume and $\langle \cdot \rangle$ the mean over the
run with the field.

With `convective`, each atom also feels the force $(E_i - \bar E)\,\mathbf F_e$, where $E_i$
is its potential and kinetic energy and $\bar E$ the mean over all atoms ([Evans
(1982)](../reference/references.md#evans1982)). The flux is then the whole flux
$\mathbf J = \sum_i E_i \mathbf v_i + \sum_i \mathsf W_i \mathbf v_i$, and the same relation
gives the conductivity. The kinetic energy is computed from the velocity at the end of the
time step.

!!! quote "Please cite"
    [Fan et al. (2019)](../reference/references.md#fan2019) for the method.

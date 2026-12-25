# 8. A crystal under load

In lesson 6 the crystal was at rest, and in lesson 7 you heated a particle. Most
simulations of materials put a load on them: they stretch, compress, shear, indent or
shock a crystal, and look at what breaks first. In this lesson you stretch copper until it
yields, and then find the defects behind it. The simulation takes half a minute on a
laptop.

## Pull it

The simulation is a tensile test:

1. `orientation` turns the crystal, so that its [111] direction is along x.
2. The crystal settles at 300 K without stress.
3. `Deform` stretches the box along x by 2 % of its length every ps. Meanwhile the
   barostat keeps y and z free of stress, like the sides of a bar in a real test.

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

potential = EAM.zhou(["Cu"])
crystal = build_crystal(
    "fcc",
    3.615,
    elements="Cu",
    orientation=[[1, 1, 1], [-1, 1, 0], [-1, -1, 2]],
    repeat=(5, 12, 7),
)  # 2520 atoms, 31 Å a side
rate = 0.02  # 1/ps
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    md.run(
        3000,
        ensemble="npt",
        temperature=300,
        pressure=0.0,
        barostat="aniso",
        controls=[Deform(xx=rate)],
        thermo=50,
        save_every=250,
    )
    thermo, frames = md.thermo, md.frames
pulled = thermo.filter(thermo["step"] >= 2500)
strain = rate * (pulled["time"].to_numpy() - pulled["time"][0])
stress = np.stack(pulled["stress"].to_numpy())[:, 0]  # xx, GPa
print(
    f"largest stress {stress.max():.1f} GPa at a strain of {strain[stress.argmax()]:.3f}"
)
```

```text
largest stress 8.3 GPa at a strain of 0.084
```

The stretching rate of 2 % per ps is 2 × 10¹⁰ per second, some thirteen orders of
magnitude faster than in a laboratory, because molecular dynamics usually
reaches only nanoseconds. The stress is also far higher than a real crystal can bear. A real crystal has
defects, and they give way first.

## The curve

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(strain * 100, stress)
    ax.set_xlabel("Strain (%)")
    ax.set_ylabel("Stress xx (GPa)")
    plot.save(fig, "images/tension", formats=("png",))
```

![Stress against strain of copper stretched along x](images/tension.png)

*The stress along x against the strain. The curve becomes flatter as the crystal softens.
At a strain of 8.4 % the crystal yields, and the stress falls from 8.3 to under 3 GPa
within 2 % more strain.*

At the start the slope of the curve is about 130 GPa. The elastic constants of [lesson
6](property.md) give 191 GPa along [111], but they hold at 0 K and for small strains. This
crystal is at 300 K, and it softens as it stretches.

## What gave way

When a crystal yields, dislocations glide through it. In fcc copper a
dislocation is split into two partial dislocations. The first leaves a stacking fault
behind, where the atoms have the hcp structure, and the second removes it again. In this
crystal many faults remain, and common neighbor analysis finds their atoms:

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

before, after = frames[0], frames[-1]
for name, frame in (("before", before), ("after", after)):
    counts = CommonNeighborAnalysis().compute(frame).counts()
    print(name, {k: v for k, v in counts.items() if v})

structure = CommonNeighborAnalysis().compute(after)
render(
    after,
    "images/tension-faults.png",
    atoms=structure.structure != structure.names.index("fcc"),
    color=structure,
    width=600,
    height=600,
    legend=True,
)
```

```text
before {'fcc': 2520}
after {'other': 725, 'fcc': 952, 'hcp': 802, 'bcc': 41}
```

![The atoms of copper that are not fcc after it yields](images/tension-faults.png)

*The atoms that are not fcc at the end of the run. The planes of hcp atoms are stacking
faults. They lie on {111} planes at an angle to the pulling direction. Most of the other atoms
belong to no crystal structure. They are the cores of the partial dislocations at the
edges of the faults, and the disorder where faults cross.*

## Try it

1. Pull at 1 % per ps, with 6000 steps to reach the same strain. Does the crystal yield at
   a smaller stress?
2. Find the dislocations in the last frame with
   [`DislocationAnalysis`](../../analysis/dislocations.md).
3. Pull the crystal at 10 K, with `md.velocities(20, seed=1)` and `temperature=10` in both
   runs. Does it bear more stress? Is the slope at the start nearer to the 191 GPa of
   lesson 6?

??? note "An answer"

    1. Yes, a little. Runs with three seeds each give 7.7 to 7.9 GPa at 1 % per ps, and
       8.3 to 8.5 GPa at 2 %. With more time, the thermal motion of the atoms starts the
       first dislocation at a lower stress. One run at each rate is not enough to see
       this, because the seeds alone change the result by 0.2 GPa.
    2. Shockley partials, 1/6⟨112⟩, are at the edges of the faults. Stair-rod
       dislocations, 1/6⟨110⟩ and a few 1/6⟨310⟩, are where two faults on different
       {111} planes meet:

        ```python
        from mdapy.analysis import DislocationAnalysis

        dislocations = DislocationAnalysis("fcc").compute(after)
        print({k: round(v) for k, v in dislocations.lengths().items() if v})  # Å
        ```

        ```text
        {'1/6<112>': 311, '1/6<110>': 209, '1/6<310>': 18}
        ```

    3. It bears 11.8 GPa and yields at a strain of about 10 %. The slope at the start is
       about 160 GPa. It does not reach 191 GPa, because the crystal softens as it stretches.

## Where next

You now know the main ideas of MDAPY, and the [cheat sheet](cheat-sheet.md) sums them up.
Each part of this documentation begins with an overview:

- [Structures](../../structures/index.md): systems, files, building structures, and
  exchange with other programs.
- [DFT](../../dft/index.md): calculations from the electrons, on a GPU.
- [MLIP](../../mlip/index.md): training sets and the models trained on them.
- [Simulation](../../simulation/index.md): minimization, molecular dynamics and energy
  barriers.
- [Properties](../../properties/index.md): elastic constants, phonons, heat and free
  energies.
- [Analysis](../../analysis/index.md): which analysis answers which question.

The [examples](../../examples/index.md) are complete studies, worked through step by step.

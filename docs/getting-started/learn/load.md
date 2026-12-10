# 8. A crystal under load

Lesson 6 held a crystal at rest, lesson 7 heated a particle. Simulations of materials
more often load it: stretch, compress, shear, indent or shock it, and look at what gives
way. This lesson stretches copper until it yields, then finds the defects that let it;
half a minute on a laptop.

## Pull it

`orientation` turns the crystal so that x runs along its [111] direction. The crystal
settles at 300 K with no stress. Then `Deform` stretches the box along x by 2 % of its
length every ps, while the barostat keeps y and z free of stress, as the sides of a bar
in a tensile test:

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

A rate of 2 % per ps, 2 × 10¹⁰ per second, is some thirteen orders of magnitude faster
than a tensile test in a laboratory: molecular dynamics reaches nanoseconds at most.
And a perfect crystal holds far more stress than a real one, whose defects give way
first.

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

*The stress rises with the strain, more slowly as the crystal softens, until at 8.4 %
it falls from 8.3 to under 3 GPa within 2 % more: the crystal yields.*

The first slope, about 130 GPa, is below the 191 GPa that the elastic constants of
[lesson 6](property.md) give along [111]. Those hold at 0 K and for small strains; this
crystal is at 300 K, and it softens as it stretches.

## What gave way

Common neighbor analysis tells the atoms still in an fcc crystal from those in an hcp
stacking, the planes a partial dislocation leaves behind as it glides:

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

*With the fcc atoms hidden: planes of hcp atoms, stacking faults, cross the crystal on
{111} planes inclined to the pull, edged by atoms that fit no crystal: the cores of the
partial dislocations that left the faults behind, and the disorder where faults cross.*

## Try it

1. Pull at 1 % per ps, with 6000 steps to reach the same strain. Does the crystal
   yield at a smaller stress?
2. Find the dislocations themselves with
   [`DislocationAnalysis`](../../analysis/dislocations.md) on the last frame.
3. Pull the crystal at 10 K: `md.velocities(20, seed=1)` and `temperature=10` in both
   runs. Does it hold more? Is its first slope nearer the 191 GPa of lesson 6?

??? note "An answer"

    1. Yes, a little: over three seeds each, 7.7 to 7.9 GPa at 1 % per ps against 8.3
       to 8.5 GPa at 2 %. Given more time, the thermal motion of the atoms starts the
       first dislocation at a lower stress. One run of each would not tell, as the seeds
       alone differ by 0.2 GPa.
    2. Shockley partials, 1/6⟨112⟩, edge the faults; stair-rod dislocations, 1/6⟨110⟩
       and a few 1/6⟨310⟩, lie where two faults on different {111} planes meet:

        ```python
        from mdapy.analysis import DislocationAnalysis

        dislocations = DislocationAnalysis("fcc").compute(after)
        print({k: round(v) for k, v in dislocations.lengths().items() if v})  # Å
        ```

        ```text
        {'1/6<112>': 311, '1/6<110>': 209, '1/6<310>': 18}
        ```

    3. It holds 11.8 GPa, until about 10 % strain, and its first slope is 159 GPa. The
       rest of the way to 191 GPa is the softening as it stretches.

## Where next

You have now seen the shape of MDAPY. The [cheat sheet](cheat-sheet.md) sums it up.
Each tab of this site is a part of the book, and each part opens with a page that maps
it:

- [Structures](../../structures/index.md): systems, files, builders and other programs.
- [Simulation](../../simulation/index.md): minimization, molecular dynamics and paths.
- [DFT](../../dft/index.md): the electrons, on a GPU.
- [Properties](../../properties/index.md): elastic constants, phonons, heat and
  free energies.
- [Analysis](../../analysis/index.md): which analysis answers which question.
- [MLIP](../../mlip/index.md): training sets and the models trained on them.

The [examples](../../examples/index.md) work through whole studies.

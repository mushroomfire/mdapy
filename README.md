<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/mdapy-logo-dark.png">
    <img alt="MDAPY" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/mdapy-logo.png" width="420">
  </picture>
</p>

<p align="center">
  <b>An all-in-one Python toolkit for atomistic simulation.</b>
</p>

<p align="center">
  English ·
  <a href="https://github.com/mushroomfire/mdapy/blob/master/README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/mushroomfire/mdapy/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/mushroomfire/mdapy/actions/workflows/tests.yml/badge.svg?branch=master"></a>
  <a href="https://codecov.io/gh/mushroomfire/mdapy"><img alt="Coverage" src="https://codecov.io/gh/mushroomfire/mdapy/branch/master/graph/badge.svg"></a>
  <a href="https://pypi.org/project/mdapy/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/mdapy"></a>
  <a href="https://pypi.org/project/mdapy/"><img alt="PyPI downloads" src="https://img.shields.io/pypi/dm/mdapy"></a>
  <img alt="Python 3.11 or newer" src="https://img.shields.io/badge/python-3.11%2B-3776AB">
  <img alt="Linux, macOS, Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-555555">
  <a href="https://github.com/mushroomfire/mdapy/blob/master/LICENSE"><img alt="License: MPL-2.0" src="https://img.shields.io/badge/license-MPL--2.0-555555"></a>
  <a href="https://doi.org/10.1016/j.cpc.2023.108764"><img alt="Paper: Comput. Phys. Commun. 290, 108764" src="https://img.shields.io/badge/paper-CPC%202023-555555"></a>
</p>

<p align="center">
  <a href="https://mushroomfire.github.io/mdapy/">Documentation</a> ·
  <a href="https://mushroomfire.github.io/mdapy/getting-started/quick-tour/">Quick tour</a> ·
  <a href="https://mushroomfire.github.io/mdapy/getting-started/learn/table/">Lessons</a> ·
  <a href="https://mushroomfire.github.io/mdapy/examples/">Examples</a> ·
  <a href="#-install">Install</a> ·
  <a href="#-citing-mdapy">Cite</a>
</p>

MDAPY is a Python package for **atomistic simulation**: you can build a structure,
simulate it, analyze the result and draw it in one script. It has its own **plane-wave
density functional theory (DFT)**, its own **molecular dynamics (MD) engine**, and native
support for the **machine-learned potential (MLIP)
[MIRAP](https://mushroomfire.github.io/mdapy/simulation/potentials/mirap/)**, from the
training set to the simulation. Calculations are accelerated on **GPUs and multi-core
CPUs**. MDAPY requires only NumPy, polars, matplotlib, spglib and seekpath.

<table>
<tr>
<td align="center" width="25%"><a href="https://mushroomfire.github.io/mdapy/examples/shock/"><img alt="Shock and spall" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/shock.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/shock/"><b>Shock and spall</b></a></td>
<td align="center" width="25%"><a href="https://mushroomfire.github.io/mdapy/dft/unfolding/"><img alt="Bands from the DFT" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/unfolded.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/dft/unfolding/"><b>Bands from the DFT</b></a></td>
<td align="center" width="25%"><a href="https://mushroomfire.github.io/mdapy/examples/crconi/"><img alt="MIRAP against DFT" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/crconi.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/crconi/"><b>MIRAP against DFT</b></a></td>
<td align="center" width="25%"><a href="https://mushroomfire.github.io/mdapy/analysis/dislocations/"><img alt="Dislocations" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/dislocations.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/dislocations/"><b>Dislocations</b></a></td>
</tr>
</table>

> **MDAPY 2.0 is a complete rewrite and is not compatible with MDAPY 1.x.**
> [From MDAPY 1.x](https://mushroomfire.github.io/mdapy/getting-started/from-1x/) gives the
> 2.0 way of each common call; the code of 1.x stays on the branch
> [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x).

## 💡 Why MDAPY

- **All in one.** From the first structure through the simulation and the analysis to the
  last picture, with one `System` and one calculator interface.
- **Its own molecular dynamics and DFT.** Both are written in MDAPY, not wrapped from
  other programs: molecular dynamics runs on the processor, on NVIDIA and AMD GPUs and
  over many processes, and the plane-wave DFT runs whole on NVIDIA and AMD GPUs, with
  magnetism, spin–orbit coupling and hybrid functionals.
- **Machine-learned potentials from end to end.** MIRAP is native: MDAPY trains a model on
  the GPU, without PyTorch, runs it in its own molecular dynamics on processors and GPUs,
  and makes, labels and checks the training sets.
- **Rich.** More than 50 analyses; defect energies, elastic constants, phonons, thermal
  conductivity, free energies, melting points and phase diagrams; potentials from EAM to
  MIRAP. Each is one call, and nearly every property runs with any calculator.
- **Light.** It requires only NumPy, polars, matplotlib, spglib and seekpath, and carries
  no third-party code.
- **Robust.** Tests cover more than 99 % of the code that runs without a GPU, compare each
  feature with analytic results and mature software, and run on Linux, macOS and Windows.
- **Fast.** The heavy parts run in C++ on a parallel engine of its own, and molecular
  dynamics and the DFT run whole on the GPU
  ([benchmarks](https://mushroomfire.github.io/mdapy/performance/)).
- **Interoperable.** Systems go to and from [ASE](https://wiki.fysik.dtu.dk/ase/),
  [OVITO](https://www.ovito.org), [pymatgen](https://pymatgen.org) and
  [freud](https://freud.readthedocs.io); any ASE calculator or
  [LAMMPS](https://www.lammps.org) interaction is a calculator.
- **Predictable and stable.** Names say what the code does, a `System` never changes in
  place, and one unit system runs through everything. A script written for one 2.x release
  keeps working in the later ones; at most an import has to change, after a warning
  ([Compatibility](https://mushroomfire.github.io/mdapy/about/compatibility/)).

## 🧭 How it fits together

A simulation takes a `System` and a calculator of its energies and forces, a potential or
the DFT; properties and analyses come out of it. MLIP joins the two kinds of calculator:
the DFT labels training sets, and a potential trained on them, a MIRAP model above all,
comes back as a calculator.

<table>
<tr><th>Step</th><th>Part</th><th align="left">What is in it</th></tr>
<tr><td><b>Build</b></td><td>💎&nbsp;<a href="https://mushroomfire.github.io/mdapy/structures/"><b>Structures</b></a></td><td>Crystals, alloys, special quasirandom structures, defects, dislocations and polycrystals; eight file formats; systems shared with ASE, OVITO, pymatgen and freud</td></tr>
<tr><td rowspan="3"><b>Energies and forces</b></td><td>⚙️&nbsp;<a href="https://mushroomfire.github.io/mdapy/simulation/potentials/calculators/"><b>Potentials</b></a></td><td>The machine-learned MIRAP and NEP; EAM, MEAM, ADP, Tersoff, Stillinger–Weber, pair potentials, DFT-D3; LAMMPS, <a href="https://www.vasp.at">VASP</a> and ASE calculators</td></tr>
<tr><td>⚛️&nbsp;<a href="https://mushroomfire.github.io/mdapy/dft/"><b>DFT</b></a></td><td>Plane waves on NVIDIA and AMD GPUs: norm-conserving, ultrasoft and PAW pseudopotentials, collinear and noncollinear magnetism, spin–orbit coupling, DFT+U, r²SCAN and HSE06; bands, densities of states, charges, work functions, magnetic anisotropy and phonons</td></tr>
<tr><td>🧠&nbsp;<a href="https://mushroomfire.github.io/mdapy/mlip/"><b>MLIP</b></a></td><td>MIRAP trained on your own data on an NVIDIA or AMD GPU, or a universal model; training sets: structures made, labelled by the DFT, checked and chosen; active learning; the errors, the uncertainty and the validation of a model</td></tr>
<tr><td><b>Simulate</b></td><td>🚀&nbsp;<a href="https://mushroomfire.github.io/mdapy/simulation/"><b>Simulation</b></a></td><td>Energy minimization; its own molecular dynamics on the processor, on NVIDIA and AMD GPUs and over many processes; deformation, indentation, shock, radiation damage and path integrals; minimum energy paths</td></tr>
<tr><td rowspan="2"><b>Results</b></td><td>📐&nbsp;<a href="https://mushroomfire.github.io/mdapy/properties/"><b>Properties</b></a></td><td>Defect energies, elastic constants, phonons, thermal conductivity, free energies, melting points and phase diagrams, nearly all with any calculator</td></tr>
<tr><td>🔬&nbsp;<a href="https://mushroomfire.github.io/mdapy/analysis/"><b>Analysis</b></a></td><td>More than 50 analyses of structure, local order, scattering, defects and dynamics, of any file too; ray-traced pictures on the processor or the GPU, movies and plots</td></tr>
</table>

## 🚀 Molecular dynamics

MDAPY runs molecular dynamics with its own engine, on the processor, entirely on an NVIDIA
or AMD GPU, or over many processes with MPI. With a LAMMPS potential, most of the same
calls can also run in LAMMPS. The engine is made
for materials and machine-learned potentials, and its features serve mechanical and
thermal simulations: NVE, NVT, NPT and NPH ensembles, groups of atoms held, moved or
pushed, deformation, indentation and shock, thermal conductivity by Green–Kubo, HNEMD and
NEMD, free energies and melting points. Molecular force fields, with bonds and angles, are
not its aim.

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import Deform

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
copper = EAM.zhou(["Cu"])  # EAM.zhou(["Cu"], device="cuda") runs on the GPU
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0)
    md.run(2500, ensemble="nvt", temperature=300, controls=[Deform(xx=0.02)])
    stress = md.thermo["stress"]  # the stress as copper is stretched along x
```

## 🧠 Machine-learned potentials

[MIRAP](https://mushroomfire.github.io/mdapy/simulation/potentials/mirap/) is MDAPY's main
machine-learned potential, and MDAPY supports it natively, from the training to the
simulation, without PyTorch and without another program:

- **Training.** [`train_mirap`](https://mushroomfire.github.io/mdapy/mlip/training/)
  trains a model on your own frames, entirely on an NVIDIA or AMD GPU, with the
  recipe of [mirap](https://github.com/mushroomfire/mirap)
  ([times](https://mushroomfire.github.io/mdapy/performance/mirap-training/)).
- **Molecular dynamics.** A model runs on the processor or the GPU, on [several
  GPUs](https://mushroomfire.github.io/mdapy/simulation/processes/) too (a MIRAP-X model on
  GPUs only), and computes [properties](https://mushroomfire.github.io/mdapy/properties/).
  Models of the sizes S, M and L also run the [Monte Carlo of
  swaps](https://mushroomfire.github.io/mdapy/simulation/swap-monte-carlo/) that orders an
  alloy, and magnetic models the [spin-lattice
  dynamics](https://mushroomfire.github.io/mdapy/simulation/spin-lattice/) of a magnet.
- **Around them.** The [MLIP](https://mushroomfire.github.io/mdapy/mlip/) part makes,
  labels and chooses the training sets, runs the whole loop by itself ([active
  learning](https://mushroomfire.github.io/mdapy/mlip/active-learning/)) and checks a
  model against its reference
  ([validation](https://mushroomfire.github.io/mdapy/mlip/validation/)).

Universal models of 89 elements, H to Bi and Ac to Pu, in five sizes from the fastest to
the most accurate, are [ready to use](https://github.com/mushroomfire/MIRAP_models).

```python
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.mlip import train_mirap
from mdapy.simulation import MolecularDynamics

# frames.xyz: your structures with their energies, forces and virials
training = train_mirap("alloy", "frames.xyz", valid=0.1, preset="M")
print(training.errors["valid"])  # the errors on the frames held out

mirap = MIRAP(training.model, device="cuda")
crystal = build_crystal("fcc", 3.6, elements="Ni", repeat=(20, 20, 20))
with MolecularDynamics(crystal, mirap, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0)
    volume = md.thermo["volume"]  # the volume of the crystal at 300 K
```

## ⚛️ Density functional theory

MDAPY's plane-wave DFT runs on a GPU and is a calculator like any other: it labels training
sets, relaxes cells, runs molecular dynamics and computes phonons, and its self-consistent
field gives the electronic structure. Where
[Quantum ESPRESSO](https://www.quantum-espresso.org) computes the same thing, the results
agree on the same input; the other features are checked in other ways ([Verification](https://mushroomfire.github.io/mdapy/dft/verification/)).

```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.electronic import electronic_structure
from mdapy.properties.phonons import primitive_cell

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))
dft = DFT(500.0, kspacing=0.2, smearing="fixed")  # eV, 1/Å
result = dft.compute(silicon, ("energy", "forces", "virial"))
structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # states per eV, 14 × 14 × 14 wave vectors
```

## 🔬 Analysis of any file

The analyses take a `System` from MDAPY's own simulations or from the files of LAMMPS,
VASP, GPUMD and others, and the ray tracer draws it.

```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read
from mdapy.visualization import render

system = read("frame.lammpstrj")  # a LAMMPS dump; also POSCAR, extended XYZ and others
structures = CommonNeighborAnalysis().compute(system)
structures.counts()  # atoms of each structure: other, fcc, hcp, bcc and ico
render(system, "frame.png", color=structures, legend=True)
```

## 🎨 Gallery

<details>
<summary>A movie and 21 more pictures, each linked to its page with the whole code</summary>

<p align="center">
  <a href="https://mushroomfire.github.io/mdapy/examples/movie/"><img alt="A movie that flies through a copper polycrystal" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/examples/images/movie.webp" width="480"></a><br>
  <a href="https://mushroomfire.github.io/mdapy/examples/movie/"><b>Fly through a crystal</b></a>
</p>

<table>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/structures/build/polycrystals/"><img alt="Polycrystals" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/polycrystal.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/structures/build/polycrystals/"><b>Polycrystals</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/examples/gradient-polycrystals/"><img alt="Gradient grains" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/gradient.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/gradient-polycrystals/"><b>Gradient grains</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/examples/graphene-polycrystal/"><img alt="Graphene grains" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/graphene.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/graphene-polycrystal/"><b>Graphene grains</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/examples/molecular-polycrystal/"><img alt="Ice polycrystal" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/ice.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/molecular-polycrystal/"><b>Ice polycrystal</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/structures/build/sqs/"><img alt="Quasirandom alloys" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/sqs.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/structures/build/sqs/"><b>Quasirandom alloys</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/dft/verification/"><img alt="DFT against all-electron codes" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/dft-verification.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/dft/verification/"><b>DFT against all-electron codes</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/dft/fields/"><img alt="Electron localization" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/elf.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/dft/fields/"><b>Electron localization</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/examples/gamma-surface/"><img alt="Gamma surfaces" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/gamma-surface.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/gamma-surface/"><b>Gamma surfaces</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/properties/phase-diagram/"><img alt="Phase diagrams" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/phase-diagram.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/properties/phase-diagram/"><b>Phase diagrams</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/examples/high-throughput/"><img alt="High throughput" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/high-throughput.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/high-throughput/"><b>High throughput</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/mlip/uncertainty/"><img alt="Model uncertainty" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/uncertainty.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/mlip/uncertainty/"><b>Model uncertainty</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/ptm/"><img alt="Structure types" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/icosahedron.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/ptm/"><b>Structure types</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/voronoi/"><img alt="Voronoi cells" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/voronoi.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/voronoi/"><b>Voronoi cells</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/space-group/"><img alt="Point groups" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/point-group.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/space-group/"><b>Point groups</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/atomic-strain/"><img alt="Atomic strain" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/strain.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/atomic-strain/"><b>Atomic strain</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/rings/"><img alt="Rings" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/rings.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/rings/"><b>Rings</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/clusters/"><img alt="Clusters" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/clusters.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/clusters/"><b>Clusters</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/chill-plus/"><img alt="Ice and water" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/ice-structure.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/chill-plus/"><b>Ice and water</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/trajectory-lines/"><img alt="Atom paths" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/trajectories.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/trajectory-lines/"><b>Atom paths</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/visualization/polyhedra/"><img alt="Polyhedra" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/polyhedra.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/visualization/polyhedra/"><b>Polyhedra</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/surface-mesh/"><img alt="Surface meshes" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/surface-mesh.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/surface-mesh/"><b>Surface meshes</b></a></td>
</tr>
</table>

</details>

The [examples](https://mushroomfire.github.io/mdapy/examples/) are whole studies, from the first structure to the last
figure.

## 📦 Install

```bash
pip install mdapy
# the GPU part for NVIDIA GPUs (CUDA 12): Linux x86-64 and ARM, Windows x86-64
pip install "mdapy[cuda12]"
# the GPU part for AMD GPUs (ROCm 6): Linux x86-64, Instinct MI200 and MI300 series
pip install "mdapy[rocm6]"
```

MDAPY needs Python 3.11 or newer. [Installation](https://mushroomfire.github.io/mdapy/getting-started/installation/)
describes the other ways to install it, how to build the GPU part for other AMD GPUs, and the optional packages.
Code written for 1.x keeps working with `pip install "mdapy<2"`.

If an AI assistant writes your scripts, give it the
[skill](https://mushroomfire.github.io/mdapy/getting-started/assistants/) that comes with MDAPY (from 2.4 on),
a short text from which it learns to use MDAPY 2.x.

## 🧪 Tests

```bash
git clone https://github.com/mushroomfire/mdapy.git
cd mdapy
pip install -e ".[dev]"
pytest
```

Tests that need another program are skipped where it is missing.
[Contributing](https://mushroomfire.github.io/mdapy/about/contributing/#what-a-complete-run-needs) lists what a
complete run needs.

## 📖 Citing MDAPY

If MDAPY contributes to a publication, please cite:

> Yong-Chao Wu and Jian-Li Shao, *mdapy: A flexible and efficient analysis software
> for molecular dynamics simulations*, Computer Physics Communications **290**, 108764
> (2023). [doi:10.1016/j.cpc.2023.108764](https://doi.org/10.1016/j.cpc.2023.108764)

If you use a MIRAP model, please also cite:

> Y. Wu, X. Chang, T. Mäkinen, A. Esfandiarpour, T. Ala-Nissila and M. Alava, *Co-designing
> interatomic potentials with molecular dynamics shifts the accuracy–speed Pareto
> frontier*, [arXiv:2612.16718](https://arxiv.org/abs/2612.16718) (2026).

For other features, their pages in the documentation name the papers to cite.

[Papers citing MDAPY](https://mushroomfire.github.io/mdapy/about/citations/) lists them by
year.

## 📄 License

Mozilla Public License 2.0, see [LICENSE](https://github.com/mushroomfire/mdapy/blob/master/LICENSE):
MDAPY may be used in any software, open or closed, and changes to its own files are
shared under the same license.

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
  <a href="#-gallery">Gallery</a> ·
  <a href="#-install">Install</a> ·
  <a href="#-citing-mdapy">Cite</a>
</p>

MDAPY builds atomistic structures, computes their energies and forces with classical
potentials, machine-learned potentials or its own plane-wave DFT, runs molecular dynamics
on processors and GPUs, computes the properties of materials, and analyzes and draws the
results, in one Python package whose only requirements are NumPy and polars. One `System`
goes through all of it, and every source of energies and forces is a calculator that every
simulation and property takes.

> **MDAPY 2.0 is a complete rewrite and is not compatible with MDAPY 1.x.**
> [From MDAPY 1.x](https://mushroomfire.github.io/mdapy/getting-started/from-1x/) gives the
> 2.0 way of each common call; the code of 1.x stays on the branch
> [`1.x`](https://github.com/mushroomfire/mdapy/tree/1.x).

## 🧰 What it does

| Part | What is in it |
|---|---|
| [**Structures**](https://mushroomfire.github.io/mdapy/structures/) | Crystals, alloys, special quasirandom structures, defects, dislocations and polycrystals; eight file formats; systems shared with [ASE](https://wiki.fysik.dtu.dk/ase/), [OVITO](https://www.ovito.org), [pymatgen](https://pymatgen.org) and [freud](https://freud.readthedocs.io) |
| [**Simulation**](https://mushroomfire.github.io/mdapy/simulation/) | Potentials (EAM, MEAM, ADP, Tersoff, Stillinger–Weber, pair potentials, NEP, DFT-D3; [LAMMPS](https://www.lammps.org), [VASP](https://www.vasp.at) and ASE calculators); energy minimization; its own molecular dynamics on the processor, on NVIDIA and AMD GPUs and over many processes; deformation, indentation, shock, radiation damage and path integrals; minimum energy paths |
| [**DFT**](https://mushroomfire.github.io/mdapy/dft/) | Plane-wave density functional theory on NVIDIA and AMD GPUs: norm-conserving, ultrasoft and PAW pseudopotentials, collinear and noncollinear magnetism, spin–orbit coupling, DFT+U, r²SCAN and HSE06; bands, densities of states, charges, work functions, magnetic anisotropy and phonons |
| [**Properties**](https://mushroomfire.github.io/mdapy/properties/) | Defect energies, elastic constants, phonons, thermal conductivity, free energies, melting points and phase diagrams, nearly all with any calculator |
| [**Analysis**](https://mushroomfire.github.io/mdapy/analysis/) | Close to 50 analyses of structure, local order, scattering, defects and dynamics; ray-traced pictures on the processor or the GPU, movies and plots |
| [**MLIP**](https://mushroomfire.github.io/mdapy/mlip/) | Training sets of machine-learned potentials: structures made, labelled, checked and chosen, and the errors and uncertainty of a model |

## ⚛️ Molecular dynamics

MDAPY runs molecular dynamics with its own engine, on the processor, entirely on an NVIDIA
or AMD GPU, or over many processes with MPI; the same calls run in LAMMPS too. It is made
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

## 🔬 Density functional theory

MDAPY's plane-wave DFT runs on a GPU and is a calculator like any other: it labels training
sets, relaxes cells, runs molecular dynamics and computes phonons, and its self-consistent
field gives the electronic structure. Its results are those of Quantum ESPRESSO on the same
input, feature by feature (new in 2.3, under development).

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

## 🎨 Gallery

Click a picture for its page, with the whole code; the
[examples](https://mushroomfire.github.io/mdapy/examples/) are whole studies.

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
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/dislocations/"><img alt="Dislocations" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/dislocations.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/dislocations/"><b>Dislocations</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/ptm/"><img alt="Structure types" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/icosahedron.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/ptm/"><b>Structure types</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/voronoi/"><img alt="Voronoi cells" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/voronoi.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/voronoi/"><b>Voronoi cells</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/space-group/"><img alt="Point groups" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/point-group.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/space-group/"><b>Point groups</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/atomic-strain/"><img alt="Atomic strain" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/strain.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/atomic-strain/"><b>Atomic strain</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/rings/"><img alt="Rings" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/rings.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/rings/"><b>Rings</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/clusters/"><img alt="Clusters" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/clusters.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/clusters/"><b>Clusters</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/chill-plus/"><img alt="Ice and water" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/ice-structure.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/chill-plus/"><b>Ice and water</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/trajectory-lines/"><img alt="Atom paths" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/trajectories.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/trajectory-lines/"><b>Atom paths</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/visualization/polyhedra/"><img alt="Polyhedra" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/polyhedra.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/visualization/polyhedra/"><b>Polyhedra</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/examples/gamma-surface/"><img alt="Gamma surfaces" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/gamma-surface.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/gamma-surface/"><b>Gamma surfaces</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/examples/crconi/"><img alt="NEP against DFT" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/crconi.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/crconi/"><b>NEP against DFT</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/properties/phase-diagram/"><img alt="Phase diagrams" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/phase-diagram.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/properties/phase-diagram/"><b>Phase diagrams</b></a></td>
</tr>
<tr>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/analysis/surface-mesh/"><img alt="Surface meshes" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/surface-mesh.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/analysis/surface-mesh/"><b>Surface meshes</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/mlip/uncertainty/"><img alt="Model uncertainty" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/uncertainty.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/mlip/uncertainty/"><b>Model uncertainty</b></a></td>
<td align="center" width="33%"><a href="https://mushroomfire.github.io/mdapy/examples/high-throughput/"><img alt="High throughput" src="https://raw.githubusercontent.com/mushroomfire/mdapy/master/docs/assets/readme/high-throughput.png" width="100%"></a><br><a href="https://mushroomfire.github.io/mdapy/examples/high-throughput/"><b>High throughput</b></a></td>
</tr>
</table>

More in the [documentation](https://mushroomfire.github.io/mdapy/), from the
[quick tour](https://mushroomfire.github.io/mdapy/getting-started/quick-tour/) on.

## 💡 Why MDAPY

- **All in one.** From the first structure through the simulation and the analysis to the
  last picture, with one `System` and one calculator interface.
- **Light.** NumPy and polars are its only requirements; it carries no third-party code.
- **Robust.** Tests cover more than 99 % of the code, compare each feature with analytic
  results and mature software, and run on Linux, macOS and Windows.
- **Fast.** The heavy parts run in C++ on a parallel engine of its own, and molecular
  dynamics and the DFT run whole on the GPU
  ([benchmarks](https://mushroomfire.github.io/mdapy/performance/comparison/)).
- **Interoperable.** Systems go to and from ASE, OVITO, pymatgen and freud; any ASE
  calculator or LAMMPS interaction is a calculator.
- **Predictable and stable.** Names say what the code does, a `System` never changes in
  place, one unit system runs through everything, and nothing is taken away before 3.0
  ([Compatibility](https://mushroomfire.github.io/mdapy/about/compatibility/)).

## 📦 Install

```bash
pip install mdapy
# the GPU part for NVIDIA GPUs (CUDA 12): Linux x86-64 and ARM, Windows x86-64
pip install "mdapy[cuda12]"
# the GPU part for AMD GPUs (ROCm 6), built on Linux for the GPUs named (here the MI200 series)
git clone https://github.com/mushroomfire/mdapy.git
pip install ./mdapy/rocm6 -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

MDAPY needs Python 3.11 or newer. [Installation](https://mushroomfire.github.io/mdapy/getting-started/installation/)
describes the other ways to install it, what the ROCm build needs, and the optional packages. Code written
for 1.x keeps working with `pip install "mdapy<2"`.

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

[Papers citing MDAPY](https://mushroomfire.github.io/mdapy/about/citations/) lists them by
year, and [History](https://mushroomfire.github.io/mdapy/about/history/) tells how MDAPY
was written three times.

## 📄 License

Mozilla Public License 2.0, see [LICENSE](https://github.com/mushroomfire/mdapy/blob/master/LICENSE):
MDAPY may be used in any software, open or closed, and changes to its own files are
shared under the same license.

# A first calculation

<p class="runs-on" markdown>**Runs on** an NVIDIA GPU, or an AMD GPU with ROCm · [How it was checked](verification.md)</p>

This page goes from installing the DFT to the energy, the forces and the bands of
silicon. Each step takes seconds on one GPU.

## Install the GPU part

The DFT is in the GPU part of MDAPY. On an NVIDIA GPU, from the V100 on:

```bash
pip install "mdapy[cuda12]"
python -c "import mdapy; mdapy.show_versions()"  # the row "GPU part" names the GPU
```

On an AMD GPU of the Instinct MI200 or MI300 series it is `pip install "mdapy[rocm6]"`; other AMD
GPUs build it from source: see
[Installation](../getting-started/installation.md#potentials-dynamics-and-dft-on-an-amd-gpu).

## Get pseudopotentials

The DFT reads pseudopotentials in the UPF format: norm-conserving, ultrasoft or PAW.
Download a table of them, such as the norm-conserving PBE "standard" table of
[PseudoDojo](http://www.pseudo-dojo.org) or the
[SSSP](https://www.materialscloud.org/discover/sssp) library, and unpack it into a folder
that holds one file per element, named `Si.upf` or `Si_<anything>.upf`. Then name the
folder once for all scripts:

```bash
export MDAPY_PSEUDO_DIR=/path/to/pseudopotentials
```

or give it to each calculator as `DFT(..., pseudopotentials="/path/to/pseudopotentials")`.
A mapping such as `{"Si": "Si.upf"}` names the files one by one.
[Pseudopotentials and functionals](functionals.md) says which files it reads and which
functional it takes from them.

## The energy and the forces

A `DFT` takes the cutoff of the plane waves in eV, as VASP's ENCUT, and the spacing of
the mesh of k-points in 1/Å, as VASP's KSPACING. Silicon is an insulator, so its
occupations are fixed:

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.properties.phonons import primitive_cell

silicon = primitive_cell(build_crystal("diamond", 5.431, elements="Si"))  # 2 atoms
dft = DFT(500.0, kspacing=0.2, smearing="fixed", log="silicon.log")
result = dft.compute(silicon, ("energy", "forces", "virial"))

result.energy  # eV, the whole cell
result.forces  # (2, 3) float64 eV/Å, zero by symmetry
result.stress  # GPa
dft.last["iterations"], dft.last["kpoints"]  # steps of the field, the mesh
```

`compute` gives what every [calculator](../simulation/potentials/calculators.md) gives,
so the same `dft` relaxes the cell with [`minimize`](../simulation/minimize.md), runs
[molecular dynamics](../simulation/running.md) or computes
[elastic constants](../properties/elastic-constants.md). `dft.last` holds the rest of the
computation: the Fermi level, the moments, the memory of the GPU and every parameter it
took.

## The log

`log="silicon.log"` writes each step of the self-consistent field: the free energy, how
much it changed, the residual of the density and, with spin, the magnetization. A field
that converges shows the change falling by about a factor of ten every step or two.
[Logs, labels and restarts](logs.md) shows a log line by line.

## The bands

The same calculator gives the electronic structure: one more self-consistent field, then
the bands at any wave vectors in its potential.

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure
from mdapy.visualization import plot

structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # states per eV, 14 × 14 × 14 wave vectors

with plot.style():
    fig, (left, right) = plot.figure(
        "single", ncols=2, sharey=True, width_ratios=[3, 1]
    )
    plot.electronic_bands(bands, ax=left)
    plot.electronic_dos(dos, ax=right)
    plot.save(fig, "silicon-bands", formats=("png",))
```

![Electronic structure of silicon](images/electronic-silicon.png)

*The bands of silicon with PBE, and the density of states beside them: four valence
bands below the top of the valence bands at Γ, the gap, and four conduction bands.*

## Where next

- Converge `encut` and `kspacing` for the quantity you need:
  [Cutoffs, k-points and their errors](convergence.md).
- A metal needs a smearing, `smearing="marzari-vanderbilt"` and `sigma`, and a magnet
  first moments, `magmoms`: [The DFT calculator](dft.md) lists every parameter, and
  [Magnetic states](magnetism.md) how to start a magnet.
- Labels for a training set: [A potential from DFT](../examples/dft-potential.md).
- A field that does not converge: [When the field does not converge](scf.md).

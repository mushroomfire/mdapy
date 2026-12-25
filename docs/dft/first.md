# A first calculation

<p class="runs-on" markdown>**Runs on** a [GPU](../getting-started/installation.md#on-a-gpu) · [How it was checked](verification.md)</p>

In this lesson you compute the energy, the forces and the bands of silicon, starting from
the installation. Once everything is installed, each calculation takes seconds on one GPU.

## Install the GPU part

The DFT comes with the GPU part of MDAPY, and the make of your GPU decides which package you
install: `mdapy[cuda12]` for NVIDIA, as below, or `mdapy[rocm6]` for an AMD Instinct of the
MI200 or MI300 series:

```bash
pip install "mdapy[cuda12]"
python -c "import mdapy; mdapy.show_versions()"  # the row "GPU part" names the GPU
```

The second command checks that MDAPY finds your GPU, whichever the make.
[Installation](../getting-started/installation.md#on-a-gpu) lists the GPUs that work and
says what to do with other AMD GPUs.

## Get pseudopotentials

A plane-wave calculation needs a pseudopotential for each element, which stands for the
nucleus and the inner electrons. MDAPY does not bring any. It reads files in the UPF
format, whether norm-conserving, ultrasoft or PAW. To start, download the norm-conserving
PBE "standard" table of [PseudoDojo](http://www.pseudo-dojo.org) or the
[SSSP](https://www.materialscloud.org/discover/sssp) library. Unpack it into a folder with
one file per element, and tell MDAPY where the folder is. The files need no renaming.
MDAPY finds a file named `Si.upf`, `Si_<anything>.upf`, `Si.<anything>.upf` or
`Si-<anything>.upf`, in upper or lower case:

```bash
export MDAPY_PSEUDO_DIR=/path/to/pseudopotentials
```

You can also give the folder to a single calculator,
`DFT(..., pseudopotentials="/path/to/pseudopotentials")`, or name the files one by one
with a mapping such as `{"Si": "Si.upf"}`. [Pseudopotentials and
functionals](functionals.md) says which kinds of files work, and how the functional
follows from them.

## The energy and the forces

Two numbers decide the numerical accuracy of the calculation: the cutoff of the plane
waves in eV (ENCUT in VASP) and the spacing of the k-points in 1/Å (KSPACING in VASP). How
well the result then describes the real material is a matter of the functional and the
pseudopotentials. Silicon has a band gap, so its bands are either full or empty, and
`smearing="fixed"` tells MDAPY to fill them that way:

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

`dft` is a [calculator](../simulation/potentials/calculators.md) like any other. You can
pass it to [`minimize`](../simulation/minimize.md) to relax the cell, to [molecular
dynamics](../simulation/running.md), or to a property such as the [elastic
constants](../properties/elastic-constants.md). After each calculation, `dft.last`
contains the details: the Fermi level, the magnetic moments, the GPU memory used and all
the parameters.

## The log

To see whether a calculation goes well, open `silicon.log`. It has one line for each step of
the self-consistent field, with the free energy, how much the energy changed, the residual
of the density and, with spin, the magnetization. When the calculation converges, the change
falls by about a factor of ten every step or two.
[Logs, labels and restarts](logs.md) explains a log line by line.

## The bands

Pass the same calculator to `electronic_structure` to get the bands and the density of
states. It converges the density once more, and can then compute the energies of the
electrons at any wave vector:

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

structure = electronic_structure(silicon, dft)
bands = structure.band_structure("fcc", bands=8)  # Γ–X–U|K–Γ–L–W–X
dos = structure.dos(14, bands=8)  # states per eV, 14 × 14 × 14 wave vectors
```

[Bands and densities of states](bands.md) plots both for silicon and explains how to choose
the path and the mesh.

## Where next

- **Check the accuracy.** The values of `encut` and `kspacing` above are only a start.
  [Cutoffs, k-points and their errors](convergence.md) shows how to converge them for the
  quantity you need.
- **Compute a metal.** Do not use `smearing="fixed"`. The default is a Gaussian smearing
  of 0.1 eV; `smearing` chooses another, such as `"marzari-vanderbilt"`, and `sigma` its
  width. [The DFT calculator](dft.md) lists every parameter.
- **Compute a magnet.** Give the atoms starting moments with `magmoms`, as [Magnetic
  states](magnetism.md) explains.
- **Label a training set.** [A potential from DFT](../examples/dft-potential.md) shows the
  whole way to a trained model.
- **Fix a calculation that does not converge.** [When the self-consistent field does not
  converge](scf.md) says what to change.

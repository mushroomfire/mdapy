# Contributing

Contributions are welcome. MDAPY 2.x grows one feature at a time, and every change follows the
rules on this page.

## Issues and pull requests

1. Open an [issue](https://github.com/mushroomfire/mdapy/issues/new/choose) first and agree on
   the change there. Only a small fix, such as a typo, does not need one. The form that you
   choose gives the issue its label: `bug`, `feature request`, `performance`, `documentation` or
   `question`.
2. Open a pull request against `master` and fill in its template: the issue it closes, how you
   checked the results, and the checklist.
3. The pull request is merged when CI passes on every platform ([What CI runs](#what-ci-runs))
   and the change meets the rules of this page.

By submitting a pull request you agree that your contribution is licensed under the [Mozilla
Public License 2.0](https://github.com/mushroomfire/mdapy/blob/master/LICENSE), the license of
MDAPY, and you confirm that you have the right to contribute it.

## When a feature is done

A feature is merged only when it has all of the following:

1. the implementation;
2. [tests](#tests) that show that its results are correct and that reach the coverage
   thresholds;
3. its own page, placed according to the [layout of the documentation](#documentation-layout)
   and written according to the [template of feature pages](#feature-pages);
4. entries in the [Glossary](../reference/glossary.md) for any new terms;
5. its place in the [skill for AI assistants](../getting-started/assistants.md), in
   `src/mdapy/.agents/skills/mdapy`, updated in the same change.

A change to a feature that the skill describes updates the skill too. `tests/test_skill.py`
fails when a public function or class is not named there.

If your change adds a public name, such as a function or a parameter, also name it under
"Unreleased" in the [release notes](release-notes.md). One line is enough, and `tests/api` checks
that it is there. The maintainers write the rest when they merge the feature.

## Releases

A release is a tag on master that consists of `v` and the version, such as `v2.0.0`. CI then
builds the wheels, tests each of them and uploads them to PyPI. Releases keep the promises of
[Compatibility](compatibility.md): a change that breaks the public API waits for 3.0, and a name
that is replaced keeps working with a warning until then.

`tests/api` contains the API of each release, one name per line with its kind and parameters.
`tests/api/test_api.py` compares the code with the newest of these files. The test fails when a
name is gone, when a parameter has changed, or when the release notes above the heading of that
release do not name an addition. For each release, the maintainers write a new file. For
example, `python tests/api/test_api.py 2.1.0` writes `tests/api/2.1.0.txt`.

The documentation exists in several versions, and a menu at the top switches between them:

- `latest` is the newest release and the default, so readers see the documentation of the
  version that `pip` installs.
- Each minor version, such as 2.0, is kept, and its patch releases update it.
- `dev` follows master and shows the documentation of the next release as it grows.

A banner tells the reader when a page does not belong to the latest release. A path without a
version leads to the same page of `latest`.

The workflow `docs` writes the versions with [mike](https://github.com/jimporter/mike) to the
branch `gh-pages` and publishes that branch. Nothing else writes to it. To publish a correction
for the latest release at once, run the workflow by hand on the tag of the release.

## Documentation layout

The documentation is organized like a book. Each tab is a part of it, and the directories of
`docs/` follow the tabs:

| Tab | Directory | Contents |
|---|---|---|
| Getting started | `getting-started/` | installation, the quick tour, the lessons and the cheat sheet in `getting-started/learn/` |
| Structures | `structures/` | systems, the box, selecting atoms, files and trajectories, the builders in `build/`, neighbor lists and threads, and other programs in `interop/` |
| DFT | `dft/` | the plane-wave DFT: the calculator, magnetism, the electronic structure, phonons and response, surfaces and defects, hot electrons and fast atoms, and how it was checked |
| MLIP | `mlip/` | training sets, training, and the measures of models |
| Simulation | `simulation/` | the potentials in `potentials/`, minimization, paths and rates, molecular dynamics and its controls, Monte Carlo |
| Properties | `properties/` | defects, elasticity, phonons, thermal conductivity and thermodynamics |
| Analysis | `analysis/` | the analyses, pictures in `visualization/`, figures and fits in `fitting/` |
| Examples | `examples/` | whole calculations from start to end, each on a page of its own |
| Performance | `performance/` | timings of MDAPY and of other programs |
| Reference | `reference/` | the Python API in `reference/api/`, units and conventions, elements, the glossary, the references, file formats |
| About | `about/` | the release notes, compatibility, the history of the code, reporting a problem, this page |

Each part has an opening page, its `index.md`. From Structures to Analysis, these pages are
built in the same way, so that a reader sees at a glance what the part can do:

1. two or three sentences on what the reader can do with this part, and what it does not do;
2. **Start here**: the two or three pages that everyone needs;
3. a card for each chapter of the navigation (`<div class="grid cards overview" markdown>`),
   with a picture that is clear when small, the name and one short line. Two small chapters may
   share a card;
4. for each chapter, under its name, a list of its pages (`<div class="features" markdown>`).
   Each page has one line with the linked name, the calls, and what the page does in about a
   dozen words. The line does not promise more than the page itself. In Simulation it also says
   where the feature runs;
5. if the part has a process, such as a run of molecular dynamics, the self-consistent field or
   the loop of a training set, a flowchart of it as a `mermaid` block in ink and grays;
6. if the part has requirements and limits, a section about them;
7. **What comes out**: the results of the part, and which part uses them next.

The pictures are those of the feature pages. All pictures of one opening page together are
smaller than 1.2 MB. `tests/test_docs.py` checks that the opening page links every page of its
part. The opening page of the examples is a gallery with a card for each example.

A chapter with alternatives has a chooser. This is a table of the alternatives, with what each
of them needs, returns and costs, and a line "use it for ..." for each. [Shock
compression](../simulation/shock.md) is an example. On an opening page the chooser is folded
(`??? note "Which ... to use"`).

Each feature has a page of its own, named after it (`eam.md`, `minimize.md`), in the chapter
where it fits. Classes that belong closely together, such as an analysis and its result, share a
page. A class with many tasks, such as `DFT` or `ElectronicStructure`, has several pages, one
for each task, and one of them contains the full table of parameters. When you add a page, also
add it to the navigation in `mkdocs.yml`, and add a line for it to its chapter on the opening
page of the part.

Every page about molecular dynamics, or about a property that needs a run of molecular dynamics,
says under the title where the feature runs: `<p class="runs-on" markdown>**Runs on** ...</p>`.

When a page moves, add its old path to the `redirects` of `mkdocs.yml`, so that links to it keep
working.

## English and Chinese

The documentation and the README are in English and in Chinese. The English is written first.
The Chinese of `page.md` is `page.zh.md` beside it, and that of the README is `README.zh-CN.md`.
If a page has no Chinese version, the Chinese site shows the English one. When you change a page
that has a Chinese version, change both.

- The Chinese says what the English says, no more and no less, with the terms of the
  [Glossary](../reference/glossary.md). Names of the API, units and numbers stay as they are.
- Code, formulas, links and pictures are the same as in the English page. Comments in the code
  and the words in diagrams are translated.
- Each heading keeps the anchor of the English one, so that links work in both languages: `## 参数
  { #parameters }`.
- `python tests/test_docs_chinese.py docs/mlip/training.md` marks the Chinese page as up to date
  with the English one. As long as you have not done this after a change of the English, the
  test fails.
- The titles of the navigation are translated in `nav_translations` of `mkdocs.yml`.
- The release notes are in English only, and so are the docstrings from which the Python API is
  generated.

If you do not write Chinese, say so in the pull request, and the maintainers will add it.

## Feature pages

Each feature has a hand-written page that explains how to use it. The page has these sections in
this order, and leaves out those that do not apply:

1. **Title and one sentence** that says what the feature does. If there are similar features, a
   second sentence says when to use this one instead of them.
2. **Minimal example** that runs as shown.
    - `tests/test_docs.py` runs every Python block of every page in order, with shared
      variables.
    - A block that is only an illustration is preceded by the line `<!-- skip-test -->`. It
      still defines or imports what it uses, or names it in a comment such as `# slab: a System
      of a metal slab`. A test checks this.
    - A page whose examples need an optional package starts with a line such as
      `<!-- needs: ovito -->`. Its examples are skipped when the package is not installed.
    - Examples import the package as `import mdapy as mp` and write `mdapy.io.read`,
      `mp.System`. The text uses the full names, such as `mdapy.io.read`.
    - When a result can be shown, a short example after it draws the result with the renderer of
      MDAPY or plots it with `mdapy.visualization.plot` into `images/name.png`. The tests run
      the example in a folder with an empty `images`. The picture on the page comes from running
      this example. It is kept next to the page as a PNG of 256 colors and follows the block,
      with a caption in italics that says what it shows.
3. **Parameters**, as a table: `| Name | Type | Default | Unit | Meaning |`.
4. **Results**: tables of the attributes and of every public method, with the conventions that a
   reader needs to understand them.
5. **Errors**: when the documented exceptions are raised.
6. **Definition**: what is computed, with formulas, when the reader needs this to understand the
   result. Every analysis has this section.
7. **Please cite**: for a feature that is based on published work, a box (`!!! quote "Please
   cite"`) at the end of the page. It links the papers to cite when the feature is used.

Papers are listed only once, on the [References](../reference/references.md) page, each with an
anchor such as `#zhou2004`. Other pages do not repeat the entry but link it, for example `[Zhou
et al. (2004)](../reference/references.md#zhou2004)`. Web pages that a feature follows, such as
the specification of a file format or the LAMMPS documentation of a command, are plain links in
a **See also** section of the feature page.

Feature pages do not describe how a feature is implemented, how it is tested or how fast it is.
The tests are the record of correctness, and timings belong on a benchmark page.

## Docstrings

Docstrings use the numpy style and describe only inputs and outputs: the meaning, type, shape
and unit of each parameter and return value, and the exceptions raised. Formulas and
explanations of the method belong on the feature page. The [Python
API](../reference/api/index.md) pages are generated from the docstrings.

## Development setup

| Extra | Installs | For |
|---|---|---|
| `dev` | pytest, pytest-cov, pytest-xdist, coverage, ruff, ASE | running the tests and the linter |
| `docs` | MkDocs Material, mkdocstrings | building this site |

An editable install does not rebuild the C++ code when you import MDAPY. After changing C++
code, run the install command again.

```bash
pip install -e ".[dev,docs]"
pytest                      # run the test suite
pytest --cov                # with coverage (fails below 90 % in total)
ruff check . && ruff format --check .
mkdocs serve                # preview the documentation
```

## Tests

- Correct results come from sources that do not depend on the code under test:
    - analytic results, such as known values for perfect lattices;
    - physical invariances: rotation, translation, permutation of atoms, replication of the
      cell, and the choice of equivalent cells;
    - brute-force reference implementations in plain NumPy for small systems;
    - finite differences for forces and virials;
    - round trips and hand-written examples for file formats.
- Where LAMMPS, OVITO, freud or Atomsk implements the same method, the tests run it and compare
  the results. The reference versions are LAMMPS stable_30Sep2026, OVITO 3.18.0, freud 3.6.1 and
  Atomsk Beta 0.13.1. freud computes in single precision, so its values agree to about 1e-6. The
  tests are skipped when these programs are not installed. Results are never compared with
  stored output of other software.
- Parallel code is tested for identical results with different numbers of threads.
- Errors are tested too: invalid input must raise the documented exception.
- Comparisons state their tolerance and the reason for it, and failure messages show the size of
  the difference.
- Tests run from any working directory and find their data through fixtures.

Coverage thresholds:

- **Total:** at least 90 %, enforced by `pytest --cov`.
- **Each file:** at least 95 %, checked in CI from the JSON coverage report. Three files are
  exempt, because their code runs only in the GPU part on a GPU, which CI does not have:
  `src/mdapy/calculators/_dft/calculator.py`, `src/mdapy/calculators/_dft/scf.py` and
  `src/mdapy/properties/_electronic.py`. Their coverage is measured on a machine with a GPU by
  `pytest --cov tests/dft tests/properties`.

```bash
pytest --cov --cov-report=term
```

By default, pictures on the GPU never use a driver that runs on the processor. The environment
variable `MDAPY_SOFTWARE_GPU` allows it. CI has no GPU on Linux and Windows, so its whole matrix
uses this variable to run the tests of pictures once more there. This tests the code and the
shaders of Vulkan and Direct3D 12. The drivers and ray tracing units of real GPUs can only be
tested on a real GPU.

CI tests both ends of the supported versions of the required packages. One job uses Python 3.11
and the lowest versions that `pyproject.toml` accepts, and the others use the newest. If you
raise a lower bound in `pyproject.toml`, this job installs the new version.

MDAPY depends most on NumPy and polars. Therefore the tests also run every week with their
newest releases, and with the nightly wheels of NumPy and the pre-releases of polars. In this
way a change that breaks MDAPY, or warns about something it uses, is found before it reaches
users.

Files from other sources are often damaged. `tests/io/test_damaged_files.py` damages a sample of
every format at random, from a fixed seed, and requires that MDAPY raises one of its own errors
each time and never another exception.

`tests/fuzz/` contains two [libFuzzer](https://llvm.org/docs/LibFuzzer.html) targets for the C++
kernels of text files. They check that any text is either read or refused without a fault, that
numbers agree with `strtod` bit for bit, and that numbers and tables come back unchanged after
writing. CI runs each target for a minute. After a change to `src/cpp/io/text.cpp`, please run
them longer by hand. The command to build a target is at the top of its file.

### What CI runs

CI has a short set and a whole matrix.

**The short set** runs for pull requests from branches of the repository and for pushes to
master:

- ruff;
- the tests with coverage on Linux x86-64 with Python 3.13. They are split into six parts that
  run side by side, and one job then combines and checks their coverage;
- the tests on macOS with Python 3.13, without the examples of the documentation, which run in
  the six parts;
- the runs under MPI;
- the builds of the GPU parts;
- ThreadSanitizer and the fuzzers.

**The whole matrix** adds Python 3.11 with the lowest versions, Python 3.14 and 3.15, Linux on
ARM, Windows, 64-bit indices, AddressSanitizer, and the wheels of the GPU part for Windows. It
runs in these cases:

- pull requests from forks;
- changes of the build (`CMakeLists.txt`, `cmake/`, `pyproject.toml`, `cuda12/`, `rocm6/`) or of
  the workflows;
- pull requests with the label `full-ci`;
- every night on master, and when it is started by hand.

A change that touches only the documentation runs neither of them. For it, CI runs ruff, the
tests of the documentation, which include its examples, and the build of the site.

A release builds and tests its wheels on every platform.

The six parts of the coverage tests take about the same time. `tests/parts.py` divides the test
files and, one by one, the examples among them, using the seconds of each in
`tests/durations.json`. A new file counts as 10 s until this table is refreshed, which
`tests/parts.py` does from the junit reports that the parts of a CI run keep. `MDAPY_TEST_PART=k/n` runs part k of
n.

### What a complete run needs

`pip install -e ".[dev]"` installs everything that a plain `pytest` needs: MDAPY with its
required packages, the test tools and [ASE](https://ase-lib.org). A test that needs more is
skipped when that is missing, so a plain run passes on any machine. `pytest -rs` lists the
skipped tests and the reasons. For a complete run, install the following:

```bash
pip install -e ".[dev]"
pip install ovito==3.18.0 freud-analysis==3.6.1 phonopy==4.8.6 phono3py==4.8.2 \
    symfc==1.7.3 dscribe==2.1.2 quests==2026.2.22 pymatgen-core networkx \
    torch torchnep pymirap==1.2.0 dftd3==1.7.0 dynasor==2.5
```

| Package | Tested with it |
|---|---|
| [OVITO](https://www.ovito.org) | structure analyses, colors and pictures, against OVITO |
| [abTEM](https://abtem.github.io/doc) | electron microscopy, against abTEM; `pip install abtem==1.1.0` brings it with ASE |
| [freud](https://freud.readthedocs.io) | analyses and conversions, against freud |
| [phonopy](https://phonopy.github.io/phonopy) | phonons and their files, against phonopy; its dependency symfc for fitted force constants, against symfc |
| [phono3py](https://phonopy.github.io/phono3py) | the thermal conductivity, against phono3py; installed with phonopy and symfc, as a newer phono3py upgrades them |
| [DScribe](https://singroup.github.io/dscribe) | SOAP descriptors, against DScribe |
| [QUESTS](https://github.com/dskoda/quests) | its descriptor, entropy and information gain, against QUESTS |
| [pymatgen](https://pymatgen.org) | conversions to and from it |
| [NetworkX](https://networkx.org) | rings, against a brute-force search |
| [SciPy](https://scipy.org), installed with ASE | splines and curve fits, against SciPy |
| [torchnep](https://github.com/mushroomfire/torchnep), with [PyTorch](https://pytorch.org) | the files of training and of predictions |
| [pymirap](https://github.com/mushroomfire/mirap), with PyTorch | MIRAP, against mirap's own evaluator |
| [dftd3](https://dftd3.readthedocs.io), the Python package of s-dftd3 | DFT-D3, against s-dftd3 |
| [dynasor](https://dynasor.materialsmodeling.org) | dynamic structure factors and currents, against dynasor; not in CI |

Build [LAMMPS](https://www.lammps.org) stable_30Sep2026 from source, and install its Python
module from the wheel that the build creates:

```bash
git clone --depth 1 --branch stable_30Sep2026 https://github.com/lammps/lammps.git
cmake -S lammps/cmake -B lammps-build -D CMAKE_BUILD_TYPE=Release \
    -D BUILD_SHARED_LIBS=on -D BUILD_MPI=no -D BUILD_OMP=no \
    -D PKG_MANYBODY=on -D PKG_MEAM=on -D PKG_MOLECULE=on -D PKG_EXTRA-COMPUTE=on \
    -D PKG_EXTRA-FIX=on -D PKG_EXTRA-PAIR=on -D PKG_SHOCK=on -D PKG_DIFFRACTION=on \
    -D PKG_VORONOI=on -D DOWNLOAD_VORO=on -D PKG_PHONON=on -D PKG_SPIN=on -D PKG_MC=on \
    -D PKG_KOKKOS=on -D Kokkos_ENABLE_SERIAL=on -D Kokkos_ENABLE_THREADS=on \
    -D Python_EXECUTABLE="$(which python)"
cmake --build lammps-build -j 4
cmake --build lammps-build --target install-python
pip install lammps-build/lammps-*.whl
```

| LAMMPS package | Tested with it |
|---|---|
| `MANYBODY` | the EAM, Tersoff, Stillinger–Weber and ADP potentials of the tests |
| `MEAM` | the MEAM potentials of the tests |
| `MOLECULE` | molecular files |
| `EXTRA-COMPUTE` | bond angles, the entropy fingerprint and Ackland-Jones |
| `EXTRA-FIX`, `EXTRA-PAIR` | free energies of solids and liquids |
| `SHOCK` | walls that move as pistons, the Hugoniostat and the multiscale shock technique |
| `SPIN` | the dynamics of magnetic moments |
| `MC` | the Monte Carlo of swaps, against `fix atom/swap` |
| `VORONOI` | the Voronoi analysis |
| `DIFFRACTION` | powder diffraction, against `compute xrd` |
| `PHONON` | dynamical matrices |
| `KOKKOS` on the CPU | the shutdown of Kokkos at exit; a build of it for GPUs skips this test |

The remaining tests need other programs or a particular machine:

| Needs | Tested with it |
|---|---|
| [Atomsk](https://atomsk.univ-lille.fr) Beta 0.13.1 on the `PATH` | the structure builder, against Atomsk |
| [FFmpeg](https://ffmpeg.org) on the `PATH` | movies |
| a GPU | pictures on the GPU; ray tracing needs a GPU with ray tracing units |
| `glslc` of the shaderc version named in `render_vulkan.comp` | the compiled shader of Linux |
| `dxc` of the Windows SDK named in `render_d3d12.hlsl` | the compiled shader of Windows |
| the test data of [torchnep](https://github.com/mushroomfire/torchnep), beside this repository or at `MDAPY_TORCHNEP_DATA` | NEP against its reference values |
| a LAMMPS built with MPI and the `REPLICA` package, started by `MDAPY_LAMMPS_NEB` with `{n}` for the number of processes, such as `mpirun -np {n} /path/to/lmp` | the nudged elastic band against LAMMPS's `neb`, which runs each image in a partition of its own |
| FEFF8L, built from [feff85exafs](https://github.com/xraypy/feff85exafs), with its script `feff8l.sh` named by `MDAPY_FEFF8L` | EXAFS, against FEFF8L |
| Python 3.14 | files compressed with zstd |
| a German or French locale | numbers under a locale with a decimal comma |
| the GPU part with its DFT, `mdapy_cuda12._dft` built from `cuda12/`, NVIDIA's cuBLAS, cuFFT and cuSOLVER installed (the tests compare MDAPY's kernels with them), and an NVIDIA GPU; or `mdapy_rocm6._dft` built from `rocm6/` with ROCm, and an AMD GPU ([below](#the-gpu-part)) | the plane-wave DFT |
| `pylibxc`, the Python module of [libxc](https://libxc.gitlab.io), a CPU build | the functionals of the DFT, against libxc |
| access to the network, once | the pseudopotentials of the library of [Quantum ESPRESSO](https://pseudopotentials.quantum-espresso.org), of [GBRV](https://www.physics.rutgers.edu/gbrv/) and of [BLPS](https://github.com/PrincetonUniversity/BLPSLibrary), one of each kind the DFT reads, against their own numbers; `tests/dft/public.py` downloads them into the folder `MDAPY_TEST_CACHE` (default `~/.cache/mdapy/tests`) |
| `pw.x` of [Quantum ESPRESSO](https://www.quantum-espresso.org) 7.6 on the `PATH`, and the [PseudoDojo](http://www.pseudo-dojo.org) norm-conserving pseudopotentials (PBE, standard) in the folder `MDAPY_PSEUDO_DIR`, with the ultrasoft and PAW files of [pslibrary](https://github.com/dalcorso/pslibrary) 1.0.0 for Al, Si, Fe and Ni made by `ld1.x` from its `us_ps_high.job` and `paw_ps_high.job` in its subfolder `pslibrary`, and the files of [SSSP](https://www.materialscloud.org/discover/sssp) 1.3 precision in its subfolder `sssp` | the DFT against Quantum ESPRESSO, run on the same input; with a folder in `MDAPY_REFERENCE_CACHE` what its runs gave is kept there and read back for the same input, pseudopotentials and programs |
| [mpi4py](https://mpi4py.readthedocs.io), with `mpirun` | the DFT on several processes sharing the k-points of one configuration |

## Compiled code

- MDAPY uses C++20. All compiled code goes into the single extension module `mdapy._core`, and
  each area registers a submodule from `src/cpp/bindings/`. The [GPU part](#the-gpu-part) is a
  package of its own.
- New code uses what C++20 offers where it makes the code plainer: `std::span` for a pointer with
  its length, designated initializers for structs of options, `std::numbers::pi`, and concepts
  in place of `enable_if`. Older code is changed when it is edited for another reason. Modules,
  coroutines and features of C++23 are not used, as the compilers do not all support them.
- Kernels never create threads or use OpenMP. They call `mdapy::parallel_for` or
  `mdapy::parallel_reduce`.
- Kernels that are called from Python run through `mdapy::bindings::run_released`, which
  releases the GIL and supports `progress` and `cancel`.
- The code compiles without warnings with `-Wall -Wextra -Wpedantic -Wshadow`. CI treats
  warnings as errors, except on Windows.
- CI also runs the tests under AddressSanitizer and UndefinedBehaviorSanitizer. Long runs that
  are needed for the statistics of a result are marked `long_dynamics` and left out there, so
  short tests must reach the same kernels.
- `tests/cpp/thread_checks.cpp` checks the thread pool and the parallel kernels without Python,
  and CI runs it under ThreadSanitizer. Add a check there for each new parallel kernel.

### The GPU part

The GPU part is a package of its own, built from the same sources: `mdapy-cuda12` from `cuda12/`
with the CUDA toolkit, and `mdapy-rocm6` from `rocm6/` with ROCm 6. Each package contains two
modules: `_cuda` (or `_hip`) for the potentials and molecular dynamics, and `_dft` for the
plane-wave DFT. For tests, build for one GPU architecture only, which is faster than building
for the whole list in the `pyproject.toml` of the package:

```bash
pip install ./cuda12 -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=86 -Ccmake.define.MDAPY_WERROR=ON
pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-cusolver-cu12   # what _dft loads for kernels="vendor"
pip install ./rocm6 -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a -Ccmake.define.MDAPY_WERROR=ON
```

**Building `_dft`** needs headers and library names (sonames). With CUDA these come from the
development files of cuBLAS, cuFFT, cuSOLVER, cuSPARSE and nvJitLink in the toolkit
(`libcublas-dev-12-9` and the like), and with ROCm from hipBLAS, hipFFT and hipSOLVER. Both
packages build the DFT by default. `-Ccmake.define.MDAPY_DFT=OFF` leaves it out, so that the
rest builds faster.

**Libraries at run time:**

- With CUDA, both modules link the CUDA runtime statically and no other library of CUDA.
  Molecular dynamics therefore needs only the driver. When `kernels="vendor"` is first used,
  `src/dft/core/vendor.h` loads cuBLAS, cuFFT and cuSOLVER with cuBLASLt, cuSPARSE and
  nvJitLink. It looks first in the folders `nvidia/<library>/lib`, where NVIDIA's packages
  install them, then where the system finds them, and last in the folder of the CUDA toolkit.
  The wheels do not contain these libraries.
- With ROCm, both modules link the HIP runtime of the machine. `_dft` loads hipBLAS, hipFFT and
  hipSOLVER in the same way, from the folders of `LD_LIBRARY_PATH`, `$ROCM_PATH/lib` or
  `/opt/rocm/lib`.

**The DFT inside MDAPY itself:** `-Ccmake.define.MDAPY_DFT=ON` together with `MDAPY_CUDA=ON` or
`MDAPY_HIP=ON` builds it as `mdapy._dft`.

MDAPY takes `_dft` from the same GPU part that its calculators use
(`src/mdapy/calculators/_dft/loader.py`, based on `_gpu.py`). The tests of the DFT load it in
the same way (`tests/dft/gpu.py`) and are skipped without it.

## Style

- `ruff check .` and `ruff format --check .` must pass.
- Names that are private to a class start with two underscores, such as `self.__table`, so that
  nobody can reach them from outside by accident. Names that other modules of MDAPY use, and
  methods that subclasses override, start with one underscore. They are internal to MDAPY, but
  not to the class. Private functions and constants of a module start with one underscore as
  well.
- Immutable objects (`System`, `Box`, `Topology`) refuse new attributes and return themselves
  from `copy.copy` and `copy.deepcopy`.
- Commit messages are short English sentences that describe the change.

# Working on MDAPY

For assistants that change the code of this repository. To **use** the package, read the
skill instead: `src/mdapy/.agents/skills/mdapy/SKILL.md`.

The rules are in [Contributing](docs/about/contributing.md), and this file only says where
to look and what is easily missed. Read the parts of that page on the kind of change you make
before you start.

## Set up, test, lint

Python 3.11 or newer and a C++20 compiler.

```bash
pip install -e ".[dev,docs]"          # again after every change of C++ code
pytest tests/analysis/test_strain.py  # the tests of what you changed, while you work
pytest -n auto                        # all, once at the end; optional packages are skipped
ruff check . && ruff format --check .
mkdocs build --strict -d /tmp/site    # after a change of the documentation
```

An editable install runs the Python files of the checkout but keeps the compiled module it was
built with. A test that fails after an edit of `src/cpp/` may only need the install again.

## Where things are

| Path | Holds |
|---|---|
| `src/mdapy/` | the Python package: each module is what its name says, and its `__init__.py` lists the public names in `__all__` |
| `src/mdapy/core/` | `System`, `Box`, `Topology`, results, threads |
| `src/cpp/` | the kernels; `src/cpp/bindings/` makes them the one module `mdapy._core` |
| `src/cpp/core/` | the thread pool: `parallel_for`, `parallel_reduce` |
| `cuda12/`, `rocm6/` | the packages of the GPU part, built from the same sources |
| `tests/` | the tests, in the folders of the modules |
| `tests/api/` | the public API of each release, which the code is compared with |
| `docs/` | the documentation, English `page.md` and Chinese `page.zh.md`; navigation in `mkdocs.yml` |

To add a feature, follow one of its kind from end to end: its Python file, its kernel and
binding, its test and its page. For an analysis, `src/mdapy/analysis/_strain.py`,
`tests/analysis/test_strain.py` and `docs/analysis/atomic-strain.md`.

## Rules easily missed

- **Issue first.** A change that is not a small fix needs an issue that agrees on it; the pull
  request goes to `master`.
- **The public API only grows.** A renamed or removed name keeps working and warns:
  [Compatibility](docs/about/compatibility.md). `tests/api/test_api.py` fails otherwise.
- **Objects are immutable.** `System`, `Box`, `Topology` and results never change; functions
  return new ones, and arrays given out are read-only.
- **Threads.** Kernels never create threads or use OpenMP: `mdapy::parallel_for` or
  `mdapy::parallel_reduce`, called from Python through `mdapy::bindings::run_released`. The
  result is the same for every number of threads, and a test says so.
- **Tests show that the result is right**, from a source other than the code: analytic values,
  invariances, brute force in NumPy, finite differences, or LAMMPS and OVITO run live. Never
  compare with stored output of MDAPY or of another program, and never loosen a tolerance to
  make a test pass without knowing why it failed. Each file needs 95 % coverage.
- **Errors.** Invalid input raises an exception of `mdapy.errors` that names the argument, and
  a test checks it.
- **Units** are Å, eV, ps, amu, K and GPa everywhere: `docs/reference/units.md`.
- **Dependencies.** The package needs only what `pyproject.toml` lists; anything else is
  imported where it is used and is optional. SciPy is not a dependency.
- **Every feature has a page**, whose examples run in `tests/test_docs.py`. A changed page is
  changed in Chinese too, then stamped with `python tests/test_docs_chinese.py PAGE`. If you
  cannot write good Chinese, say so in the pull request.
- **Docstrings** (numpy style) give the meaning, exact type (`float64`, `int32`, `(N, 3)
  float64`), unit and default of inputs and outputs, no formulas and no method.
- **The skill for users** names every public function and class, with parameters and pages;
  `tests/test_skill.py` fails when one is missing from it or no longer exists. Update the
  skill in the same change as the feature or the API.
- **Names and headers.** "MDAPY" in prose, `mdapy` in code. Each source file starts with the
  notice of the MPL-2.0 that the others have. Private names: `__x` for a class alone, `_x` for
  the package.
- **Commits** are short English sentences that say what changed.

Say in the pull request what you ran, what was skipped and what you are not sure of.

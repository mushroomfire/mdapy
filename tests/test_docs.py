# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""Every Python example in the documentation must run as shown.

Code blocks of one page run in order and share variables, in a temporary
working directory, so examples may write files. A block preceded by the line
``<!-- skip-test -->`` is an illustration and is not run, but it defines what
it uses, or a comment ``# name: what it is`` says what a name stands for. A block preceded by
``<!-- script: name.py -->`` is saved under that name and run by itself, as a
reader runs a script that starts processes. A page with a line
``<!-- needs: name -->`` is skipped where the module ``name`` cannot be
imported. The files of a folder, given relative to the page by a line
``<!-- files: folder -->``, are copied into the working directory first,
as readers download them. The working directory has an empty folder
``images``, where examples save the pictures shown on their page.
"""

import ast
import builtins
import importlib
import inspect
import pkgutil
import pydoc
import re
import shutil
import subprocess
import symtable
import sys
from pathlib import Path

import conftest
import pytest

import mdapy
from mdapy.calculators import _gpu
from mdapy.errors import InvalidParameter

DOCS = Path(__file__).resolve().parents[1] / "docs"
BLOCK = re.compile(
    r"(?P<before>[^\n]*)\n```python[^\n]*\n(?P<code>.*?)\n```", re.DOTALL
)
SKIP = "<!-- skip-test -->"
SCRIPT = re.compile(r"<!-- script: ([\w.]+) -->")
NEEDS = re.compile(r"<!-- needs: ([\w.]+) -->")
FILES = re.compile(r"<!-- files: ([\w./-]+) -->")


def python_blocks(page: Path) -> list[tuple[str, str | None]]:
    """The code to run of each block, and the name of the file if it is a script."""
    blocks = []
    for match in BLOCK.finditer(page.read_text(encoding="utf-8")):
        if match["before"].strip() != SKIP:
            script = SCRIPT.fullmatch(match["before"].strip())
            blocks.append((match["code"], script[1] if script else None))
    return blocks


# the Chinese pages, page.zh.md, hold the code of the English: test_docs_chinese.py
ENGLISH = sorted(p for p in DOCS.rglob("*.md") if not p.name.endswith(".zh.md"))
PAGES = [p for p in ENGLISH if python_blocks(p)]
README = DOCS.parent / "README.md"
# the README is also the page of the package on PyPI, where only full URLs work
IN_REPOSITORY = re.compile(
    r"https://(?:raw\.githubusercontent\.com/mushroomfire/mdapy"
    r"|github\.com/mushroomfire/mdapy/blob)/master/([\w./-]+)"
)
ON_THE_SITE = re.compile(r"https://mushroomfire\.github\.io/mdapy/([\w./-]*)")


def test_the_page_for_contributors_names_what_the_tests_need():
    page = (DOCS / "about" / "contributing.md").read_text(encoding="utf-8")
    needed = set()
    for test in (DOCS.parent / "tests").rglob("*.py"):
        needed |= set(
            re.findall(r'importorskip\(\s*"(\w+)', test.read_text(encoding="utf-8"))
        )
    assert not {name for name in needed if name not in page.lower()}
    workflow = (DOCS.parent / ".github" / "workflows" / "tests.yml").read_text(
        encoding="utf-8"
    )
    packages = re.search(r"missing = \{(.*?)\}", workflow)[1]
    for package in re.findall(r"'([\w-]+)'", packages):
        assert f"`{package}`" in page and f"PKG_{package}=on" in page


def public_modules() -> list[str]:
    """The modules of mdapy with no part of their name private."""
    found = pkgutil.walk_packages(mdapy.__path__, "mdapy.")
    return ["mdapy", *(m.name for m in found if "._" not in m.name)]


def defined_names(module) -> dict[str, bool]:
    """The public functions, classes and constants that the source of a module
    defines, and whether each has a docstring; that of a constant follows it."""
    body = ast.parse(Path(module.__file__).read_text(encoding="utf-8")).body
    names = {}
    for node, after in zip(body, [*body[1:], None], strict=True):
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names[node.name] = ast.get_docstring(node) is not None
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name) and target.id.isupper():
                names[target.id] = (
                    isinstance(after, ast.Expr)
                    and isinstance(after.value, ast.Constant)
                    and isinstance(after.value.value, str)
                )
    return {name: has for name, has in names.items() if not name.startswith("_")}


def test_the_python_api_lists_every_public_name():
    # what the pages list: objects by themselves, and modules with all they
    # define, of which the pages show only what has a docstring
    listed = set()
    for page in (DOCS / "reference" / "api").rglob("*.md"):
        for path in re.findall(r"^::: (\S+)", page.read_text("utf-8"), re.M):
            item = pydoc.locate(path)
            assert item is not None, f"{page.name} lists {path}, which does not exist"
            listed.add((path.rpartition(".")[2], id(item)))
            if inspect.ismodule(item):
                for name, has_docstring in defined_names(item).items():
                    if has_docstring:
                        listed.add((name, id(getattr(item, name))))
    modules = public_modules()
    assert {"mdapy.io", "mdapy.properties.electronic"} <= set(modules)
    missing = []
    for path in modules:
        module = importlib.import_module(path)
        for name in getattr(module, "__all__", defined_names(module)):
            item = getattr(module, name)
            if name.startswith("_") or inspect.ismodule(item):
                continue
            if (name, id(item)) not in listed:
                missing.append(f"{path}.{name}")
    assert not missing


def test_docstrings_have_no_roles_of_sphinx():
    # the API pages are Markdown: :meth:`sort` would show as it is written
    role = re.compile(r":(?:meth|func|class|data|attr|mod|exc|obj|ref):`")
    for path in sorted((DOCS.parent / "src" / "mdapy").rglob("*.py")):
        assert not role.search(path.read_text(encoding="utf-8")), path


def test_tables_and_docstrings_give_exact_types():
    bare = re.compile(r"\b(ints?|floats?|f64|numpy\.ndarray)\b|\) array\b")
    found = []
    for path in ENGLISH:
        if path.name == "ackland-jones.md":  # its column Type is the structure found
            continue
        column = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("|"):
                column = None
                continue
            cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip("| "))]
            if "Type" in cells:
                column = cells.index("Type")
            elif (
                column is not None
                and len(cells) > column
                and bare.search(cells[column])
            ):
                found.append(f"{path.name}: {line[:70]}")
    parameter = re.compile(r"^\s+[\w*]+(?:, [\w*]+)* : .*\b(?:ints?|floats?)\b")
    for path in sorted((DOCS.parent / "src" / "mdapy").rglob("*.py")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if parameter.match(line):
                found.append(f"{path.name}: {line.strip()[:70]}")
    assert not found, "\n".join(found)


def test_a_lammps_without_a_package_is_recognized():
    error = Exception(
        "Unrecognized compute style 'adf' is part of the EXTRA-COMPUTE package "
        "which is not enabled in this LAMMPS binary."
    )
    assert conftest.lammps_package_missing(error) == "EXTRA-COMPUTE"
    assert conftest.lammps_package_missing(Exception("an atom is lost")) is None


def test_pages_with_examples_are_found():
    assert DOCS.is_dir()
    assert any(p.name == "box.md" for p in PAGES)


def test_the_gallery_of_the_readme_links_each_picture_to_its_page():
    gallery = re.findall(
        r'<a href="https://mushroomfire\.github\.io/mdapy/([\w./-]*)"><img [^>]*'
        r'src="https://raw\.githubusercontent\.com/mushroomfire/mdapy/master/([\w./-]+)"',
        README.read_text(encoding="utf-8"),
    )
    assert len(gallery) > 20
    for page, picture in gallery:
        assert (DOCS / f"{page.rstrip('/')}.md").exists(), page
        assert (README.parent / picture).exists(), picture


def openings() -> dict[str, list[str]]:
    """The pages below each opening, the index.md of a tab of mkdocs.yml."""
    navigation = (DOCS.parent / "mkdocs.yml").read_text(encoding="utf-8")
    navigation = navigation.split("\nnav:\n")[1]
    parts = {}
    for tab in re.split(r"^  - ", navigation, flags=re.MULTILINE)[1:]:
        opening = re.search(r"^ {6}- ([\w-]+/index\.md)$", tab, flags=re.MULTILINE)
        if opening:
            pages = re.findall(r"[\w./-]+\.md$", tab, flags=re.MULTILINE)
            parts[opening[1]] = [page for page in pages if page != opening[1]]
    return parts


@pytest.mark.parametrize(("opening", "pages"), openings().items())
def test_every_page_of_a_part_is_linked_from_its_opening(opening, pages):
    text = (DOCS / opening).read_text(encoding="utf-8")
    folder = (DOCS / opening).parent
    links = re.findall(r"\]\(([\w./-]+\.md)(?:#[\w-]+)?\)", text)
    linked = {(folder / link).resolve() for link in links}
    assert pages
    assert [page for page in pages if (DOCS / page).resolve() not in linked] == []


def test_the_number_of_analyses_the_front_pages_name():
    """More than 50: the classes of mdapy.analysis and mdapy.identify that compute."""
    classes = {
        thing
        for module in ("mdapy.analysis", "mdapy.identify")
        for name in importlib.import_module(module).__all__
        if inspect.isclass(thing := getattr(sys.modules[module], name))
        and hasattr(thing, "compute")
    }
    for page in (README, DOCS / "index.md"):
        named = re.search(r"More than (\d+)", page.read_text(encoding="utf-8"))
        assert named and len(classes) > int(named[1]), page.name


def test_the_files_the_readme_points_to_exist():
    paths = IN_REPOSITORY.findall(README.read_text(encoding="utf-8"))
    assert paths
    assert not [path for path in paths if not (README.parent / path).exists()]
    pages = ON_THE_SITE.findall(README.read_text(encoding="utf-8"))
    assert pages
    assert not [
        page
        for page in pages
        if not (DOCS / f"{page.rstrip('/') or 'index'}.md").exists()
        and not (DOCS / page / "index.md").exists()
    ]


# names that stand for the reader's own structure or calculator in an example
STAND_INS = {"system", "cell", "slab", "crystal", "potential", "frames"}
# a comment "# name: what it is" (or "# a, b and c: ...") says what a name stands for
INTRODUCED = re.compile(r"^\s*([A-Za-z_]\w*(?:\s*(?:,|\band\b)\s*[A-Za-z_]\w*)*)\s*:")


def free_names(table: symtable.SymbolTable) -> set[str]:
    """Names a block reads that neither it nor Python defines."""
    names = set()
    for symbol in table.get_symbols():
        if table.get_type() == "module":
            if symbol.is_referenced() and not symbol.is_assigned():
                names.add(symbol.get_name())
        elif symbol.is_global() and symbol.is_referenced():
            names.add(symbol.get_name())
    for child in table.get_children():
        names |= free_names(child)
    return names


def test_examples_define_what_they_use():
    # skipped blocks are not run: this finds the names they use that no block
    # before them defines, as an import lost when a page was split
    known = set(dir(builtins)) | STAND_INS
    missing = []
    for page in ENGLISH:
        text = page.read_text(encoding="utf-8")
        defined: set[str] = set()
        for match in BLOCK.finditer(text):
            line = text[: match.start("code")].count("\n") + 1
            table = symtable.symtable(match["code"], str(page), "exec")
            own = {
                s.get_name()
                for s in table.get_symbols()
                if s.is_assigned() or s.is_imported()
            }
            for comment in re.findall(r"#([^\n]*)", match["code"]):
                for part in comment.split(";"):
                    if introduced := INTRODUCED.match(part):
                        own |= set(re.findall(r"\w+", introduced[1])) - {"and"}
            script = SCRIPT.fullmatch(match["before"].strip())
            before = set() if script else defined
            for name in sorted(free_names(table) - own - before - known):
                missing.append(f"{page.relative_to(DOCS)}:{line}: {name}")
            if not script:
                defined |= own
    assert not missing, "\n".join(missing)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_examples_run(page, tmp_path, monkeypatch):
    for module in NEEDS.findall(page.read_text(encoding="utf-8")):
        if module == "gpu":  # the GPU part of MDAPY, and a GPU
            try:
                _gpu.cuda()
            except InvalidParameter as error:
                pytest.skip(str(error))
        else:
            pytest.importorskip(module)
    for folder in FILES.findall(page.read_text(encoding="utf-8")):
        shutil.copytree(page.parent / folder, tmp_path, dirs_exist_ok=True)
    (tmp_path / "images").mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    try:
        for i, (code, script) in enumerate(python_blocks(page)):
            if script is not None:
                Path(script).write_text(code, encoding="utf-8")
                done = subprocess.run(
                    [sys.executable, script], capture_output=True, text=True
                )
                assert done.returncode == 0, f"{script} failed:\n{done.stderr}"
                continue
            try:
                exec(compile(code, f"{page.name}[block {i}]", "exec"), namespace)
            except Exception as exc:  # pragma: no cover - only reached on failure
                pytest.fail(
                    f"{page.relative_to(DOCS)} block {i} failed: {exc!r}\n{code}"
                )
    finally:
        # the figures a page leaves open, which matplotlib warns about
        if "matplotlib.pyplot" in sys.modules:
            sys.modules["matplotlib.pyplot"].close("all")

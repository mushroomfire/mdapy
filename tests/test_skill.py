# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""What the documentation for AI assistants says is true.

The skill in ``src/mdapy/.agents/skills/mdapy`` is read by assistants instead of the
documentation, so nothing in it may be wrong: its examples run, the functions,
parameters and pages it names exist, and each mistake it warns of is still one. The
same for the names of files in ``AGENTS.md``, and for the hook that writes ``llms.txt``.
"""

import ast
import builtins
import importlib
import importlib.util
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import mdapy as mp
from mdapy.analysis import RadialDistributionFunction
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.core import Result
from mdapy.errors import MdapyError
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read, write
from mdapy.properties.defects import stacking_fault_energy
from mdapy.simulation import MolecularDynamics, minimize
from mdapy.visualization import plot

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
INSIDE = Path(".agents/skills/mdapy")
SKILL = ROOT / "src" / "mdapy" / INSIDE
FILES = [SKILL / "SKILL.md", *sorted((SKILL / "references").glob("*.md"))]
BLOCK = re.compile(r"([^\n]*)\n```python\n(.*?)\n```", re.DOTALL)
MODULES = [
    "mdapy",
    "mdapy.errors",
    *(
        f"mdapy.{name}"
        for name in (
            "io build transform identify analysis analysis.atom_probe "
            "analysis.microscopy analysis.xray neighbor core calculators "
            "calculators.testing elements simulation simulation.controls "
            "simulation.monte_carlo simulation.ion_ranges simulation.rate_theory "
            "properties.defects properties.elastic "
            "properties.electronic properties.magnetism properties.phonons "
            "properties.transport properties.thermodynamics mlip mlip.checks "
            "fitting visualization interop"
        ).split()
    ),
]
each_file = pytest.mark.parametrize("path", FILES, ids=lambda path: path.stem)


def public() -> dict[str, object]:
    """Every public name of MDAPY, and the names the skill gives to instances."""
    names = {"mp": mp, "mdapy": mp, "plot": plot}
    for module in map(importlib.import_module, MODULES):
        for name in getattr(module, "__all__", vars(module)):
            names[name] = getattr(module, name)
    system = build_crystal("fcc", 3.615, elements="Cu")
    instances = {"system": system, "frame": system, "md": MolecularDynamics}
    return names | instances


PUBLIC = public()
KNOWN = PUBLIC.keys() | set(dir(builtins))
KNOWN |= {m for thing in PUBLIC.values() if inspect.isclass(thing) for m in dir(thing)}
GONE = {"system.data"}  # what the text says is of 1.x


def wrong_calls(code: str, names: dict[str, object]) -> list[str]:
    """What the calls of a code name that MDAPY does not have."""
    wrong = []
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module.startswith("mdapy"):
            module = importlib.import_module(node.module)
            wrong += [n.name for n in node.names if not hasattr(module, n.name)]
    for node in ast.walk(tree):
        chain, target = [], node.func if isinstance(node, ast.Call) else node
        while isinstance(target, ast.Attribute):
            chain.insert(0, target.attr)
            target = target.value
        if not isinstance(target, ast.Name) or target.id not in names:
            continue
        thing = names[target.id]
        for name in chain:
            if not hasattr(thing, name):
                wrong.append(f"{target.id}.{'.'.join(chain)}")
                break
            thing = getattr(thing, name)
        else:
            if isinstance(node, ast.Call) and callable(thing):
                parameters = inspect.signature(thing).parameters.values()
                if not any(p.kind == p.VAR_KEYWORD for p in parameters):
                    known = {p.name for p in parameters}
                    given = {k.arg for k in node.keywords if k.arg}
                    wrong += [f"{ast.unparse(node)}: {k}" for k in given - known]
    return wrong


def code_spans(path: Path) -> list[str]:
    """The code in the text and the tables, but the first column of that of 1.x."""
    text = BLOCK.sub("", path.read_text(encoding="utf-8"))
    old = re.search(r"\| 1\.x \|.*?\n\n", text, re.DOTALL)
    if old:
        new = [row.split(" | ", 1)[1] for row in old[0].splitlines() if " | " in row]
        text = text.replace(old[0], "\n".join(new) + "\n\n")
    return [" ".join(span.split()) for span in re.findall(r"`([^`]+)`", text)]


def test_the_skill_follows_the_specification():
    # https://agentskills.io/specification; its body is loaded whole
    text = FILES[0].read_text(encoding="utf-8")
    head = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)[1]
    assert re.search(r"^name: mdapy$", head, re.MULTILINE)  # as the folder
    description = re.search(r"^description: >-\n((?:  .*\n)+)", head, re.MULTILINE)[1]
    assert 200 < len(" ".join(description.split())) <= 1024
    assert text.count("\n") < 500
    assert len(text) < 15000  # some 5000 tokens
    for path in FILES[1:]:
        assert path.read_text(encoding="utf-8").count("\n") < 150, path.name


@each_file
def test_examples_of_the_skill_run(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    blocks = BLOCK.findall(path.read_text(encoding="utf-8"))
    assert blocks
    for before, code in blocks:
        if before.strip() != "<!-- skip-test -->":
            exec(compile(code, path.name, "exec"), namespace)


@each_file
def test_examples_of_the_skill_name_what_exists(path):
    # also those that do not run here, as they need a GPU or a model
    codes = [code for _, code in BLOCK.findall(path.read_text(encoding="utf-8"))]
    own = {  # the variables of the examples, some of the name of a function
        node.id
        for code in codes
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    names = {name: thing for name, thing in PUBLIC.items() if name not in own}
    for code in codes:
        assert wrong_calls(code, names) == []


@each_file
def test_the_text_of_the_skill_names_what_exists(path):
    found = 0
    for span in code_spans(path):
        if re.fullmatch(r"[A-Z]\w+[a-z]\w*", span):  # a class, such as PlanarFaults
            assert span in KNOWN, span
        if re.match(r"[A-Za-z_][\w.]*[\w)]$|[A-Za-z_][\w.]*\(", span):
            try:
                assert not set(wrong_calls(span, PUBLIC)) - GONE
            except SyntaxError:
                continue
            called = re.match(r"([A-Za-z_]\w*)\(", span)
            assert not called or called[1] in KNOWN, span
            found += 1
    assert found


@each_file
def test_the_pages_the_skill_names_exist(path):
    text = path.read_text(encoding="utf-8")
    pages = [span for span in code_spans(path) if re.fullmatch(r"[\w./-]+\.md", span)]
    assert pages
    assert [page for page in pages if not (DOCS / page).exists()] == []
    links = re.findall(r"\]\(([^)#]+\.md)\)", text)
    assert [link for link in links if not (path.parent / link).exists()] == []
    for page in re.findall(r"io/mdapy/latest/([\w/-]+)/", text):
        assert (DOCS / f"{page}.md").exists(), page


# functions and classes that need no mention, each with the reason; the classes of
# results are exempt by the rule of the test
UNNAMED: tuple[str, ...] = ()


def test_the_skill_names_every_function_and_class():
    # a name counts only in code, as many are words of English too; the classes of
    # results, which the function that returns them stands for, are exempt
    code = []
    for path in FILES:
        text = path.read_text(encoding="utf-8")
        code += [c for _, c in BLOCK.findall(text)] + code_spans(path)
    named = set(re.findall(r"\w+", " ".join(code))) | set(UNNAMED)
    missing = []
    for module in map(importlib.import_module, MODULES):
        for name in getattr(module, "__all__", ()):
            thing = getattr(module, name)
            result = inspect.isclass(thing) and issubclass(thing, Result)
            if (inspect.isclass(thing) or inspect.isroutine(thing)) and not result:
                if name not in named:
                    missing.append(f"{module.__name__}.{name}")
    assert not missing, (
        f"not named in the skill {SKILL.relative_to(ROOT)}; add each to the "
        f"reference file of its topic: {', '.join(missing)}"
    )


def test_every_reference_of_the_skill_is_linked():
    text = FILES[0].read_text(encoding="utf-8")
    assert len(FILES) > 5
    for path in FILES[1:]:
        assert f"](references/{path.name})" in text


@pytest.fixture(scope="module")
def copper():
    return build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))


@pytest.fixture(scope="module")
def potential():
    return EAM.zhou(["Cu"])


def test_the_calls_of_1x_fail(copper, potential, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write("a.dump", copper)
    text = FILES[0].read_text(encoding="utf-8")
    rows = re.search(r"\| 1\.x \|.*?\n\n", text, re.DOTALL)[0].splitlines()[2:]
    tried = 0
    for call in re.findall(
        r"`([^`]+)`", " ".join(r.split(" | ")[0] for r in rows if r)
    ):
        if call.endswith(("=", "*")):  # a parameter, or a pattern of names
            continue
        names = {
            "mp": mp,
            "system": copper,
            "potential": potential,
            "x": np.zeros((1, 3)),
        }
        with pytest.raises((AttributeError, TypeError, MdapyError)):
            exec(call, names)
        tried += 1
    assert tried > 8


@pytest.mark.filterwarnings("ignore::UserWarning")  # a mistake may come with a warning
def test_the_mistakes_of_the_skill_still_run(copper, potential, tmp_path):
    """Where one of these fails, MDAPY has become better: take it out of the skill."""
    result = potential.compute(copper, ("energy", "forces", "virial"))
    assert result.stress.shape == result.virial.shape == (3, 3)
    rdf = RadialDistributionFunction(5.0).compute(copper)
    assert copper.with_columns(rdf).table.columns == copper.table.columns
    with MolecularDynamics(copper, potential) as md:
        md.run(200, ensemble="nvt", temperature=300)
        assert md.thermo["temperature"][-1] < 1e-10
        assert np.stack(md.thermo["stress"].to_numpy()).shape[1] == 6
    pushed = copper.with_columns(
        positions=copper["positions"]
        + np.random.default_rng(0).normal(0, 0.1, (108, 3))
    )
    assert not minimize(pushed, potential, max_steps=1).converged
    assert set(build_crystal("fcc", 3.615)["element"]) == {"X"}
    dump = tmp_path / "types.dump"
    write(dump, copper.drop("element").with_columns(type=1))
    with pytest.raises(MdapyError, match="element"):
        potential.compute(read(dump))
    potential.compute(read(dump, elements=["Cu"]))
    assert CommonNeighborAnalysis().compute(copper).structure.dtype.kind == "i"


def test_the_fault_vector_of_the_skill(potential):
    layers = build_crystal(
        "fcc",
        3.615,
        elements="Cu",
        orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
        repeat=(1, 1, 4),
    )
    step = 3.615 / np.sqrt(6)
    right, wrong = (
        stacking_fault_energy(layers, potential, [s * step, 0, 0], points=2).energy[-1]
        for s in (1, -1)
    )
    assert 15 < wrong / right < 30  # "some twenty times higher"


def test_the_energy_of_a_fault_drifts_with_the_potential_of_zhou(potential):
    crystal = build_crystal("fcc", 3.6, elements="Cu")
    crystal = minimize(crystal, potential, cell="full", max_stress=1e-4).system
    a = crystal.box.lengths[0]
    energies = []
    for layers in (6, 14, 30):
        crystal = build_crystal(
            "fcc",
            a,
            elements="Cu",
            orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
            repeat=(1, 1, layers),
        )
        slip = [a / np.sqrt(6), 0, 0]
        fault = stacking_fault_energy(crystal, potential, slip, points=2)
        energies.append(1000 * fault.energy[-1])
    assert energies == pytest.approx([24.5, 22.2, 20.0], abs=0.1)  # as the skill says


def test_the_skill_is_in_the_installed_package():
    package = Path(mp.__file__).parent
    if package.name == "mdapy" and package.parent.name == "src":
        pytest.skip("an editable install: the package is the checkout itself")
    for path in FILES:
        inside = package / INSIDE / path.relative_to(SKILL)
        assert inside.read_bytes() == path.read_bytes()


def test_the_files_agents_md_names_exist():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    paths = re.findall(r"`((?:src|tests|docs|cuda12|rocm6|\.github)/[\w./-]*)`", text)
    assert len(paths) > 10
    assert [path for path in paths if not (ROOT / path).exists()] == []
    links = re.findall(r"\]\(([\w./-]+\.md)(?:#[\w-]+)?\)", text)
    assert links
    assert [link for link in links if not (ROOT / link).exists()] == []


@pytest.fixture
def hook():
    spec = importlib.util.spec_from_file_location(
        "llms_txt", DOCS / "overrides" / "llms_txt.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_llms_txt_lists_the_pages_of_the_navigation(hook, tmp_path):
    def page(title, uri):
        file = SimpleNamespace(
            src_uri=uri, abs_src_path=str(DOCS / uri), url=uri.removesuffix(".md") + "/"
        )
        return SimpleNamespace(is_page=True, is_section=False, title=title, file=file)

    def section(title, *children):
        return SimpleNamespace(
            is_page=False, is_section=True, title=title, children=children
        )

    nav = SimpleNamespace(
        items=[
            section(
                "Analysis",
                page(None, "analysis/index.md"),
                section("Order", page("RDF", "analysis/rdf.md")),
            ),
            section("Reference", page("Builder", "reference/api/build.md")),
        ]
    )
    config = SimpleNamespace(
        theme={"language": "en"},
        site_name="MDAPY",
        site_description="A toolkit",
        site_url="https://example.org/mdapy/2.4",  # as mike gives it
        site_dir=str(tmp_path),
    )
    hook.on_nav(nav, config, None)
    chinese = SimpleNamespace(**vars(config) | {"theme": {"language": "zh"}})
    hook.on_nav(SimpleNamespace(items=[]), chinese, None)  # leaves the English one
    hook.on_post_build(chinese)
    assert not (tmp_path / "llms.txt").exists()
    hook.on_post_build(config)

    lines = (tmp_path / "llms.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# MDAPY" and lines[2] == "> A toolkit"
    assert [line for line in lines if line.startswith("## ")] == [
        "## Analysis",
        "## Analysis: Order",
        "## Reference",
    ]
    rdf = "- [RDF](https://example.org/mdapy/2.4/analysis/rdf.md): "
    assert any(line.startswith(rdf) and len(line) > len(rdf) + 20 for line in lines)
    assert any("(https://example.org/mdapy/2.4/analysis/index.md)" in x for x in lines)
    # the Python API has no text of its own: its HTML
    assert any(
        "(https://example.org/mdapy/2.4/reference/api/build/)" in x for x in lines
    )
    copied = tmp_path / "analysis" / "rdf.md"
    assert copied.read_bytes() == (DOCS / "analysis" / "rdf.md").read_bytes()
    assert not (tmp_path / "reference").exists()


def test_the_first_sentence_of_a_page(hook):
    page = (
        "<!-- needs: gpu -->\n# Title\n\n| a |\n\nIt **reads** [a\nfile](io.md). More."
    )
    assert hook.first_sentence(page) == "It reads a file."
    assert hook.first_sentence("# Title\n\n::: mdapy.io") == ""
    assert len(hook.first_sentence("word " * 200)) <= 160

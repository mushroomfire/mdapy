# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""The Chinese documentation says what the English says.

``page.zh.md`` beside ``page.md`` is its Chinese, ``README.zh-CN.md`` that of the
README. Each ends with the hash of the English text it was translated from, so that a
change of the English fails here until the Chinese follows. The code, but for its
comments, the formulas, the links, the pictures and the anchors of the headings are
those of the English.

After the Chinese was brought up to date, ``python tests/test_docs_chinese.py PAGE...``
writes the hash into the pages named, English or Chinese.
"""

import hashlib
import io
import re
import sys
import tokenize
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
STAMP = re.compile(r"\n<!-- translated from ([0-9a-f]{12}) -->\n\Z")
FENCE = re.compile(
    r"^(?P<indent> *)```(?P<kind>[^\n]*)\n(?P<code>.*?)^(?P=indent)```", re.M | re.S
)
HEADING = re.compile(r"^(#{1,6}) +(.+?)(?: *\{ *#([\w-]+)[^}]*\})?$", re.M)


def chinese_of(page: Path) -> Path:
    if page == ROOT / "README.md":
        return ROOT / "README.zh-CN.md"
    return page.with_name(f"{page.stem}.zh.md")


def english_of(page: Path) -> Path:
    if page.name == "README.zh-CN.md":
        return ROOT / "README.md"
    return page.with_name(page.name.removesuffix(".zh.md") + ".md")


CHINESE = [p for p in [ROOT / "README.zh-CN.md"] if p.exists()]
CHINESE += sorted(DOCS.rglob("*.zh.md"))


def read(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def digest(english: Path) -> str:
    return hashlib.sha256(read(english).encode()).hexdigest()[:12]


def without_comments(code: str) -> list[str]:
    """The tokens of Python code but its comments."""
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE}
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    return [token.string for token in tokens if token.type not in skip]


def code_of(text: str) -> list[object]:
    """Each fenced block; of a mermaid diagram, whose words are translated, the kind."""
    blocks: list[object] = []
    for match in FENCE.finditer(text):
        kind, code = match["kind"].strip(), match["code"]
        if kind.startswith("python"):
            blocks.append(
                without_comments(re.sub(f"^{match['indent']}", "", code, flags=re.M))
            )
        elif kind == "bash":
            lines = (
                re.sub(r"(^|\s)#.*", "", line).strip() for line in code.splitlines()
            )
            blocks.append([line for line in lines if line])
        else:
            blocks.append(kind if kind == "mermaid" else code)
    return blocks


def slug(title: str) -> str:
    """The anchor MkDocs gives a heading."""
    title = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", title)
    title = re.sub(r"<[^>]+>|&\w+;", "", title)
    title = title.encode("ascii", "ignore").decode()
    return re.sub(r"[-\s]+", "-", re.sub(r"[^\w\s-]", "", title).strip().lower())


def headings(text: str, english: bool) -> list[tuple[int, str]]:
    """The level and the anchor of each heading below the title."""
    found, seen = [], Counter()
    for level, title, anchor in HEADING.findall(FENCE.sub("", text)):
        name = anchor or slug(title) if english else anchor
        if english and not anchor:
            seen[name] += 1
            if seen[name] > 1:
                name += f"_{seen[name] - 1}"
        if len(level) > 1:
            found.append((len(level), name))
    return found


def pieces(text: str) -> dict[str, Counter]:
    """What a translation keeps as it is, and how often each piece comes."""
    prose = FENCE.sub("", text)
    prose = re.sub(r"<!-- translated from .*", "", prose)
    code = re.findall(r"(?<!`)`([^`]+)`(?!`)", prose)
    return {
        "links": Counter(
            re.findall(r"\]\(([^)\s]+)", prose)
            + re.findall(r"(?:href|src|srcset)=\"([^\"]+)\"", prose)
        ),
        "code": Counter(" ".join(c.split()) for c in code),
        "formulas": Counter(
            " ".join(formula.split())  # a line may break within one
            for formula in re.findall(
                r"\$\$.+?\$\$|\$(?:[^$\n]|\n(?!\n))+\$",
                re.sub(r"`[^`\n]+`", "", prose),
                re.S,
            )
        ),
        "directives": Counter(re.findall(r"<!--.*?-->|^:::.*$", prose, re.S | re.M)),
    }


@pytest.mark.parametrize("page", CHINESE, ids=lambda p: str(p.relative_to(ROOT)))
def test_the_chinese_page_is_that_of_the_english(page):
    english, text = english_of(page), read(page)
    assert english.exists(), f"{page.name} has no English page"
    original = read(english)
    assert code_of(text) == code_of(original)
    if page.name != "README.zh-CN.md":  # its headings have the anchors of GitHub
        assert headings(text, False) == headings(original, True)
        expected, found = pieces(original), pieces(text)
        for kind, counts in expected.items():
            assert found[kind] == counts, (
                f"{kind}: missing {counts - found[kind]}, added {found[kind] - counts}"
            )
    stamp = STAMP.search(text)
    assert stamp, f"{page.name} does not end with the hash of its English"
    assert stamp[1] == digest(english), (
        f"{english.name} changed after {page.name}: bring the Chinese up to date, then "
        f"run python tests/test_docs_chinese.py {page.relative_to(ROOT)}"
    )


def test_every_title_of_the_navigation_has_a_chinese_one():
    text = read(ROOT / "mkdocs.yml")
    navigation = text.split("\nnav:\n")[1]
    titles = set(
        re.findall(r"^ *- ([^\n]+?):(?: [\w./-]+\.md\b.*)?$", navigation, re.M)
    )
    block = re.match(r"(?: {12}.*\n)+", text.split("nav_translations:\n")[1])[0]
    chinese = dict(re.findall(r'^ {12}"?([^"\n]+?)"?: +(\S.*)$', block, re.M))
    assert len(titles) > 300
    assert not titles - set(chinese)
    assert not set(chinese) - titles


if __name__ == "__main__":
    for name in sys.argv[1:]:
        page = Path(name).resolve()
        if not page.name.endswith((".zh.md", ".zh-CN.md")):
            page = chinese_of(page)
        body = STAMP.sub("", read(page)).rstrip("\n")
        line = f"<!-- translated from {digest(english_of(page))} -->"
        page.write_text(f"{body}\n\n{line}\n", encoding="utf-8")

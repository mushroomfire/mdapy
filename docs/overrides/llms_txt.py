# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""A hook of MkDocs that writes llms.txt, the documentation for AI assistants.

llms.txt (https://llmstxt.org) at the root of the site lists every page of the
navigation with its first sentence. It links the Markdown of the pages, which this hook
puts beside their HTML at the same relative paths, so that the links and pictures in it
stay valid. The pages of the Python API are made from docstrings, so their HTML is
linked. Everything is of the English site.
"""

import re
import shutil
import textwrap
from pathlib import Path

INTRODUCTION = """\
MDAPY 2.x has another API than 1.x: code written for 1.x does not run. An AI assistant
finds a skill inside the installed package, `mdapy/.agents/skills/mdapy/SKILL.md`; read
it first. The links below are the Markdown of the pages."""

SKIPPED = ("#", "|", "!", "<", "```", "- ", "* ", "$$", ":::", "???", "---")

_navigation = None


def first_sentence(markdown: str, width: int = 160) -> str:
    """The first sentence of the first paragraph, shortened, without its Markdown."""
    text = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL)
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if not paragraph or paragraph.startswith(SKIPPED):
            continue
        paragraph = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", paragraph)
        paragraph = re.sub(r"</?\w[^>]*>|\*\*", "", paragraph)
        sentence = re.split(r"(?<=[.!?])\s+(?=[A-Z`])", paragraph)[0]
        return textwrap.shorten(sentence, width, placeholder=" ...")
    return ""


def is_generated(markdown: str) -> bool:
    """Whether the page is made from docstrings, as those of the Python API."""
    return re.search(r"^::: ", markdown, flags=re.MULTILINE) is not None


def write_llms_txt(items, *, name: str, description: str, url: str, site: Path) -> None:
    """Writes llms.txt and the Markdown of the pages into the folder of the site."""
    url = url.rstrip("/") + "/"
    lines = [f"# {name}", "", f"> {description}", "", INTRODUCTION]

    def add(items, chapters):
        listed = False
        for item in items:
            if item.is_page:
                source = Path(item.file.abs_src_path)
                markdown = source.read_text(encoding="utf-8")
                if is_generated(markdown):
                    link = item.file.url
                else:
                    link = item.file.src_uri
                    copy = site / link
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, copy)
                if not listed:
                    lines.extend(["", f"## {': '.join(chapters) or name}", ""])
                    listed = True
                note = first_sentence(markdown)
                title = item.title or "Overview"
                lines.append(
                    f"- [{title}]({url}{link})" + (f": {note}" if note else "")
                )
            elif item.is_section:
                add(item.children, [*chapters, item.title])
                listed = False

    add(items, [])
    (site / "llms.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def on_nav(nav, config, files):
    global _navigation
    if config.theme["language"] == "en":  # the Chinese site is built after it
        _navigation = nav


def on_post_build(config):
    if config.theme["language"] == "en":
        write_llms_txt(
            _navigation.items,
            name=config.site_name,
            description=config.site_description,
            url=config.site_url,
            site=Path(config.site_dir),
        )

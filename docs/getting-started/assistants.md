# Using AI assistants

An assistant that writes code, such as Claude Code, Codex, Cursor or GitHub Copilot, often
recalls MDAPY 1.x, whose calls no longer exist. MDAPY therefore brings a *skill*: a short text
for assistants with the ideas of MDAPY 2.x, which function does what, and the mistakes to avoid.

## Give the skill to your assistant { #install }

The skill is in the installed package, so it always describes the version you have. Copy it
into the folder of your project where your assistant looks for skills:

```python
import shutil
from pathlib import Path

import mdapy as mp

skill = Path(mp.__file__).parent / ".agents" / "skills" / "mdapy"
# Claude Code
shutil.copytree(skill, ".claude/skills/mdapy", dirs_exist_ok=True)
# Codex, Cursor, GitHub Copilot and others
shutil.copytree(skill, ".agents/skills/mdapy", dirs_exist_ok=True)
```

One of the two is enough. In your home folder, `~/.claude/skills/mdapy` or
`~/.agents/skills/mdapy`, it serves all your projects. Copy it again after you update MDAPY,
and start a new session of the assistant.

In a project with a `pyproject.toml` that names `mdapy`,
[library-skills](https://library-skills.io) does the same for every package that brings a skill:
`uvx library-skills`, or `uvx library-skills --claude` for Claude Code.

An assistant that has no skills but can read files needs one sentence: "Before you use `mdapy`,
read `.agents/skills/mdapy/SKILL.md` in the folder of the installed package."

## Ask

Say what you want to know, and what the assistant cannot know: which atom type is which element,
which potential to take, the time between two frames. For example:

> With MDAPY, read `anneal.dump`; type 1 is Ni, type 2 is Al. How do the number and the mean
> size of the grains change with time? Plot both and save the numbers. The frames are 10 ps
> apart.

The assistant takes up the skill by itself when a task is about MDAPY. If it does not, name it:
`/mdapy` in Claude Code, `$mdapy` in Codex.

## Check what it gives you { #check }

The skill prevents wrong calls. It cannot tell whether a result is right, and a script that runs
may still be wrong. Look at least at:

- **the potential**: is it made for your elements, and for this property?
- **the size and the length of the run**: does the result stay the same in a larger cell, or in a
  longer run?
- **the cutoff and the k-points** of a [DFT](../dft/convergence.md): are they converged for the
  quantity you want?
- **a known value**: does the same script give the lattice constant, or an energy you know?

Ask the assistant for these checks too; the skill tells it how to do them.

## The documentation for assistants { #llms-txt }

[llms.txt](https://mushroomfire.github.io/mdapy/latest/llms.txt) lists every page of this
documentation in one line, with a link to its Markdown, for assistants that read the web but
have no skill.

An assistant that changes the code of MDAPY itself reads
[AGENTS.md](https://github.com/mushroomfire/mdapy/blob/master/AGENTS.md) in the repository; the
rules are those of [Contributing](../about/contributing.md).

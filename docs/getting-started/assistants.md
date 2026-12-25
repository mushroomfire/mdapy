# Using AI assistants

Assistants that write code, such as Claude Code, Codex, Cursor and GitHub Copilot, often write
for MDAPY 1.x, whose functions no longer exist. To help them, MDAPY comes with a *skill*, a short
text written for assistants. It explains the ideas of MDAPY 2.x, says which function to use for
which task, and warns of common mistakes.

## Give the skill to your assistant { #install }

The skill is part of the installed package, so it always describes the version you have. Your
assistant looks for skills in a folder of your project, and you copy the skill there:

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

You need only the line for your own assistant. If you want the skill in all your projects, copy
it to your home folder instead, to `~/.claude/skills/mdapy` or `~/.agents/skills/mdapy`. After an
update of MDAPY, copy it again and start a new session of the assistant.

If your project has a `pyproject.toml` that lists `mdapy`, you can also use
[library-skills](https://library-skills.io), which installs the skills of all your packages at
once. Run `uvx library-skills`, or `uvx library-skills --claude` for Claude Code.

Some assistants have no skills but can read files. Tell them: "Before you use `mdapy`, read
`.agents/skills/mdapy/SKILL.md` in the folder of the installed package."

## Ask a question { #ask }

Say what you want to know, and add what the assistant cannot find out by itself, for example
which atom type is which element, which potential to use, or how much time lies between two frames:

> With MDAPY, read `anneal.dump`. Type 1 is Ni and type 2 is Al, and the frames are 10 ps apart.
> How do the number and the mean size of the grains change with time? Plot both and save the
> numbers.

The assistant should use the skill by itself when a task is about MDAPY. If it does not, name the
skill in your question: `/mdapy` in Claude Code, `$mdapy` in Codex.

## Check the result { #check }

The skill helps the assistant to call MDAPY correctly, but a script that runs can still compute
the wrong thing. Before you use a result, ask yourself:

- Was the potential made for your elements, and for the property you compute?
- Does the result stay the same in a larger cell and in a longer simulation?
- In a DFT calculation, are the [cutoff and the k-points](../dft/convergence.md) converged for this
  quantity?
- Does the same script reproduce a value you know, such as the lattice constant?

You can ask the assistant to do these checks, because the skill explains them.

## The documentation for assistants { #llms-txt }

An assistant without the skill can still read this documentation on the web. The file
[llms.txt](https://mushroomfire.github.io/mdapy/latest/llms.txt) lists all pages, one line each,
with links to their Markdown text.

If you want an assistant to change the code of MDAPY itself, let it read
[AGENTS.md](https://github.com/mushroomfire/mdapy/blob/master/AGENTS.md) in the repository first.
It summarizes the rules of [Contributing](../about/contributing.md).

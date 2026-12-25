# 使用 AI 助手

让 Claude Code、Codex、Cursor、GitHub Copilot 这类助手写 MDAPY 的代码，它们常常按 1.x 的用法来写，而那些函数早就没有了。为此，MDAPY 自带了一份*技能*（skill），这是专门写给助手看的短文，介绍 MDAPY 2.x 的基本思路，说明什么任务该用哪个函数，并提醒常见的错误。

## 把技能交给助手 { #install }

技能随 MDAPY 一起安装，所以内容总是和你用的版本一致。助手会在项目的某个文件夹里查找技能，把它复制过去就可以：

```python
import shutil
from pathlib import Path

import mdapy as mp

skill = Path(mp.__file__).parent / ".agents" / "skills" / "mdapy"
# Claude Code
shutil.copytree(skill, ".claude/skills/mdapy", dirs_exist_ok=True)
# Codex、Cursor、GitHub Copilot 等
shutil.copytree(skill, ".agents/skills/mdapy", dirs_exist_ok=True)
```

只需要运行你所用助手的那一行。如果想在所有项目里都能用，就复制到主目录下的 `~/.claude/skills/mdapy` 或 `~/.agents/skills/mdapy`。更新 MDAPY 以后，要重新复制一次，再让助手开始新的会话。

如果项目的 `pyproject.toml` 里列有 `mdapy`，也可以用 [library-skills](https://library-skills.io)，它能一次装好所有包自带的技能。运行 `uvx library-skills` 即可，用 Claude Code 时运行 `uvx library-skills --claude`。

有些助手不支持技能，但可以读文件。这时告诉它：“使用 `mdapy` 之前，先读安装目录里的 `.agents/skills/mdapy/SKILL.md`。”

## 提出问题 { #ask }

除了说明想知道什么，还要写上助手自己查不到的信息，例如哪种原子类型是哪种元素、用哪个势函数、相邻两帧隔了多长时间：

> 用 MDAPY 读取 `anneal.dump`。类型 1 是 Ni，类型 2 是 Al，相邻两帧间隔 10 ps。晶粒的数目和平均尺寸怎样随时间变化？把两者画成图，并保存数据。

任务和 MDAPY 有关时，助手应该会自己用上这份技能。如果没有用，就在问题里写出技能的名字，Claude Code 写 `/mdapy`，Codex 写 `$mdapy`。

## 检查结果 { #check }

有了技能，助手能正确调用 MDAPY，但是脚本能运行，不等于算的东西就对。使用结果之前，先问自己几个问题：

- 势函数适用于你的元素吗？适用于你要计算的性质吗？
- 换更大的晶胞、模拟更长的时间，结果还一样吗？
- 如果是 DFT 计算，对这个物理量来说，[截断能和 k 点](../dft/convergence.md)收敛了吗？
- 用同一个脚本，能不能得到你已经知道的数值，例如晶格常数？

这些检查也可以交给助手，技能里说明了怎么做。

## 给助手看的文档 { #llms-txt }

没有技能的助手，也可以上网阅读这份文档。[llms.txt](https://mushroomfire.github.io/mdapy/latest/llms.txt) 列出了全部页面，每页一行，并附有 Markdown 原文的链接。

如果想让助手修改 MDAPY 本身的代码，先让它读仓库里的 [AGENTS.md](https://github.com/mushroomfire/mdapy/blob/master/AGENTS.md)，其中概括了[参与贡献](../about/contributing.md)一页的规则。

<!-- translated from a1ac9c64f06c -->

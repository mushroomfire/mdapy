# 使用 AI 助手

Claude Code、Codex、Cursor、GitHub Copilot 这类会写代码的助手，记得的往往还是 MDAPY 1.x，而那些调用早已不存在。为此，MDAPY 自带一份*技能*（skill）：一篇写给助手看的短文，讲清 MDAPY 2.x 的基本思路、什么任务用哪个函数，以及容易犯的错误。

## 把技能交给助手 { #install }

技能随 MDAPY 一起安装，因此总是与你所用的版本一致。把它复制到项目中助手查找技能的文件夹即可：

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

两处选一处就够了。如果放在主目录下，即 `~/.claude/skills/mdapy` 或 `~/.agents/skills/mdapy`，你的所有项目都能用到它。更新 MDAPY 之后请重新复制一次，并让助手开始一个新的会话。

如果项目的 `pyproject.toml` 中写有 `mdapy`，也可以用 [library-skills](https://library-skills.io)，它会一次装好所有自带技能的包：运行 `uvx library-skills`，Claude Code 则运行 `uvx library-skills --claude`。

有的助手不支持技能，但能读文件，那么告诉它一句话就行：“使用 `mdapy` 之前，先读安装目录中的 `.agents/skills/mdapy/SKILL.md`。”

## 提问 { #ask }

说清你想知道什么，也要说清助手无从得知的信息：哪种原子类型对应哪种元素、用哪个势函数、相邻两帧间隔多长时间。例如：

> 用 MDAPY 读取 `anneal.dump`，类型 1 是 Ni，类型 2 是 Al。晶粒的数目和平均尺寸如何随时间变化？把两者画成图，并保存数据。相邻两帧间隔 10 ps。

只要任务与 MDAPY 有关，助手会自己用上这份技能。如果没有，就点名让它用：在 Claude Code 中输入 `/mdapy`，在 Codex 中输入 `$mdapy`。

## 检查结果 { #check }

技能可以避免写错调用，却无法判断结果对不对；能运行的脚本，结果仍可能是错的。至少检查以下几点：

- **势函数**：它适用于你的元素吗？适用于要算的这个性质吗？
- **体系大小与模拟时长**：换更大的晶胞，或者跑得更久，结果还一样吗？
- [DFT](../dft/convergence.md) 的**截断能与 k 点**：对你要的物理量收敛了吗？
- **已知的数值**：用同一个脚本计算晶格常数，或某个你已知的能量，结果对得上吗？

这些检查也可以让助手来做，技能里写了做法。

## 给助手看的文档 { #llms-txt }

[llms.txt](https://mushroomfire.github.io/mdapy/latest/llms.txt) 用一行介绍本文档的每一页，并附上该页 Markdown 的链接，供能上网但没有技能的助手使用。

如果要让助手修改 MDAPY 本身的代码，它应当读仓库中的 [AGENTS.md](https://github.com/mushroomfire/mdapy/blob/master/AGENTS.md)；规则与[参与贡献](../about/contributing.md)一页相同。

<!-- translated from 05603f9ba724 -->

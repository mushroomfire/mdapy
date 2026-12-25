# 磁态与初始磁矩

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

DFT 从原子的初始磁矩出发，用自旋计算磁性体系。本章共八页：

| 目的 | 给出 | 页面 |
|---|---|---|
| 找出晶胞的磁态，磁矩向上或向下 | 数值形式的 `magmoms` | 本页 |
| 把每个磁矩固定在某个大小或方向，并得到该状态的能量 | `constrain_moments` | [约束磁矩](constraints.md) |
| 固定整个晶胞的总磁矩，两种自旋各有费米能级 | `total_magnetization` | [固定总磁矩](fixed-moment.md) |
| 让磁矩转向：螺旋、倾斜和三角序、自旋轨道耦合 | 矢量形式的 `magmoms`、`spin_orbit` | [非共线磁性与自旋轨道耦合](noncollinear.md) |
| 让磁矩按波矢逐胞旋转 | `spin_spiral` | [自旋螺旋](spin-spirals.md) |
| 得到铁磁体的交换相互作用、自旋波和居里温度 | `exchange` | [交换相互作用](exchange.md) |
| 得到无反演对称性晶体的 Dzyaloshinskii–Moriya 相互作用 | `spiralization` | [Dzyaloshinskii–Moriya 相互作用](dmi.md) |
| 找出易轴以及转动磁化方向的能量 | `structure.magnetic_anisotropy` | [磁各向异性](magnetic-anisotropy.md) |

对铁应选用 PAW 赝势：PseudoDojo 的模守恒赝势给出的磁矩偏大（[带磁矩的铁](functionals.md#iron-with-moments)）。

## 初始磁矩与磁态 { #the-first-moments-and-the-magnetic-state }

磁性体系的自洽态不止一个：磁矩的大小和符号各异的态，以及总是存在的无磁矩态。`magmoms` 通过原子初始磁矩的符号和大小在它们之间做选择。给每个原子大致赋以预期携带的磁矩，并带上符号：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: Co2CrNi 的 System，沿 a、b、c 周期
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6})
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"], dft.last["absolute_magnetization"])
print(dft.last["magnetic_moments"], dft.last["held_steps"])
```

在最初几步，磁化强度保持为 `magmoms` 给定的值，只混合总密度：直到总密度残差的 Hartree 能低于 0.27 eV/原子为止，最多 12 步。`last["held_steps"]` 记录这些步数，日志标出它们的起止。第一步使用的是叠加自由原子的势场，在此势场中无论解得多严格，能带都承载不了所赋予的磁矩。在按上述方式启动的 Co2CrNi 晶胞中（Co 和 Ni 合计 3.6 Bohr 磁子，即每个 Co 1.5、Ni 0.6；Cr 为 −1），第一步返回 0.6 和 −0.5，第二步 2.2 和 −0.1，之后随着密度稳定下来为 2.0 和 −1.2：已接近该晶胞最终收敛到的亚铁磁态的 2.1 和 −2.2。从第一步就混合磁化强度，在密度还没算对时就丢掉了初始磁性，计算最后停在那几步留下的地方，处于磁矩更小或为零的态，能量偏高数十 meV/原子。从基态出发的计算（`restart`、`start`）不固定任何量：它的磁化强度就是该基态的磁化强度。

判断状态错误的依据：

- 计算结束时磁矩消失的会发出警告，`last["moments_lost"]` 为 `True`：绝对磁化强度低于 0.05 Bohr 磁子乘以初始带磁矩的原子数。这就是无自旋态，对非磁性晶胞它是基态，否则是能量在基态之上的一个驻态。
- `last["magnetic_moments"]` 给出每个原子的磁矩，日志给出每一步的磁化强度和绝对磁化强度。每个标签中，`info["magnetization"]` 和 `info["absolute_magnetization"]` 会写入文件：在同一数据集的标签间比较它们，并让数据集中的晶胞以相同方式启动。
- 两种符号排列是两个不同的态，与磁矩大小无关。当磁序未知时（例如相邻的铬、锰或 fcc 铁原子），应计算各种排列并保留能量最低者：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

patterns = {
    "ferrimagnetic": {"Cr": -1.0, "Co": 1.5, "Ni": 0.6},
    "ferromagnetic": {"Cr": 1.0, "Co": 1.5, "Ni": 0.6},
}
states = {}
for name, magmoms in patterns.items():
    dft = DFT(600.0, magmoms=magmoms)
    states[name] = (dft.compute(cell).energy, dft.last["magnetic_moments"])
lowest = min(states, key=lambda name: states[name][0])
```

<!-- translated from 23e3d92bd525 -->

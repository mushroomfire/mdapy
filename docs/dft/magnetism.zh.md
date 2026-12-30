# 磁态与初始磁矩

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

计算磁性材料时，要给原子设定初始磁矩。计算会找到一个磁态，而找到哪一个取决于初始磁矩。本页说明怎样选择初始磁矩。磁性这一章共有八页：

| 想做什么 | 用什么 | 页面 |
|---|---|---|
| 找到晶胞的磁态，磁矩只朝上或朝下 | 数值形式的 `magmoms` | 本页 |
| 固定每个磁矩的大小或方向，计算这个态的能量 | `constrain_moments` | [约束磁矩](constraints.md) |
| 固定整个晶胞的总磁矩，两种自旋各有自己的费米能级 | `total_magnetization` | [固定总磁矩](fixed-moment.md) |
| 让磁矩可以指向任意方向（例如倾斜排列和三角排列的磁序），或者考虑自旋轨道耦合 | 矢量形式的 `magmoms`、`spin_orbit` | [非共线磁性与自旋轨道耦合](noncollinear.md) |
| 计算自旋螺旋，即磁矩从一个晶胞到下一个晶胞逐渐转动的磁序 | `spin_spiral` | [自旋螺旋](spin-spirals.md) |
| 计算铁磁体的交换相互作用、自旋波和居里温度 | `exchange` | [交换相互作用](exchange.md) |
| 计算没有反演对称性的晶体的 Dzyaloshinskii–Moriya 相互作用 | `spiralization` | [Dzyaloshinskii–Moriya 相互作用](dmi.md) |
| 找到易轴，计算转动磁化方向需要多少能量 | `structure.magnetic_anisotropy` | [磁各向异性](magnetic-anisotropy.md) |

计算铁时请使用 PAW 赝势。PseudoDojo 的模守恒赝势会使磁矩偏大，见[带磁矩的铁](functionals.md#iron-with-moments)。

## 初始磁矩与磁态 { #the-first-moments-and-the-magnetic-state }

磁性晶胞的自洽态不止一个。这些态的磁矩大小和正负各不相同，其中总有一个态完全没有磁矩。`magmoms` 设定原子的初始磁矩，计算最终落到哪个态，取决于这些磁矩的正负和大小。请按你预期的磁矩大致设定每个原子的初始值，正负号也要正确：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: Co2CrNi 的 System，沿 a、b、c 都是周期性的
dft = DFT(600.0, magmoms={"Cr": -1.0, "Co": 1.5, "Ni": 0.6})
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"], dft.last["absolute_magnetization"])
print(dft.last["magnetic_moments"], dft.last["held_steps"])
```

在密度还远未收敛时，MDAPY 会保护初始磁矩：最初几步把磁化强度固定为 `magmoms` 给定的值，只混合总密度。等总密度残差的 Hartree 能降到 0.27 eV/原子以下，磁化强度才放开，但最多固定 12 步。`last["held_steps"]` 记录固定了多少步，日志会标出从哪一步开始、到哪一步结束。

之所以要这样做，是因为第一步使用的是自由原子叠加而成的势。在这个势里，无论能带求解得多精确，都得不到设定的磁矩。以上面的 Co2CrNi 晶胞为例，初始时 Co 和 Ni 合计 3.6 Bohr 磁子（每个 Co 为 1.5，Ni 为 0.6），Cr 为 −1。第一步得到 0.6 和 −0.5，第二步得到 2.2 和 −0.1。随着密度趋于稳定，后面的步得到 2.0 和 −1.2，逐渐接近最终收敛到的亚铁磁态，即 2.1 和 −2.2。如果从第一步就开始混合磁化强度，密度还没有算准，初始磁矩就已经丢失了。计算最后会落到磁矩更小或没有磁矩的态，能量偏高几十 meV/原子。

如果计算从已有的基态出发（`restart` 或 `start`），就不固定任何量，因为它已经带有那个态的磁化强度。

要查看磁矩，可以[把它们画成箭头](../analysis/visualization/vibrations-and-moments.md#magnetic-structures)。

### 怎样发现磁态不对 { #recognizing-a-wrong-state }

有三种迹象说明计算可能落到了错误的态：

- **磁矩消失了。** 如果计算结束时磁矩已经消失，MDAPY 会发出警告，`last["moments_lost"]` 为 `True`。判断标准是：按初始带磁矩的原子平均，绝对磁化强度低于每原子 0.05 Bohr 磁子。这时晶胞处在没有自旋的态。对非磁性材料来说，这就是基态；对磁性材料来说，它是能量高于基态的一个驻态。
- **相似晶胞的磁矩不同。** `last["magnetic_moments"]` 包含每个原子的磁矩，日志列出每一步的磁化强度和绝对磁化强度。每个标签还带有 `info["magnetization"]` 和 `info["absolute_magnetization"]`，它们会写入文件。训练集里的所有晶胞都应使用同一类初始磁矩，然后在标签之间比较这两个值。
- **另一种正负排列的能量更低。** 磁矩的正负排列不同，就是不同的态，与磁矩大小无关。如果不知道磁序是哪一种，例如相邻的铬、锰原子或 fcc 铁中的原子，就计算几种排列，保留能量最低的：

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

<!-- translated from 8adf812d1146 -->

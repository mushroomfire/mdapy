# 有限温度下的声子

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`mdapy.properties.phonons.thermal_phonons(cell, potential, temperature)` 由[分子动力学](../simulation/running.md)给出晶体在某温度下的声子：即在运动原子上最能给出力的力常数。它们包含了[简谐声子](phonons.md)略去的内容：振动感受到偏离能量极小值的晶体，且盒子具有该温度下的尺寸。`phonons_from_frames` 用任何动力学（如*从头算*分子动力学）的构型做同样的事。

用 Mishin 等人 EAM 势函数的铜，即 LAMMPS 的文件 [`Cu_mishin1.eam.alloy`](https://github.com/lammps/lammps/blob/develop/potentials/Cu_mishin1.eam.alloy)，MDAPY 的 [EAM](../simulation/potentials/eam.md) 可读取它；动力学在 MDAPY 中运行。256 个原子的 120 ps 动力学约需半分钟：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell, thermal_phonons
from mdapy.simulation import minimize

potential = EAM("Cu_mishin1.eam.alloy")
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)

cold = phonons(cell, potential)
hot = thermal_phonons(cell, potential, 1000.0)  # 一个 Phonons，同 phonons 所给
hot.band_structure("fcc")
hot.dos(20)
hot.thermal([1000.0])
```

结果是一个 [`Phonons`](phonons.md#results)：其频率、能带结构、态密度和热学性质的读法与简谐声子相同。

静止和高温下铜的能带。高温晶体更大，因此它穿过 Brillouin 区的路径在倒空间中更短；把它的能带按路径长度之比拉伸后画在静止晶体的路径上，使特殊点对齐：

<!-- skip-test -->
```python
from mdapy.visualization import plot

at_rest = cold.band_structure("fcc")
with plot.style():
    fig, ax = plot.figure("single")
    for result, name, color in ((cold, "at rest", "0.6"), (hot, "1000 K", "#0072B2")):
        bands = result.band_structure("fcc")
        along = bands.distances * at_rest.distances[-1] / bands.distances[-1]
        lines = ax.plot(along, bands.frequencies, color=color, lw=1.2)
        lines[0].set_label(name)
    bands = at_rest
    ax.set_xticks([d for d, _ in bands.labels], [label for _, label in bands.labels])
    for d, _ in bands.labels:
        ax.axvline(d, color="0.8", lw=0.6)
    ax.set_xlim(bands.distances[0], bands.distances[-1])
    ax.set_ylim(0, None)
    ax.set_ylabel("Frequency (THz)")
    ax.legend(frameon=False, loc="upper right")
    plot.save(fig, "images/thermal-phonons", formats=("png",))
```

![铜在静止和 1000 K 时的声子](images/thermal-phonons.png)

*用 Mishin 等人 EAM 势函数的铜：静止时和 1000 K 时的能带，后者软化 9 到 17 %，因为晶体体积膨胀了 5.5 %，原子在离其静止位置更远处感受到近邻的作用。*

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cell` | `System` | | | 晶体的晶胞，已弛豫，每个方向都周期，带 `element` 列；最好用其原胞 |
| `potential` | `Calculator` | | | 相互作用：任何计算能量和力的计算器；动力学在 MDAPY 中运行，[LAMMPS 计算器](../simulation/potentials/lammps.md)则在 LAMMPS 中运行 |
| `temperature` | float64 | | K | 温度 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 同 [`phonons`](phonons.md)；默认为在每个方向上厚度至少为势函数截断半径两倍、最接近立方体的超胞 |
| `pressure` | float64 或 `None` | 0 | GPa | 盒子首先在该压强下取平均尺寸，保持晶体对称性；`None` 表示保持 `cell` 的盒子 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10 | ps | 每次平衡的时间 |
| `production` | float64 | 100 | ps | 取构型的时间段 |
| `num_frames` | int32 | 200 | | 构型数 |
| `symmetry` | bool 或 `None` | `None` | | 把力常数在晶体对称操作上取平均，对称操作由 [spglib](../analysis/space-group.md) 找到：`True` 或 `False`；默认的 `None` 表示 `True` |
| `seed` | int32 | 1 | | 随机数种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)`（已运行步数）调用 |
| `cancel` | `CancelToken` | `None` | | 停止计算，计算抛出 `Cancelled` |

盒子首先在压强下用 Nosé–Hoover 控温器和控压器取平均尺寸；然后在取构型时，由 Langevin 控温器使原子保持在目标温度，它能对振动进行采样，而 Nosé–Hoover 控温器做不到。结果的 `cell` 具有该温度下的平均盒子。振动是经典原子的振动，同分子动力学，因此远低于 Debye 温度时，[简谐声子](phonons.md)加[准谐近似](quasi-harmonic.md)更好。

## 由任意动力学的构型计算 { #from-frames-of-any-dynamics }

`phonons_from_frames(cell, frames, *, supercell, symmetry=None)` 接受带 `forces` 列的超胞原子，顺序按 `phonons` 构造超胞的顺序：逐个晶胞排列，晶胞内原子按 `cell` 的顺序，沿第三个矢量的晶胞序号变化最快。构型之间最好间隔足够长的时间，使它们彼此不同。

<!-- skip-test -->
```python
from mdapy.properties.phonons import phonons_from_frames

result = phonons_from_frames(cell, frames, supercell=4)
```

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `cell` | `System` | | 晶体的晶胞，原子位于构型体积下其应在的位置，每个方向都周期，带 `element` 或 `mass` 列 |
| `frames` | `System` 的可迭代对象 | | 超胞原子，带 `forces` |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | 晶胞的重复数 |
| `symmetry` | bool 或 `None` | `None` | 同上 |

对有一定对称性的晶体，[`force_constants`](force-constants.md) 以晶体对称性和严格成立的求和规则拟合同样的构型，所需构型更少，且原子顺序任意：`force_constants(cell, frames).phonons()`。对 4 × 4 × 4 个原胞中的铜，用室温附近晶体那样的 0.08 Å 随机位移构型，3 到 5 个构型给出的频率与 200 个构型的结果相差 0.2 THz 以内，而 `phonons_from_frames` 需要 10 到 20 个；200 个构型时两者相差 0.006 THz 以内。`phonons_from_frames` 适用于任何晶体，包括晶胞中原子很多、对称性很低的晶体（如特殊准随机结构），这类体系对 `force_constants` 的拟合来说太大。

## 定义 { #definition }

记 $u_i$ 为原子 $i$ 偏离其位置的位移，$f_i$ 为其所受力，力常数 $\Phi$ 使下式最小

$$
\sum_\mathrm{frames} \sum_i \Big| f_i + \sum_{j \ne i} \Phi_{ij} (u_j - u_i) \Big|^2,
$$

它们在超胞的每个晶胞中相同，使晶体可以自由平移（[Hellman et al. (2011)](../reference/references.md#hellman2011)）。之后将其在原子对交换下对称化，并在 `symmetry` 时对晶体对称操作取平均。

## 错误 { #errors }

当盒子不是每个方向都周期、温度或时间不为正、`potential` 不是计算器、构型太少不足以确定力常数，或动力学失败时，`thermal_phonons` 抛出 `InvalidParameter`；体系没有 `element` 列时抛出 `MissingProperty`；被中止时抛出 `Cancelled`。构型原子数不同、构型太少或超胞无效时，`phonons_from_frames` 抛出 `InvalidParameter`；构型没有力时抛出 `MissingProperty`。

!!! quote "请引用"
    该方法引用 [Hellman et al. (2011)](../reference/references.md#hellman2011)。

<!-- translated from f1232b1f2dda -->

# 叠加势

<p class="runs-on" markdown>**运行位置** CPU、多个进程 · [GPU](../gpu.md) · 在 LAMMPS 中对应 `pair_style hybrid/overlay`</p>

`Overlay(calculators)` 把计算器相加：其能量、力和维里是各计算器之和，同 LAMMPS 的 `pair_style hybrid/overlay`。常见用法是在对固体拟合的势函数上叠加 [ZBL](pair-potentials.md#the-zbl-repulsion) 排斥，以处理辐照损伤级联中的近距离碰撞。

把两个铜原子相互靠近，分别使用单独的 Zhou et al. EAM，以及再加上在 1 到 2 Å 之间关闭的 ZBL：

```python
import numpy as np

import mdapy
from mdapy.calculators import EAM, ZBL, Overlay
from mdapy.visualization import plot

eam = EAM.zhou(["Cu"])
overlay = Overlay([eam, ZBL(["Cu"], 1.0, 2.0)])

distance = np.linspace(0.2, 3.0, 281)
box = mdapy.Box(30.0, pbc=False)
pairs = [mdapy.System([[0, 0, 0], [r, 0, 0]], box, elements="Cu") for r in distance]
energies = {
    name: np.array([p.compute(pair).energy for pair in pairs])
    for name, p in (("EAM", eam), ("EAM and ZBL", overlay))
}

with plot.style():
    fig, ax = plot.figure("single")
    for name, energy in energies.items():
        ax.plot(distance, energy, label=name)
    ax.set_yscale("symlog", linthresh=1.0)  # -1 到 1 eV 之间为线性
    ax.set_yticks([-1, 0, 1, 10, 100, 1000, 10000],
                  ["−1", "0", "1", "10", "100", "1000", "10 000"])  # fmt: skip
    ax.set(xlabel="Distance (Å)", ylabel="Energy (eV)", ylim=(-2, 3e4))
    ax.axvspan(1.0, 2.0, color="0.9", zorder=0)
    ax.legend()
    plot.save(fig, "images/overlay", formats=("png",))
```

![两个铜原子的能量随间距的变化，单独的 Zhou et al. EAM 与加上 ZBL 排斥](images/overlay.png)

*原子对的能量，纵轴在 1 eV 以上为对数刻度、以下为线性刻度。Zhou et al. 的 EAM 是在晶体中的距离附近拟合的：距离更近时，其排斥在 0.5 Å 处弯折，在 0.2 Å 处达到 0.64 keV。加上 ZBL 后，原子对能量在该处升到 15 keV，即两个铜原子核的排斥。在灰色带内 ZBL 被逐渐关闭，从 2 Å 起两者相同。*

在级联的[分子动力学](../running.md)中，它就是势函数，并在控制项中加入一个 [`ElectronicStopping`](../electronic-stopping.md)：

<!-- skip-test -->
```python
from mdapy.simulation import MolecularDynamics
from mdapy.simulation.controls import AdaptiveTimestep

# crystal: 带一个快原子的铜；stopping: 铜的 ElectronicStopping
with MolecularDynamics(crystal, overlay, timestep=0.0005) as md:
    md.run(4000, controls=[AdaptiveTimestep(0.05), stopping])
```

## 参数 { #parameters }

| 名称 | 类型 | 含义 |
|---|---|---|
| `calculators` | Calculator 序列 | 两个或更多计算器，全部在 CPU 上或全部在 GPU 上 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `calculators` | Calculator 元组 | 各计算器，按给出顺序 |
| `cutoff` | float64 | 它们的截断半径中最大者，单位 Å |
| `elements` | str 元组或 `None` | 各计算器元素的并集，按首次出现的顺序；当某个计算器接受任意元素时为 `None` |
| `implemented` | str 的 frozenset | 每个计算器都能计算的性质 |
| `device` | str | 计算器所在的设备 |

## 工作方式 { #how-it-acts }

- `compute` 依次向每个计算器要求同样的性质，并把结果相加：能量、力和维里，包括总量和每个原子的量。某个计算器缺少的性质，总和中也缺少。
- 所有计算器共用一个按最大截断半径构建的近邻列表；MDAPY 的势函数跳过超出自身截断半径的原子对，其他计算器只得到自身截断半径内的原子对。
- 在 [GPU](../gpu.md) 上，计算器必须是 `device="cuda"` 且元素及顺序相同的 MDAPY 势函数：它们在设备上依次计算，共用一个按最大截断半径构建的近邻列表；[D3](d3.md) 自己查找原子对，把列表留给其他势函数。
- 在[多个进程](../processes.md)上，元素及顺序相同的 MDAPY 势函数按各自的方式划分，幽灵原子取到最大截断半径以内；其他计算器在每个进程上整体计算该进程的原子及其幽灵原子，对多体势，幽灵原子取到两倍截断半径以内。
- 在 [LAMMPS](lammps.md) 中它就是 `pair_style hybrid/overlay`，可由 `LAMMPS` 计算器给出；`EAM` 与 `ZBL` 的 `Overlay` 的能量、力和维里与 `hybrid/overlay eam/alloy zbl` 逐原子一致，级联模拟也逐步一致。

## 错误 { #errors }

当计算器少于两个、给出的对象不是计算器、计算器在不同设备上，以及在 GPU 上某个计算器在该设备上没有势函数或元素顺序不同时，`Overlay` 抛出 `InvalidParameter`。当要求某个计算器不计算的性质，或原子的元素是某个计算器没有的时，`compute` 抛出该异常。

## 另见 { #see-also }

- LAMMPS 的 [`pair_style hybrid/overlay`](https://docs.lammps.org/pair_hybrid.html)

<!-- translated from 2319c3abd06c -->

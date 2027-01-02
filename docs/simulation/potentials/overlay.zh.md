# 叠加势

<p class="runs-on" markdown>**运行环境** CPU，[多数组合](#how-it-acts)也可以用多个进程 · [GPU](../gpu.md) · 在 LAMMPS 中对应 `pair_style hybrid/overlay`</p>

`Overlay(calculators)` 把几个计算器加在一起。它的能量、力和维里是各个计算器的结果之和，与 LAMMPS 的 `pair_style hybrid/overlay` 相同。

最常见的用途是模拟辐照损伤的级联碰撞。在级联碰撞中，原子之间的距离比在固体中近得多，而多数势函数没有拟合过这么近的距离。[ZBL 排斥](pair-potentials.md#the-zbl-repulsion)描述原子核在短距离上的排斥，把它加到固体的势函数上即可。

下面的例子让两个铜原子互相靠近，一次只用 Zhou 等人的 EAM，一次再加上 ZBL，ZBL 在 1 到 2 Å 之间逐渐关闭：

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

![两个铜原子的能量随距离的变化，分别用 Zhou 等人的 EAM 和加上 ZBL 排斥的 EAM](images/overlay.png)

*两个铜原子的能量随距离的变化，分别只用 EAM 和加上 ZBL。纵轴在 1 eV 以上是对数刻度，以下是线性刻度。ZBL 在灰色区域内逐渐关闭。*

EAM 是针对晶体中常见的距离拟合的。距离更短时，它的排斥太弱：曲线在 0.5 Å 处弯折，到 0.2 Å 处只有 0.64 keV。加上 ZBL 后，这里的能量是 15 keV，符合两个铜原子核之间的排斥。从 2 Å 开始，两条曲线相同，所以晶体的性质不变。

叠加后的势函数，用法与其他势函数一样。在[分子动力学](../running.md)中模拟级联碰撞时，把它和 [`ElectronicStopping`](../electronic-stopping.md) 一起使用：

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
| `calculators` | Calculator 序列 | 两个或更多的计算器，要么都在 CPU 上，要么都在 GPU 上 |

| 属性 | 类型 | 含义 |
|---|---|---|
| `calculators` | Calculator 元组 | 这些计算器，按传入的顺序 |
| `cutoff` | float64 | 各个计算器中最大的截断半径（Å） |
| `elements` | str 元组或 `None` | 所有计算器的元素合在一起，按第一次出现的顺序。只要有一个计算器接受任意元素，就是 `None` |
| `implemented` | str 的 frozenset | 每个计算器都能计算的量；只要有一个是磁性的，就还有 `mforces` |
| `device` | str | 这些计算器所在的设备 |

## 工作方式 { #how-it-acts }

`compute` 依次调用各个计算器，把结果加起来，包括能量、力和维里的总量，以及每个原子的值。只要有一个计算器不能计算某个量，总和中就没有这个量。磁矩受到的场 `mforces` 不同，它是能计算它的那些计算器的结果之和。

**近邻。** 所有计算器共用一个近邻列表，按其中最大的截断半径构建。MDAPY 的势函数会跳过自己截断半径以外的原子对，其他计算器只会收到自己截断半径以内的原子对。

**在 GPU 上。** 各个计算器必须是 MDAPY 的势函数，设了 `device="cuda"`，而且元素和元素的顺序都相同。[`SpinHamiltonian`](../spin-lattice.md) 没有元素，可以与它们中的任何一个相加。[D3](d3.md) 需要设 `elements=`，元素和顺序也要相同。它自己寻找原子对，所以它的截断半径不会让近邻列表变长。[测量的散射数据](../structure-refinement.md)也是这样，它的元素取自一起叠加的势函数。[MIRAP](mirap.md) 在 GPU 上不能叠加。

**在多个进程上。** 如果各个计算器都是 MDAPY 的势函数，元素和顺序也都相同，那么每个势函数的[划分](../processes.md)方式与单独使用时一样，幽灵原子取到最大的截断半径为止。否则，每个进程把自己的原子和它们的幽灵原子作为一个整体来计算，这时多体势的幽灵原子要取到截断半径的两倍。如果叠加的计算器中有 [D3](d3.md)、测量的散射数据、`SpinHamiltonian` 或 `Springs`，或者有既不是 MDAPY 的势函数、也不是 [`Torch`](torch.md) 模型的计算器，分子动力学就只能在一个进程中运行。

**在 LAMMPS 中。** 想在 LAMMPS 中叠加势函数，在 [`LAMMPS`](lammps.md) 计算器中写 `pair_style hybrid/overlay`。`EAM` 和 `ZBL` 的 `Overlay`，每个原子的能量、力和维里都与 `hybrid/overlay eam/alloy zbl` 相同，级联碰撞的每一步也都相同。

## 错误 { #errors }

`Overlay` 在下面几种情况会抛出 `InvalidParameter`：

- 计算器少于两个，或者其中有的不是计算器；
- 计算器在不同的设备上；
- 在 GPU 上，包含 `MIRAP` 或不是 MDAPY 势函数的计算器，或者各个势函数的元素或元素顺序不同。

要求计算总和中没有的量，或者某个原子的元素有一个计算器不支持，`compute` 会抛出 `InvalidParameter`。

## 另见 { #see-also }

- LAMMPS 的 [`pair_style hybrid/overlay`](https://docs.lammps.org/pair_hybrid.html)
- [由实测散射数据得到结构](../structure-refinement.md)，其中用 `Overlay` 把测量数据加到势函数上

<!-- translated from 558625167e9d -->

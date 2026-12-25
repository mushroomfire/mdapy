# 固定总磁矩

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#a-fixed-total-moment)</p>

设置 `total_magnetization` 后，晶胞的磁矩固定为给定值 M（以 Bohr 磁子为单位）。自旋是共线的，N 个电子中 (N + M) / 2 个自旋向上、(N − M) / 2 个向下；在带电荷 q 的[晶胞](charged-cells.md)中，N 是原子的价电子数减去 q。能量、力和维里是晶胞在该磁矩下的值：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: bcc 铁的 System，一个原子，沿 a、b、c 周期
dft = DFT(800.0, total_magnetization=1.5)
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"])  # 1.5
print(dft.last["fermi_levels"])  # 自旋向上和向下的费米能级，eV
```

它有两个用途。在磁性金属中，得到自由自洽场达不到的磁矩下的能量：固定自旋磁矩曲线 E(M)，可由它拟合纵向涨落模型的 Landau 系数。在半导体的点缺陷处，指定自旋态：每个构型都取相同的 S<sub>z</sub>，使标签对同一结构表示同一状态。

`magmoms` 仍给出初始磁矩，并随之给出符号排列。没有它时，磁矩起初均匀分摊到各原子上。零磁矩与其他值同样计算：两个共线自旋，电子数相同，因此不同磁矩的能量可以比较。要得到打破自旋对称性的零磁矩态（如反铁磁体或相距很远的两个自由基），应给出符号相反的 `magmoms`。

## 两个费米能级 { #the-two-fermi-levels }

每种自旋把能带填充到自己的费米能级 μ↑ 和 μ↓，使用相同的 `smearing` 和 `sigma`（或 `electron_temperature`），各自在自由能 F 中有自己的展宽项。`last["fermi_levels"]` 给出两者（eV）。它们是自由能对每种自旋电子数的导数，因此在电子总数固定时

dF/dM = (μ↑ − μ↓) / 2，

单位为 eV 每 Bohr 磁子：两能级之差的一半，反号后就是固定该磁矩所需的场。低于自由自洽场的磁矩时，能量随磁矩增大而降低，μ↑ 低于 μ↓；在该磁矩处两能级相等，固定场即自由场；高于它时 μ↑ 高于 μ↓。

当某种自旋有带隙且展宽相对带隙很窄时（如绝缘体中的缺陷或分子中），带隙内任何能级都能保持其电子数：给出的能级只是其中一个，能量对磁矩的导数在那里发生跳变。

`last["fermi"]` 仍是一个数。使用展宽时它是平均值 (μ↑ + μ↓) / 2，即固定磁矩下自由能对电子数的导数。使用 `smearing="fixed"` 时它是任一自旋中含电子的最高能级；[能带和态密度](electronic-structure.md)的能量以它为参照。

使用 `smearing="fixed"` 时，每种自旋的电子填满整条能带：(N + M) / 2 和 (N − M) / 2 必须是整数，`last["fermi_levels"]` 中的能级是每种自旋中含电子的最高能带。两种自旋都有带隙的分子或缺陷适用这一点，例如氧分子的三重态有七条自旋向上、五条自旋向下的能带。没有电子的自旋（如氢原子的自旋向下）能带全空、没有能级：其条目为 NaN。

默认能带数按电子较多的那种自旋的需要确定。日志在参数中记录 `total_magnetization`，每次计算的最后一行记录两个能级。

## 铁的能量随磁矩的变化 { #the-energy-of-iron-against-its-moment }

bcc 铁的 E(M) 曲线，以及沿曲线的能级差：

<!-- skip-test -->
```python
import numpy as np

import mdapy
from mdapy.calculators import DFT
from mdapy.visualization import plot

# bcc 铁，一个原子
a = 2.83  # Å
cell = a / 2 * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]])
iron = mdapy.System(np.zeros((1, 3)), mdapy.Box(cell), elements=["Fe"])

free = DFT(800.0, kpoints=(14, 14, 14), smearing="marzari-vanderbilt", sigma=0.1,
           magmoms=[2.5])  # fmt: skip
lowest = free.compute(iron).energy
moment = free.last["magnetization"]

moments = np.linspace(0.0, 3.2, 17)
energies, splitting = [], []
dft = DFT(800.0, kpoints=(14, 14, 14), smearing="marzari-vanderbilt", sigma=0.1,
          restart=True)  # fmt: skip
for value in moments:
    dft.total_magnetization = float(value)  # 每个自洽场从上一个开始
    energies.append(dft.compute(iron).energy)
    up, down = dft.last["fermi_levels"]
    splitting.append(up - down)

with plot.style():
    fig, (top, bottom) = plot.figure("single", nrows=2, sharex=True)
    top.plot(moments, 1e3 * (np.array(energies) - lowest), "o-")
    top.plot([moment], [0.0], "s")
    top.set_ylabel("energy (meV per atom)")
    bottom.plot(moments, splitting, "o-")
    # 能量导数的两倍，用各点差分求得
    bottom.plot(moments, 2 * np.gradient(energies, moments), "--")
    bottom.axhline(0.0, color="0.6", linewidth=0.5)
    bottom.set_xlabel("moment (Bohr magnetons per atom)")
    bottom.set_ylabel("μ↑ − μ↓ (eV)")
    plot.save(fig, "images/fixed-moment-iron", formats=("png",))
```

![bcc 铁的能量随磁矩的变化](images/fixed-moment-iron.png)

*上图为 PBE 下 bcc 铁固定在各磁矩时的能量，相对自由铁磁态（方块，位于其磁矩处）。下图为自旋向上与向下的费米能级之差（圆点），以及用上图曲线各点差分得到的斜率的两倍（虚线）：两个能级在能量最低处交叉。*

`restart=True` 在 `total_magnetization` 改变时保留能带和密度，使扫描中的每个点从前一个点出发。

## 点缺陷的自旋态 { #spin-states-of-point-defects }

半导体中的缺陷带有由电荷态决定的自旋：金刚石中性替位氮为 S = ½，带负电的氮-空位色心为 S = 1。自由自洽场只找到其中一个态，而沿着弛豫、跳跃路径或一批标签的构型，找到哪个态可能从一个构型到下一个构型发生改变。取 `total_magnetization` = 2 S<sub>z</sub> 时，每个构型都在同一态中计算，各态在同一结构上比较：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: 含一个氮-空位色心、多一个电子的金刚石 System
states = {}
for name, moment in (("triplet", 2.0), ("singlet", 0.0)):
    dft = DFT(600.0, kpoints=(1, 1, 1), smearing="fixed", total_magnetization=moment)
    states[name] = dft.compute(cell).energy
```

多重态中 S<sub>z</sub> 最高的态是单个行列式，自洽场能够描述；用这种方式固定的较低 S<sub>z</sub> 的态一般是多个多重态的混合，应按混合态理解。像光那样把一个电子移到缺陷的另一能级，是在此固定态基础上计算的[激发态](excited-states.md)。

## 不支持的内容 { #what-it-does-not-take }

- 非共线 `magmoms`、`spin_orbit` 和 `spin_spiral`：旋量没有可计数的自旋向上和向下电子。沿某个轴固定晶胞磁矩需要自洽求出一个场，目前未实现。
- `constrain_moments` 和 `relax_moments`：[原子的约束](constraints.md)已经决定了其球内的磁矩，这些磁矩之和几乎就是晶胞磁矩。
- [微扰理论计算的介电响应和声子](dfpt.md)、磁各向异性的[力定理](magnetic-anisotropy.md)、[网格误差](convergence.md)以及[热电子](hot-electrons.md)的性质：它们用一个费米能级填充能带。有限位移法的声子像任何计算器一样支持固定磁矩。

以上各项都抛出 `InvalidParameter` 并说明原因；磁矩超过电子数，或使用 `smearing="fixed"` 时某种自旋出现分数个电子，同样如此。

<!-- translated from 8c09248836fc -->

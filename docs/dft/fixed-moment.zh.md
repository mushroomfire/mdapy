# 固定总磁矩

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#a-fixed-total-moment)</p>

设置 `total_magnetization` 后，晶胞的磁矩固定为给定的 M，单位为 Bohr 磁子，MDAPY 计算这个磁矩下的能量、力和维里。它主要有两种用途：

- **磁性金属。** 不固定磁矩的计算只能得到特定的磁矩，用这个参数可以计算其他磁矩下的能量，即固定自旋磁矩曲线 E(M)。描述纵向涨落的模型用这条曲线拟合 Landau 系数。
- **半导体中的点缺陷。** 固定自旋态 S<sub>z</sub>，使一批标签中的每个构型都在同一个态下计算。

自旋是共线的。晶胞的 N 个电子中，(N + M) / 2 个自旋向上，(N − M) / 2 个自旋向下。如果[晶胞带电荷](charged-cells.md) q，N 等于各原子的价电子总数减去 q。

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: bcc 铁的 System，一个原子，沿 a、b、c 都是周期性的
dft = DFT(800.0, total_magnetization=1.5)
result = dft.compute(cell, ("energy", "forces", "virial"))
print(dft.last["magnetization"])  # 1.5
print(dft.last["fermi_levels"])  # 自旋向上和向下的费米能级，eV
```

初始磁矩仍由 `magmoms` 设定，磁矩的正负排列也由它决定。没有设置 `magmoms` 时，总磁矩先平均分配到各个原子上。

磁矩为零时，计算方法与其他磁矩相同，仍使用两种共线自旋，只是电子数相等，这样能量可以与其他磁矩的能量比较。如果某个态的总磁矩为零，但自旋对称性已经破缺，例如反铁磁体或两个相距很远的自由基，就用 `magmoms` 设置正负相反的初始磁矩。

## 两个费米能级 { #the-two-fermi-levels }

每种自旋的能带各自填充到自己的费米能级 μ↑ 或 μ↓。两种自旋使用相同的 `smearing` 和 `sigma`（或 `electron_temperature`），各自对自由能 F 贡献一个展宽项。`last["fermi_levels"]` 包含这两个能级，单位 eV。它们是自由能对每种自旋电子数的导数，所以电子数不变时

dF/dM = (μ↑ − μ↓) / 2，

单位为 eV/Bohr 磁子。两个能级之差的一半就是固定这个磁矩所需的场 B，它在能量中对应的项是 −B M。[约束磁矩](constraints.md)返回的场 `constraint_fields` 符号相反，因为它是能量的导数取负号。沿 E(M) 曲线来看：

- 磁矩小于不固定磁矩时的值时，能量随磁矩增大而降低，μ↑ 低于 μ↓。
- 磁矩等于不固定磁矩时的值时，两个能级相等。
- 磁矩大于不固定磁矩时的值时，μ↑ 高于 μ↓。

如果某种自旋的能隙远大于展宽，例如绝缘体中的缺陷或分子，能隙内任何位置的能级都对应同样的电子数。这时 `last` 中的能级只是其中一个，而且能量对磁矩的导数在这个磁矩处会跳变。

**两种自旋共用的一个数值。** `last["fermi"]` 仍然是一个数。使用展宽时，它是平均值 (μ↑ + μ↓) / 2，即磁矩固定时自由能对电子数的导数。使用 `smearing="fixed"` 时，它是两种自旋中最高的占据能级。[能带和态密度](electronic-structure.md)的能量以它为零点。

**固定占据数。** 使用 `smearing="fixed"` 时，每种自旋的电子填满整数条能带，所以 (N + M) / 2 和 (N − M) / 2 都必须是整数。这适合两种自旋都有能隙的分子和缺陷，例如氧分子的三重态，自旋向上占七条能带，自旋向下占五条。这时 `last["fermi_levels"]` 是每种自旋最高占据能带的能级。如果某种自旋没有电子，例如氢原子的自旋向下，就没有能级，对应的值为 NaN。

默认的能带数按电子较多的一种自旋确定。日志的参数中包含 `total_magnetization`，每次计算的最后一行写有两个能级。

## 铁的能量随磁矩的变化 { #the-energy-of-iron-against-its-moment }

下面的例子计算 bcc 铁的 E(M) 曲线，以及沿曲线两个能级之差：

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
    dft.total_magnetization = float(value)  # 每次自洽计算都从上一次的结果开始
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

*上：用 PBE 计算的 bcc 铁在每个固定磁矩下的能量，以不固定磁矩的铁磁态（方块）为零点。下：自旋向上与自旋向下的费米能级之差（圆点），以及由上图各点差分得到的曲线斜率的两倍（虚线）。能量最低处，两个能级相交。*

设置 `restart=True` 时，改变 `total_magnetization` 不会丢掉能带和密度，所以扫描中的每个点都从前一个点开始。

## 点缺陷的自旋态 { #spin-states-of-point-defects }

半导体中缺陷的电荷态决定了它可能的自旋：金刚石中电中性的替位氮为 S = ½，带负电的氮-空位色心为 S = 1。不固定磁矩的计算会得到其中一个态，但弛豫、跳跃路径或一批标签中的各个构型，得到的不一定是同一个态。设置 `total_magnetization` = 2 S<sub>z</sub> 后，每个构型都在同一个态下计算，还可以在同一结构下比较不同的态：

<!-- skip-test -->
```python
from mdapy.calculators import DFT

# cell: 含一个氮-空位色心、多一个电子的金刚石 System
states = {}
for name, moment in (("triplet", 2.0), ("singlet", 0.0)):
    dft = DFT(600.0, kpoints=(1, 1, 1), smearing="fixed", total_magnetization=moment)
    states[name] = dft.compute(cell).energy
```

多重态中 S<sub>z</sub> 最大的态是单个行列式，自洽计算可以很好地描述。用这种方法固定的较低 S<sub>z</sub> 的态，一般是几个多重态的混合，解释它的能量时要谨慎。

要计算光把一个电子激发到缺陷的另一个能级之后的态，见[激发态](excited-states.md)。那里的轨道序号从这里固定的态数起。

## 不能同时使用的设置 { #what-it-does-not-take }

以下设置和功能不能与 `total_magnetization` 同时使用，否则抛出 `InvalidParameter`：

- 非共线的 `magmoms`、`spin_orbit` 和 `spin_spiral`，因为旋量不能分成自旋向上和自旋向下的电子。
- `constrain_moments` 和 `relax_moments`，因为[原子磁矩的约束](constraints.md)已经规定了各个球内的磁矩，它们的总和与晶胞的磁矩几乎相等。
- [介电响应](dielectric.md)、[微扰理论的声子](dfpt.md)、磁各向异性的[力定理](magnetic-anisotropy.md)、[网格的误差](convergence.md)、[`thermal`](bands.md#electrons-at-a-temperature)，以及 [`hot_electrons`](hot-electrons.md) 的两种方法，因为它们把能带填充到同一个费米能级。用有限位移法计算声子时，可以固定磁矩。

如果磁矩大于电子数，或者使用 `smearing="fixed"` 时磁矩使某种自旋的电子数不是整数，也会抛出 `InvalidParameter`。

<!-- translated from b9c5c64b4a09 -->

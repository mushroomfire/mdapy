# 质量、边界与完整求解

在[由声子计算热导率](thermal-conductivity.md)那一页里，声子只被其他声子散射，而且每个声子各自失去热量。真实样品里还有别的因素：同位素和合金原子，晶界，极性晶体中的电场，能把热量传下去的碰撞，以及波在两个模式之间携带的热量。本页说明怎样把它们算进来。每一项都只需要给 `thermal_conductivity` 加一个参数，或者已经在它的结果里。

下面的例子都用铜，力常数与那一页相同：

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.properties.transport import thermal_conductivity
from mdapy.simulation import minimize


def constants_of(cell, potential, supercell, count, cutoff_third):
    moved = displaced_supercells(
        cell, supercell=supercell, method="random", count=count, seed=1
    )
    frames = [
        s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
    ]
    return force_constants(cell, frames, cutoff_third=cutoff_third)


potential = EAM.zhou(["Cu"])
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
constants = constants_of(primitive_cell(crystal), potential, 4, 2, 4.5)
```

## 同位素与合金 { #masses }

一个原子比周围的原子重或轻，即使键完全一样，也会散射声子。天然铜有两种同位素。设置 `mass_variances=True`，就会算上每种元素的天然同位素：

```python
plain = thermal_conductivity(constants, [100.0, 300.0], mesh=11)
natural = thermal_conductivity(constants, [100.0, 300.0], mesh=11, mass_variances=True)
plain.kappa[:, 0, 0]  # W/(m K)：100 K 时 21.9，300 K 时 7.70
natural.kappa[:, 0, 0]  # 21.2 和 7.62
```

起作用的是每个位点上质量的方差与平均质量平方之比。如果同位素组成是自定的，可以按元素给出数值，例如 `{"Cu": 0.0}`，也可以给晶胞中的每个原子一个数值。

无规合金也可以这样处理：把它看成一个晶体，所有原子都取平均质量。`mdapy.elements.mass_variances` 根据位点的成分计算方差，同位素也包括在内。下面把铜中的一部分原子换成金，金的质量是铜的三倍：

```python
from mdapy.elements import atomic_masses, mass_variances
from mdapy.properties.phonons import ForceConstants

copper, gold = atomic_masses(["Cu", "Au"])
parts = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]  # 金的比例
alloys = []
for part in parts:
    site = {"Cu": 1 - part, "Au": part} if part else "Cu"
    mean = (1 - part) * copper + part * gold
    mixed = ForceConstants(
        constants.cell.with_columns(mass=[mean]),
        constants.supercell,
        constants.second,
        constants.third,
    )
    alloys.append(
        thermal_conductivity(
            mixed, [100.0, 300.0], mesh=11, mass_variances=mass_variances([site])
        )
    )
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    for t, temperature in enumerate((100, 300)):
        kappa = [alloy.kappa[t, 0, 0] for alloy in alloys]
        left.plot(100 * np.array(parts), kappa, marker="o", label=f"{temperature} K")
    left.set(xlabel="Gold (at. %)", ylabel="κ (W/(m K))", ylim=(0, None))
    left.legend()
    alloy = alloys[3]  # 1% 的金
    right.scatter(alloy.frequencies, alloy.gamma[1], s=4, label="phonons")
    right.scatter(alloy.frequencies, alloy.gamma_masses, s=4, label="masses")
    right.set(xlabel="Frequency (THz)", ylabel="Γ/2π at 300 K (THz)", ylim=(0, None))
    right.legend()
    plot.save(fig, "images/heat-masses", formats=("png",))
```

![含少量金的铜的热导率](images/heat-masses.png)

*含有金质量的原子的铜。左：热导率随金含量的变化。右：金含量为 1% 时，300 K 下每个模式线宽的一半，分别来自其他声子的散射和质量的散射。质量对高频模式的散射最强。*

!!! warning "没有考虑的因素"
    这里不同的只有质量。力常数仍是所给晶体的力常数，而实际上金还会拉伸周围的键。散射只算到最低阶，并假定原子随机分布，每个原子单独散射。

## 边界 { #boundaries }

样品很小或晶粒很细时，声子还会在边界上散射。`boundary` 是一个长度，单位为 Å，每个模式的边界散射率等于群速度除以这个长度：

```python
sizes = np.geomspace(10.0, 1e5, 9)
grains = [
    thermal_conductivity(constants, [300.0], mesh=11, boundary=size).kappa[0, 0, 0]
    for size in sizes
]  # W/(m K)：10 Å 时 1.6，100 Å 时 5.3，1000 Å 时 7.3
```

这个长度是样品的尺寸或晶粒的平均尺寸。MDAPY 不区分方向，并把所有边界都看成完全粗糙的，因此没有声子能保持沿表面的运动方向。

## 哪些声子携带热量 { #which-phonons }

想知道晶粒小到多少才有影响，可以看声子能走多远。`by_mean_free_path` 返回平均自由程不超过各个长度的模式对热导率的贡献，`by_frequency` 返回不超过各个频率的模式的贡献：

```python
lengths, shorter = plain.by_mean_free_path()  # Å, (T, 200, 3, 3) W/(m K)
frequencies, lower = plain.by_frequency()  # THz

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    for t, temperature in enumerate((100, 300)):
        total = plain.kappa[t, 0, 0]
        left.plot(lengths, shorter[t, :, 0, 0] / total)
        right.plot(frequencies, lower[t, :, 0, 0] / total, label=f"{temperature} K")
    left.plot(sizes, np.array(grains) / plain.kappa[1, 0, 0], "k:", label="grains")
    left.set(xlabel="Length (Å)", ylabel="Part of κ", xscale="log", ylim=(0, 1.05))
    left.legend(loc="lower right")
    right.set(xlabel="Frequency (THz)", ylabel="Part of κ", ylim=(0, 1.05))
    right.legend(loc="lower right")
    plot.save(fig, "images/heat-carriers", formats=("png",))
```

![热导率按平均自由程和频率的累积](images/heat-carriers.png)

*铜。左：平均自由程不超过某个长度的声子所占的热导率比例，以及 300 K 时晶粒为该尺寸的热导率与完整晶体之比。右：不超过某个频率的声子所占的比例。300 K 时，一半热量由平均自由程不到 45 Å 的声子携带。*

## 极性晶体 { #polar-crystals }

在极性晶体中，振动产生的电场会改变 Γ 附近光学模式的频率和速度。先给[声子](phonons.md#polar-crystals)加上这项修正，再传给函数：

<!-- skip-test -->
```python
# epsilon 和 born_charges：晶体的介电张量和 Born 有效电荷，例如由 MDAPY 的 DFT 计算
phonons = constants.phonons().with_dielectric(epsilon, born_charges)
result = thermal_conductivity(constants, 300.0, mesh=11, phonons=phonons)
```

这时频率、极化矢量和速度都取自 `phonons`，三阶力常数仍取自 `constants`。在 Γ 点上，这项修正与方向有关，MDAPY 在这一点不加修正。网格越密，这一个点的影响越小。

## 完整的 Boltzmann 方程 { #direct-solution }

弛豫时间近似把每次碰撞都当作热量的损失。但是，如果两个声子合并成一个，继续沿同一方向前进，热量也跟着前进。真正阻碍热量的，是晶体吸收动量的碰撞，即倒逆过程（umklapp）。`method="direct"` 求解线性化的 Boltzmann 方程，其中包含所有模式之间的交换：

```python
temperatures = np.arange(100.0, 801.0, 50.0)
relaxed = thermal_conductivity(constants, temperatures, mesh=11)
direct = thermal_conductivity(constants, temperatures, mesh=11, method="direct")
relaxed.kappa[4, 0, 0], direct.kappa[4, 0, 0]  # 300 K 时 7.70 和 10.34 W/(m K)
```

对铜来说，热导率因此增加三分之一。在金刚石这类原子轻、键强的晶体中，以及在倒逆过程很少的低温下，两者差别很大。倒逆过程占主导时，差别很小。

直接求解时，每个温度需要一个含 (9 n Q)² 个数的矩阵，其中 n 是晶胞的原子数，Q 是不可约波矢数。铜的网格为 19 时，矩阵占 31 MB，计算需要 1.5 s，而弛豫时间近似需要 0.9 s。如果矩阵会占用机器一半以上的内存，MDAPY 在计算开始之前就报错。这时可以减少一次计算的温度个数，或使用较粗的网格。在 [GPU](thermal-conductivity.md#on-a-gpu) 上，这些矩阵能放进显存就留在显存里，放不下时存放在机器的内存中。

温度只有几开尔文时，只剩下波长很长的声子，而较粗的网格不包含它们。这时矩阵没有有意义的解，MDAPY 会报错，而不是返回一个数。

## 相干贡献 { #coherences }

到这里为止，每个声子都像一个粒子，以群速度携带热量。如果晶体有许多频率相近的模式，波还能在同一波矢的两个模式之间传递热量（[Simoncelli 等 (2022)](../reference/references.md#simoncelli2022)）。在热导率较低的复杂晶体中，这一部分很重要；在玻璃中，剩下的就是这一部分。无论用哪种方法，它都保存在 `kappa_coherences` 中，总热导率是两者之和：

```python
alloy_potential = EAM.zhou(["Cu", "Ni"])
disordered = build_crystal("fcc", 3.58, elements="Cu", repeat=(2, 1, 1)).with_columns(
    element=["Ni", "Cu", "Cu", "Ni", "Cu", "Ni", "Ni", "Cu"]
)
disordered = minimize(
    disordered, alloy_potential, cell="full", max_stress=1e-4, max_force=1e-6
).system
result = thermal_conductivity(
    constants_of(disordered, alloy_potential, (2, 3, 3), 12, 2.8), temperatures, mesh=3
)
total = result.kappa + result.kappa_coherences

with plot.style():
    fig, (left, right) = plot.figure("single", ncols=2)
    left.plot(temperatures, direct.kappa[:, 0, 0], label="direct")
    left.plot(temperatures, relaxed.kappa[:, 0, 0], label="relaxation")
    left.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    left.legend()
    carried = np.trace(result.kappa, axis1=1, axis2=2) / 3
    coherent = np.trace(result.kappa_coherences, axis1=1, axis2=2) / 3
    right.plot(temperatures, carried, label="group velocities")
    right.plot(temperatures, coherent, label="coherences")
    right.set(xlabel="Temperature (K)", ylabel="κ (W/(m K))", ylim=(0, None))
    right.legend()
    plot.save(fig, "images/heat-direct", formats=("png",))
```

![铜的直接求解结果，以及合金中的相干贡献](images/heat-direct.png)

*左：铜在弛豫时间近似下和直接求解得到的热导率。右：含四个铜原子和四个镍原子的晶胞。以群速度携带的热量按 1/T 下降，相干贡献下降得更慢，在总热导率中的比例从 100 K 时的 5% 增加到 800 K 时的 15%。*

在铜这样的简单晶体中，相干贡献是网格带来的小误差。对称性高的网格中，有许多波矢处的两个模式频率相同，MDAPY 把这两个模式之间的交换算在这里。网格越密，这类波矢所占的比例越小：300 K 时，铜的相干贡献在网格为 9 时是 0.40 W/(m K)，网格为 19 时是 0.21 W/(m K)，其中 0.12 来自频率不同的模式。

## 各部分如何相加 { #how-these-add-up }

声子、质量和边界引起的散射直接相加：模式的寿命由 `gamma`、`gamma_masses` 与 `gamma_boundary` 之和决定。所有参数可以一起使用，两种方法都支持。各部分保存在哪里，见[结果表](thermal-conductivity.md#results)。

## 定义 { #definition }

沿用[三声子散射](thermal-conductivity.md#definition)的记号。设晶胞中原子 $b$ 的质量方差为 $g_b = \langle (m_b/\langle m_b\rangle - 1)^2 \rangle$，它对模式的散射率为（[Tamura (1983)](../reference/references.md#tamura1983)）

$$
2\Gamma^{\mathrm m}_\lambda = \frac{\pi}{2N}\, \omega_\lambda^2 \sum_{\lambda'}
\delta(\omega_\lambda - \omega_{\lambda'}) \sum_b g_b
\Big|\sum_\alpha e^*_{b\alpha}(\lambda)\, e_{b\alpha}(\lambda')\Big|^2 ,
$$

相距 $L$ 的边界引起的散射率为 $2\Gamma^{\mathrm b}_\lambda =
|\mathbf v_\lambda|/L$。天然同位素的方差由 [NIST 标准参考数据库 144](https://www.nist.gov/pml/atomic-weights-and-isotopic-compositions-relative-atomic-masses) 中的同位素组成和质量算出，其中的组成来自 IUPAC（[Berglund 和 Wieser (2011)](../reference/references.md#berglund2011)）。

存在温度梯度时，每个模式的占据数改变 $-\,(\partial n_\lambda/\partial T)\,\mathbf F_\lambda\cdot\nabla T$。矢量 $\mathbf F_\lambda$ 就是 `mean_free_paths`，在弛豫时间近似下等于 $\mathbf v_\lambda \tau_\lambda$。直接求解时由下式得到（[Chaput (2013)](../reference/references.md#chaput2013)）：

$$
\sum_{\lambda'} \Omega_{\lambda\lambda'}\, s_{\lambda'} \omega_{\lambda'} \mathbf F_{\lambda'}
= s_\lambda \omega_\lambda \mathbf v_\lambda, \qquad
s_\lambda = \sqrt{n_\lambda (n_\lambda + 1)},
$$

其中 $\Omega$ 是对称的碰撞矩阵，对角元为 $2\Gamma_\lambda$，其他矩阵元来自一个模式到另一个模式的散射。MDAPY 把方程约化到不可约波矢上，用共轭梯度法求解。两种方法的热导率都是

$$
\kappa_{\alpha\beta} = \frac{1}{NV} \sum_\lambda C_\lambda\, v_{\lambda\alpha} F_{\lambda\beta} .
$$

频率相同的模式以平均值与其他模式交换。如果它们的速度与平均值不同，例如在布里渊区边界上速度相反，这个差值就按寿命衰减。

相干贡献由同一波矢的两个模式 $s$ 和 $s'$ 之间的速度算符得到（[Simoncelli 等 (2019)](../reference/references.md#simoncelli2019)、[(2022)](../reference/references.md#simoncelli2022)）：

$$
\mathbf V_{ss'}(\mathbf q) = \frac{1}{\omega_s + \omega_{s'}}
\Big\langle e_s \Big| \frac{\partial D(\mathbf q)}{\partial \mathbf q} \Big| e_{s'} \Big\rangle ,
$$

其中 $D$ 是动力学矩阵，它的相位取自原子的位置，而不是原子所在晶胞的位置。这样，总热导率与晶胞的选法无关。总热导率为

$$
\kappa^{\mathrm{total}}_{\alpha\beta} = \frac{1}{NV} \sum_{\mathbf q s s'}
\frac{\omega_s + \omega_{s'}}{4} \Big(\frac{C_s}{\omega_s} + \frac{C_{s'}}{\omega_{s'}}\Big)
\,\mathrm{Re}\big(V^\alpha_{ss'} V^{\beta *}_{ss'}\big)\,
\frac{\Gamma_s + \Gamma_{s'}}{(\omega_s - \omega_{s'})^2 + (\Gamma_s + \Gamma_{s'})^2} ,
$$

`kappa_coherences` 就是这个总量减去弛豫时间近似下由群速度得到的热导率。

!!! quote "请引用"

    质量引起的散射请引用 [Tamura (1983)](../reference/references.md#tamura1983)，直接求解请引用 [Chaput (2013)](../reference/references.md#chaput2013)，相干贡献请引用 [Simoncelli 等 (2019)](../reference/references.md#simoncelli2019)。

<!-- translated from 4dd5d998005e -->

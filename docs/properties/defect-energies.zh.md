# 缺陷能量

`vacancy_formation_energy`、`interstitial_formation_energy`、`surface_energy`、`stacking_fault_energy` 和 `gamma_surface` 用计算器弛豫[结构构建器](../structures/build/defects.md)生成的构型，给出其缺陷能量。半导体或绝缘体中带电荷的缺陷另有页面：[带电缺陷](charged-defects.md)。

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import (
    gamma_surface,
    interstitial_formation_energy,
    stacking_fault_energy,
    surface_energy,
    vacancy_formation_energy,
)

copper = EAM.zhou(["Cu"])
a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(4, 4, 4))
vacancy_formation_energy(crystal, copper).energy  # eV，约 1.28

# 多一个原子：两个原子沿 [100] 共享一个位置，或一个原子处于其他原子之间
interstitial_formation_energy(crystal, copper, dumbbell=(1, 0, 0)).energy  # 约 3.4
interstitial_formation_energy(crystal, copper, (a / 2, 0, 0)).energy  # 八面体间隙

layers = build_crystal(
    "fcc",
    a,
    elements="Cu",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(2, 3, 4),
)
surface_energy(layers, copper).energy  # J/m²，(111) 表面

# (111) 面上沿 [11-2] 的广义层错能
curve = stacking_fault_energy(layers, copper, [a * np.sqrt(6) / 2, 0, 0], points=13)
curve.energy[4]  # J/m²，1/6 [11-2] 处的内禀层错

# 面内每种滑移在其一个周期内的能量
period = build_crystal(
    "fcc",
    a,
    elements="Cu",
    orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)],
    repeat=(1, 1, 4),
)
surface = gamma_surface(period, copper, (12, 6))
surface.at([a / np.sqrt(6), 0, 0])  # J/m²，任意滑移：同一层错
```

用 `plot.stacking_fault` 绘出曲线：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.stacking_fault(curve, ax=ax)
    plot.save(fig, "images/stacking-fault-energy", formats=("png",))
```

![铜的广义层错能](images/stacking-fault-energy.png)

*铜在 (111) 面上沿 [11-2] 滑移一个完整晶格矢量时的能量：第一个极大值处为不稳定层错，沿途三分之一处的局部极小值为内禀层错，三分之二处能量最高，此时两半的原子彼此正对叠放。*

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `vacancy_formation_energy(crystal, calculator, *, atom=0, cell=None, max_force=1e-4, max_steps=10000)` | 完美晶体 `crystal`、被移除的原子 `atom`，以及盒子如何弛豫（[能量最小化](../simulation/minimize.md)的 `cell`） |
| `interstitial_formation_energy(crystal, calculator, position=None, *, dumbbell=None, atom=0, separation=None, cell=None, max_force=1e-4, max_steps=10000)` | 单一元素的完美晶体 `crystal`，以及添加原子的位置 `position`（Å），或在 `atom` 处的 `dumbbell`（哑铃构型）的方向，其两个原子在弛豫前相距 `separation` Å（默认为最近距离的 0.85 倍） |
| `surface_energy(crystal, calculator, *, axis=2, vacuum=15.0, max_force=1e-4, max_steps=10000)` | 周期晶体 `crystal`、横穿平板的盒子矢量 `axis`，以及沿它添加的真空厚度 `vacuum`（Å） |
| `stacking_fault_energy(crystal, calculator, direction, *, points=21, height=None, axis=2, relax=True, max_force=1e-4, max_steps=10000)` | 层错面垂直于笛卡尔轴 `axis` 的晶体 `crystal`、滑移矢量 `direction`（Å）、从 0 到整个矢量的点数 `points`、层错的分数高度 `height`（默认 0.5），以及原子是否沿法向弛豫 |
| `gamma_surface(crystal, calculator, points, *, height=None, axis=2, relax=True, max_force=1e-4, max_steps=10000)` | 同 `stacking_fault_energy`，`points` 为沿面内两个盒子矢量的点数：盒子应为该面的一个周期 |

`max_force`（eV/Å）和 `max_steps` 是每次[能量最小化](../simulation/minimize.md)（用 FIRE）的设置；最小化不收敛时抛出错误。晶体必须足够大，使缺陷不与其周期镜像相遇，平板要足够厚，使两个表面彼此感受不到。当晶体沿层错法向周期时，盒子随上半部分移动，使盒子中只有一个层错（见 [`slip`](../structures/build/defects.md)）；否则层错位于两个自由表面之间，它们的能量在作差时抵消。

!!! warning "`EAM.zhou` 的铜随晶体尺寸变化"
    这个铜势函数的截断半径紧挨着一个近邻壳层，微小的应变就会使能量突变。层错会使晶体略有应变，因此晶体沿法向从 6 个晶胞增加到 30 个时，层错能从 24.5 降到 20.0 mJ/m²；`repeat` 从 3 增加到 6 时，空位形成能从 1.280 降到 1.271 eV。本页示例用它只是因为不需要势函数文件。要报告数值时，请选用在截断半径处平滑趋于零的势函数，并确认结果不再随尺寸变化。

## 结果 { #results }

| 结果 | 属性 |
|---|---|
| `VacancyResult` | `energy` (eV)、`perfect` 和 `defect` 的能量 (eV)、弛豫后的 `system` |
| `InterstitialResult` | `energy` (eV)、`perfect` 和 `defect` 的能量 (eV)、弛豫前（`initial`）和弛豫后（`system`）的缺陷构型，添加的原子在最后 |
| `SurfaceResult` | `energy` (J/m²)、`bulk` 和 `slab` 能量 (eV)、一个表面的面积 `area` (Å²)、弛豫后的 `system` |
| `StackingFaultResult` | 滑移矢量的比例 `fraction`、`displacement` (P, 3)（Å）、相对于无滑移的能量 `energy` (P,)（J/m²）、层错面积 `area` (Å²) |
| `GammaSurfaceResult` | γ 面周期的矢量 `vectors` (2, 3)（Å）、滑移为第一矢量的 i/n1 和第二矢量的 j/n2 处的能量 `energy` (n1, n2)（J/m²）、层错面积 `area` (Å²)；`at(displacement)` 由通过各点的 Fourier 级数给出任意滑移矢量 (P, 3)（Å）的能量（J/m²） |

[示例](../examples/gamma-surface.md)绘出 γ 面，[Peierls–Nabarro 模型](peierls-nabarro.md)用它们处理位错芯。

## 错误 { #errors }

晶体少于两个原子、间隙原子计算的晶体含几种元素、表面计算的晶体非周期、真空不为正、沿某方向的点数少于两个、层错面不垂直于该轴、轴未知，以及最小化不收敛时，它们抛出 `InvalidParameter`。

## 定义 { #definition }

记 $E_N$ 为 $N$ 个原子的完美晶体的能量、$E_{N-1}$ 为带一个空位的晶体的能量（两者都弛豫），则

$$
E_v = E_{N-1} - \frac{N-1}{N} E_N
$$

是空位形成能；记 $E_{N+1}$ 为多一个原子的晶体的能量，则

$$
E_i = E_{N+1} - \frac{N+1}{N} E_N
$$

是间隙原子形成能。处于高对称位置的间隙原子即使该位置不是能量极小值也会停在那里；要弄清楚，应扰动 `initial` 后再做最小化。

记 $E_\text{slab}$ 为用真空打开并弛豫后的晶体能量、$E_\text{bulk}$ 为同一晶体无真空时的能量、$A$ 为两个表面各自的面积，则表面能为

$$
\gamma_s = \frac{E_\text{slab} - E_\text{bulk}}{2A} .
$$

滑移 $f\,\mathbf d$（滑移矢量 $\mathbf d$，即 `direction`，的比例 $f$ 从 0 到 1）处的广义层错能为

$$
\gamma(f) = \frac{E(f\,\mathbf d) - E(0)}{A},
$$

其中 $E(f\,\mathbf d)$ 是晶体在层错面两侧滑移 $f\,\mathbf d$ 后的能量，$E(0)$ 是完美晶体的能量，$A$ 是盒子中层错面的面积，每个构型只沿层错面法向弛豫：`movable` 列使原子在面内保持不动，同 LAMMPS 的 `fix setforce 0 0
NULL`。在 fcc 中沿 $[11\bar2]$，曲线的第一个极大值为不稳定层错能，$\tfrac16[11\bar2]$ 处为内禀层错能。γ 面就是面内任意滑移矢量所对应的这一能量。

## 另见 { #see-also }

- [晶界能](grain-boundary-energy.md)。

<!-- translated from 2d65a1c3277f -->

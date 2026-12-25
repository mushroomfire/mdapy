# 缺陷能量

这些函数计算产生一个缺陷所需的能量。缺陷可以是空位、间隙原子、表面、层错，或某个面内的任意滑移。每个函数在给定的晶体中构建缺陷，用[计算器](../simulation/potentials/calculators.md)弛豫原子，再把能量与完美晶体比较。

半导体或绝缘体中的缺陷还可以带电荷，这类缺陷见[带电缺陷](charged-defects.md)。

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

`plot.stacking_fault` 绘制这条曲线：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.stacking_fault(curve, ax=ax)
    plot.save(fig, "images/stacking-fault-energy", formats=("png",))
```

![铜的广义层错能](images/stacking-fault-energy.png)

*铜的上半部分在 (111) 面上沿 [11-2] 滑移一个完整晶格矢量时的能量。第一个极大值对应不稳定层错，滑移三分之一处的局部极小值对应内禀层错。能量在三分之二处最高，此时上下两半的原子正对着叠在一起。*

## 晶体的尺寸 { #size-of-the-crystal }

晶体必须足够大，使缺陷感受不到自己的周期镜像；平板必须足够厚，使它的两个表面互不影响。可以换更大的晶体重算一次来检验。

如果晶体沿层错面法向是周期的，盒子会随上半部分一起移动，因此晶体中只有一个层错（见 [`slip`](../structures/build/defects.md)）。如果沿该方向不是周期的，层错就位于两个自由表面之间，表面的能量在作差时抵消。

!!! warning "`EAM.zhou` 的铜势函数对尺寸很敏感"
    这个势函数在一个近邻壳层附近突然截断，因此很小的应变就会使能量发生跳变。层错会使晶体略有应变。当晶体沿法向从 6 个晶胞增加到 30 个时，层错能从 24.5 降到 20.0 mJ/m²；`repeat` 从 3 增加到 6 时，空位形成能从 1.280 降到 1.271 eV。示例使用这个势函数，是因为它不需要文件。要报告数值时，请使用在截断半径处平滑趋于零的势函数。

## 参数 { #parameters }

| 函数 | 参数 |
|---|---|
| `vacancy_formation_energy(crystal, calculator, *, atom=0, cell=None, max_force=1e-4, max_steps=10000)` | `crystal`：完美晶体。`atom`：要移除的原子。`cell`：盒子怎样弛豫，与[能量最小化](../simulation/minimize.md)中相同；默认保持不变 |
| `interstitial_formation_energy(crystal, calculator, position=None, *, dumbbell=None, atom=0, separation=None, cell=None, max_force=1e-4, max_steps=10000)` | `crystal`：单一元素的完美晶体，带有 `element` 列。给出 `position`（添加的原子的位置，单位 Å）或 `dumbbell`（共享 `atom` 位置的两个原子的连线方向），只给一个。`separation`：这两个原子弛豫前的距离，单位 Å，默认为最近邻距离的 0.85 倍 |
| `surface_energy(crystal, calculator, *, axis=2, vacuum=15.0, max_force=1e-4, max_steps=10000)` | `crystal`：各方向都周期的晶体。`axis`：沿哪个盒子矢量切开晶体。`vacuum`：真空层厚度，单位 Å |
| `stacking_fault_energy(crystal, calculator, direction, *, points=21, height=None, axis=2, relax=True, max_force=1e-4, max_steps=10000)` | `crystal`：层错面垂直于笛卡尔轴 `axis` 的晶体。`direction`：滑移矢量，单位 Å。`points`：从 0 到整个滑移矢量之间计算多少个滑移。`height`：层错的分数高度，默认 0.5。`relax`：原子是否沿法向弛豫 |
| `gamma_surface(crystal, calculator, points, *, height=None, axis=2, relax=True, max_force=1e-4, max_steps=10000)` | 与 `stacking_fault_energy` 相同，但 `points` 是沿面内两个盒子矢量的滑移数。盒子应为该面的一个周期 |

`max_force`（eV/Å）和 `max_steps` 是每次[弛豫](../simulation/minimize.md)的限制。

## 结果 { #results }

| 结果 | 属性 |
|---|---|
| `VacancyResult` | `energy`，单位 eV；两个晶体的能量 `perfect` 和 `defect`，单位 eV；弛豫后的 `system` |
| `InterstitialResult` | `energy`，单位 eV；能量 `perfect` 和 `defect`，单位 eV；含间隙原子的晶体在弛豫前（`initial`）和弛豫后（`system`）的结构，添加的原子排在最后 |
| `SurfaceResult` | `energy`，单位 J/m²；能量 `bulk` 和 `slab`，单位 eV；一个表面的面积 `area`，单位 Å²；弛豫后的 `system` |
| `StackingFaultResult` | 占滑移矢量的比例 `fraction`，(P,)；`displacement`，单位 Å，(P, 3)；相对于无滑移时的能量 `energy`，单位 J/m²，(P,)；层错的面积 `area`，单位 Å² |
| `GammaSurfaceResult` | γ 面的两个周期矢量 `vectors`，单位 Å，(2, 3)；`energy`，单位 J/m²，(n1, n2)，其中 (i, j) 项对应的滑移是第一个矢量的 i/n1 加第二个矢量的 j/n2；层错的面积 `area`，单位 Å²。`at(displacement)` 返回任意滑移矢量的能量，单位 J/m²，滑移矢量的单位为 Å，(P, 3)；能量由通过各计算点的 Fourier 级数得到 |

这个[示例](../examples/gamma-surface.md)绘制 γ 面。[Peierls–Nabarro 模型](peierls-nabarro.md)用 γ 面计算位错芯。

## 定义 { #definition }

**空位。** 设 $E_N$ 为 $N$ 个原子的完美晶体的能量，$E_{N-1}$ 为含一个空位的晶体的能量，两者都已弛豫。空位形成能为

$$
E_v = E_{N-1} - \frac{N-1}{N} E_N.
$$

**间隙原子。** 设 $E_{N+1}$ 为多一个原子的晶体的能量，间隙原子形成能为

$$
E_i = E_{N+1} - \frac{N+1}{N} E_N.
$$

在高对称位置上，间隙原子的受力可能为零，而该位置并不是能量极小值。要判断这一点，可以把 `initial` 中的原子随机移动一点，再对得到的结构做能量最小化。

**表面。** 用真空层切开晶体并弛豫，得到能量 $E_\text{slab}$。设 $E_\text{bulk}$ 为同一晶体没有真空层时的能量，$A$ 为两个表面中每一个的面积，则表面能为

$$
\gamma_s = \frac{E_\text{slab} - E_\text{bulk}}{2A} .
$$

**层错。** 层错面以上的一半滑移 $f\,\mathbf d$，其中 $f$ 是占滑移矢量 $\mathbf d$（`direction`）的比例，从 0 到 1。广义层错能为

$$
\gamma(f) = \frac{E(f\,\mathbf d) - E(0)}{A},
$$

其中 $E(f\,\mathbf d)$ 是滑移后晶体的能量，$E(0)$ 是没有滑移的晶体的能量，$A$ 是盒子中层错面的面积。原子只沿该面的法向弛豫，因此不会滑回原处。MDAPY 用 `movable` 列实现这一点，作用与 LAMMPS 的 `fix setforce 0 0 NULL` 相同。在 fcc 中，沿 $[11\bar2]$ 的曲线的第一个极大值是不稳定层错能，$\tfrac16[11\bar2]$ 处的值是内禀层错能。γ 面给出面内每个滑移矢量的这一能量。

## 错误 { #errors }

以下情况抛出 `InvalidParameter`：

- 计算空位或间隙原子时，晶体的原子少于两个；
- 计算间隙原子时，晶体含有几种元素，或 `position` 和 `dumbbell` 同时给出或都没有给出；
- 计算表面时，晶体不是各方向都周期，或 `vacuum` 不为正；
- 计算层错时，某个方向上的点少于两个，或层错面不垂直于 `axis`；
- `axis` 未知；
- 弛豫在 `max_steps` 步内不收敛。

在没有 `element` 列的晶体中计算间隙原子时，抛出 `MissingProperty`。

## 另见 { #see-also }

- [晶界能](grain-boundary-energy.md)。

<!-- translated from ec6034731ad7 -->

# 晶界能

`grain_boundary_energy` 寻找立方或六方晶体[晶界](../structures/build/grain-boundaries.md)的结构及其能量。两个晶粒可以相对滑移，晶界上的原子可多可少，每种选择都弛豫到各自的结构；该函数尝试很多种，逐一用计算器弛豫，保留能量最低者。

```python
from mdapy.build import GrainBoundary, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import grain_boundary_energy

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu")
boundary = GrainBoundary((0, 0, 1), 5, (3, 1, 0))

result = grain_boundary_energy(crystal, boundary, copper, thickness=20)
result.energy  # J/m²，约 0.781
result.excess_volume  # Å，约 0.41
result.system  # 弛豫后的结构
```

不同的初始构型弛豫到的能量相差很大，因此只把切出的两个晶粒弛豫一次是不够的：

```python
import numpy as np

np.sort(result.energies)[[0, -1]]  # J/m²，各初始构型中最低和最高者
```

按[中心对称参数](../analysis/csp.md)显示晶界处的原子：

```python
from mdapy.identify import CentroSymmetryParameter
from mdapy.transform import replicate
from mdapy.visualization import render, write_png

wide = replicate(result.system, (2, 6, 1))
csp = CentroSymmetryParameter().compute(wide).csp
z = wide["positions"][:, 2]
near = np.abs(z - wide.box.matrix[2, 2] / 2) < 12
write_png(
    "images/grain-boundary-energy.png",
    render(wide, atoms=near, color=csp, colormap="plasma", value_range=(0, 12),
           view="right", box=False, width=1000, height=500, legend="CSP (Å²)"),
)  # fmt: skip
```

![弛豫后的晶界](images/grain-boundary-energy.png)

*沿 [001] 看到的铜的弛豫晶界 Σ5 (310)，一排风筝形结构单元；远离晶界的原子参数为零，即完美晶体的值。*

## 先处理晶体 { #the-crystal-first }

晶体必须取计算器的晶格常数：若带应变，应变能会加到晶界能上。先弛豫晶胞：

```python
from mdapy.simulation import minimize

crystal = minimize(crystal, copper, cell="isotropic", max_stress=1e-4).system
```

六方晶体用 `cell="axes"`，它同时弛豫 c/a。晶体应力超过 0.1 GPa 时给出警告。

## 六方晶体的孪晶 { #twins-of-hexagonal-crystals }

```python
from mdapy.build import TwinBoundary

potential = EAM.zhou(["Mg"])
magnesium = build_crystal("hcp", 3.209, c=5.211, elements="Mg")
magnesium = minimize(magnesium, potential, cell="axes", max_stress=1e-4).system
twin = grain_boundary_energy(
    magnesium, TwinBoundary((1, 1, -2, 2)), potential, thickness=20, spacing=1.0
)
twin.energy  # J/m²，约 0.106
```

## 参数 { #parameters }

`grain_boundary_energy(crystal, boundary, calculator, *, spacing=0.7, repeat=(1, 1), thickness=30.0, max_force=1e-3, max_steps=10000)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 立方或六方晶胞，要求同 [`build_bicrystal`](../structures/build/grain-boundaries.md#parameters)，且有反演中心 |
| `boundary` | `GrainBoundary` 或 `TwinBoundary` | | | [晶界](../structures/build/grain-boundaries.md) |
| `calculator` | `Calculator` | | | 能计算能量、力和维里的任意[计算器](../simulation/potentials/calculators.md) |
| `spacing` | float64 | `0.7` | Å | 尝试的平移之间的最大间距 |
| `repeat` | 2 个 int32 | `(1, 1)` | | 晶胞中晶界的周期数 |
| `thickness` | float64 | `30.0` | Å | 搜索中每个晶粒的厚度 |
| `max_force` | float64 | `1e-3` | eV/Å | 最后一轮最小化的收敛判据 |
| `max_steps` | int32 | `10000` | | 每次最小化的最大步数 |

初始构型包括：第二个晶粒在晶界周期上的网格平移（去掉对称性使之等价的）；在晶体两个原子面之间切割的每一种方式；对单一原子种类，移除 0 到一整个晶面的原子，超过一整个晶面后晶界重复。每个初始构型用 [`minimize(cell="c")`](../simulation/minimize.md) 弛豫，其中两个晶粒彼此分开并滑移，而晶界面保持晶体的晶格。能量最低的几个再用两倍厚度的晶粒弛豫到 `max_force`，其中最小者为结果。

初始构型数随晶界周期、`repeat` 和一个面的原子数增长。铜、铁、钨的六个晶界，`spacing` 取 0.7 与 0.35 Å 时能量一致到 0.1 mJ/m²。共价晶体需要更细的网格，因为很少有初始构型能达到没有断键的结构：用 Tersoff (1988) 势函数的硅 Σ5 (310)，在 1.0、0.7、0.35 Å 时给出 1.09、0.654 和 0.632 J/m²。应减小 `spacing`，直到能量不再变化。

## 结果 { #results }

一个 `GrainBoundaryResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `energy` | float64 | J/m² | 用两倍 `thickness` 的晶粒找到的单位面积最低能量 |
| `energy_ev` | float64 | eV/Å² | 同上 |
| `excess_volume` | float64 | Å | 晶界增加的单位面积体积 |
| `translation` | (2,) float64 | Å | 弛豫结构中第二个晶粒的平移，相差周期整数倍的视为相同；搜索起点在 `translations` 中 |
| `removed` | int32 | | 晶界处移除的原子数 |
| `fraction` | float64 | | 同上，表示为占一个晶面的比例，0 到 1 |
| `area` | float64 | Å² | 晶界面积 |
| `converged` | bool | | 两倍厚度是否使能量变化小于 5 mJ/m² 或 1 % |
| `thickness_change` | float64 | J/m² | 该变化量 |
| `system` | `System` | | 弛豫后的结构，带 `grain` 列和两个相同的晶界 |
| `translations` | (C, 2) float64 | Å | 每个初始构型起始时的平移 |
| `removals` | (C,) int64 | | 每个初始构型移除的原子数 |
| `energies` | (C,) float64 | J/m² | 每个初始构型弛豫到的能量；失败处为 NaN |
| `excess_volumes` | (C,) float64 | Å | 每个初始构型弛豫后的过剩体积 |

`converged` 为 false 时给出警告：应增大 `thickness`。

## 局限 { #limits }

- 能量是所尝试结构中的最低值，因此是真实值的上界。对铜，Frolov 等人通过高温模拟发现了 Σ5 (310) 和 (210) 的分裂风筝结构，能量为 0.911 和 0.936 J/m²：(210) 的该结构低于这里找到的风筝结构，而本搜索找不到它。
- 有些晶界在几个周期上重构，单周期晶胞容纳不下。用 `repeat` 可使晶胞更大，并可移除一个原子面的一部分；整个面的初始构型仍按周期重复，它们弛豫到的结构也是如此。
- 晶粒较薄时，盒子中的两个晶界可能降低彼此的能量，或移动、相遇后只剩完美晶体或单一平板，如镁的 {10-12} 孪晶晶界在 15 Å 晶粒中的情况。此时 `energies` 中有过低的值，低至零。结果则不会：晶界扫过某个晶粒中心的结构不被采用。
- 温度为 0 K。
- `EAM.zhou` 的势函数在 fcc 第五壳层附近结束而未归零，因此能量带有约 0.1 mJ/m² 的台阶。

## 化合物 { #compounds }

化合物需要有反演中心，如岩盐、CsCl 和 L1<sub>2</sub>；没有时（如闪锌矿），盒子的两个晶界不同，只能定义它们能量的平均值。此时不移除原子，只尝试保持组分的切割：原子与晶体不同的晶界，其能量取决于原子的化学势。

## 验证 { #checks }

用 [Mishin et al. 2001](../reference/references.md#mishin2001) 势函数的铜，对比 [Frolov et al. 2013](../reference/references.md#frolov2013) 的风筝结构：

| 晶界 | 能量 (J/m²) | 文献值 | 过剩体积 (Å) | 文献值 |
|---|---|---|---|---|
| Σ5 (310) | 0.9048 | 0.9047 | 0.316 | 0.316 |
| Σ5 (210) | 0.9511 | 0.951 | 0.322 | 0.322 |

用 Mendelev 和 Ackland (2007) 势函数的锆孪晶（a = 3.234 Å、c/a = 1.598），对比 [MacKain et al. 2017](../reference/references.md#mackain2017)：

| 孪晶 | 能量 (J/m²) | 文献值 |
|---|---|---|
| {10-11} | 0.150 | 0.150 |
| {11-22} | 0.210 | 0.209 |
| {10-12} | 0.265 | 0.264 |
| {11-21} | 0.144 | 0.144 |

用 Tersoff (1988) 势函数的硅 Σ5 (310)，在 `spacing` 为 0.35 Å 时给出 0.632 J/m²，Lazebnykh 和 Mysovsky（[arXiv:1308.3802](https://arxiv.org/abs/1308.3802)）给出 0.63。对 Σ3 (211) 和 Σ29 (520)，他们给出 0.69 和 0.77 J/m²，而单周期晶胞、0.7 Å 的搜索给出 0.96 和 1.02：它没有找到他们的结构。

从同样的初始构型、用同一势函数，LAMMPS（沿 z、xz 和 yz 的 `fix box/relax`）把铜和硅的晶界以及 hcp 晶体中的四种孪晶弛豫到与 MDAPY 相同的能量，精度为 10<sup>-5</sup> J/m² 或更好。共格孪晶的能量与弛豫后的 [`twin_lamellae`](../structures/build/polycrystals.md) 一致。

## 错误 { #errors }

晶体不是晶界所需的晶胞或没有反演中心、化合物的组分没有任何切割能保持，以及 `spacing`、`thickness` 或 `max_force` 不为正时，抛出 `InvalidParameter`；当没有任何初始构型弛豫成功（例如 `max_steps` 太少），或在所有构型中两个晶界都相遇时，抛出 `CalculationFailed`。

## 定义 { #definition }

记 $E$ 和 $V$ 为含 $N$ 个原子和两个面积为 $A$ 的晶界的弛豫盒子的能量和体积，$e$ 和 $v$ 为晶体每个原子的能量和体积，则

$$
\gamma = \frac{E - N e}{2A}, \qquad [V] = \frac{V - N v}{2A}
$$

分别是晶界能和晶界过剩体积。

## 另见 { #see-also }

- [晶界](../structures/build/grain-boundaries.md)，用于构建晶界。
- [缺陷能量](defect-energies.md)，用于表面和层错。

<!-- translated from 089913639f49 -->

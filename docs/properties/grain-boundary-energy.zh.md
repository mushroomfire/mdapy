# 晶界能

两个晶粒的取向和它们之间的界面还不能完全确定一个[晶界](../structures/build/grain-boundaries.md)。两个晶粒还可以沿界面相对滑移，晶界处的原子也可以多一些或少一些。每种选择都弛豫到不同的结构，能量也不同。`grain_boundary_energy` 对立方或六方晶体尝试许多种选择，用计算器逐一弛豫，返回能量最低的结构。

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

这个搜索不能省略，因为不同的初始结构弛豫后能量相差很大：

```python
import numpy as np

np.sort(result.energies)[[0, -1]]  # J/m²，各初始构型中最低和最高者
```

下面绘制弛豫后的晶界，原子按[中心对称参数](../analysis/csp.md)着色：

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

*铜的 Σ5 (310) 晶界弛豫后的结构，沿 [001] 观察。晶界处的原子构成一排风筝形结构。远离晶界处，该参数为零，与完美晶体相同。*

## 先弛豫晶体 { #the-crystal-first }

晶体必须采用计算器给出的晶格常数，否则晶体带有应变，应变能会加到晶界能上。请先弛豫晶胞：

```python
from mdapy.simulation import minimize

crystal = minimize(crystal, copper, cell="isotropic", max_stress=1e-4).system
```

六方晶体用 `cell="axes"`，它同时弛豫 c/a。如果晶体的某个应力超过 0.1 GPa，MDAPY 会给出警告。

## 六方晶体的孪晶 { #twins-of-hexagonal-crystals }

对孪晶界，传入带有孪晶面的 `TwinBoundary`：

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
| `crystal` | `System` | | | 立方或六方晶胞，与 [`build_bicrystal`](../structures/build/grain-boundaries.md#parameters) 相同。它必须有反演中心 |
| `boundary` | `GrainBoundary` 或 `TwinBoundary` | | | [晶界](../structures/build/grain-boundaries.md) |
| `calculator` | `Calculator` | | | 任意能给出能量、力和维里的[计算器](../simulation/potentials/calculators.md) |
| `spacing` | float64 | `0.7` | Å | 所尝试的晶粒平移之间的最大间距 |
| `repeat` | 2 个 int32 | `(1, 1)` | | 晶胞中沿两个方向各包含多少个晶界周期 |
| `thickness` | float64 | `30.0` | Å | 搜索时每个晶粒的厚度 |
| `max_force` | float64 | `1e-3` | eV/Å | 最后几次弛豫结束时剩余的最大力 |
| `max_steps` | int32 | `10000` | | 每次弛豫的最大步数 |

### 怎样搜索 { #how-it-searches }

各个初始结构在三方面不同：

- **平移。** 第二个晶粒沿晶界平移。所有平移构成覆盖一个晶界周期的网格，对称等价的平移只取一个。
- **切割位置。** 如果晶体可以在不同的原子面之间切开，就尝试所有切法。
- **原子数。** 对只含一种原子的晶体，晶界处的原子逐个移除。第一个初始结构移除的原子刚好使任意两个原子的距离不小于晶体最近邻距离的一半。最后一个比它多移除一整个晶面，再往后就会重复前面的晶界。

每个初始结构用 [`minimize(cell="c")`](../simulation/minimize.md) 弛豫。这样晶粒可以相互远离和滑移，而晶界面内的晶格保持与晶体相同。能量最低的几个晶界再用两倍厚的晶粒弛豫到 `max_force`，其中最低的能量就是结果。

### 搜索要多细 { #how-fine-the-search-must-be }

初始结构的数目随晶界周期、`repeat` 和每个晶面的原子数增加。对铜、铁和钨的六种晶界，`spacing` 取 0.7 Å 和 0.35 Å 得到的能量相差不超过 0.1 mJ/m²。

共价晶体需要更细的网格，因为只有少数初始结构能弛豫到没有断键的结构。对使用 Tersoff (1988) 势函数的硅的 Σ5 (310)，网格为 1.0、0.7 和 0.35 Å 时，搜索分别给出 1.09、0.654 和 0.632 J/m²。请减小 `spacing`，直到能量不再变化。

## 结果 { #results }

函数返回 `GrainBoundaryResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `energy` | float64 | J/m² | 找到的最低的单位面积能量，晶粒厚度为 `thickness` 的两倍 |
| `energy_ev` | float64 | eV/Å² | 同一能量，单位不同 |
| `excess_volume` | float64 | Å | 晶界增加的体积，除以面积 |
| `translation` | (2,) float64 | Å | 弛豫后的结构中第二个晶粒的平移，在一个周期以内。搜索开始时的平移见 `translations` |
| `removed` | int32 | | 晶界处移除的原子数 |
| `fraction` | float64 | | 移除的原子数占一个晶面的比例，从 0 到 1，不计整个的晶面 |
| `area` | float64 | Å² | 晶界的面积 |
| `converged` | bool | | 晶粒加厚一倍时，能量的变化是否小于 5 mJ/m² 或小于 1 % |
| `thickness_change` | float64 | J/m² | 上述变化：晶粒加厚后的能量减去厚度为 `thickness` 时的能量 |
| `system` | `System` | | 弛豫后的结构，带有 `grain` 列。其中有两个等价的晶界 |
| `translations` | (C, 2) float64 | Å | 每个初始结构弛豫前的平移 |
| `removals` | (C,) int64 | | 每个初始结构移除的原子数 |
| `energies` | (C,) float64 | J/m² | 每个初始结构弛豫后的能量；失败时为 NaN |
| `excess_volumes` | (C,) float64 | Å | 每个初始结构弛豫后的过剩体积 |

如果 `converged` 为 `False`，还会收到一条警告。这时请增大 `thickness`。

## 局限 { #limits }

- **真实的能量可能更低。** 搜索返回它尝试过的能量最低的结构，因此得到的能量是真实值的上界。对铜的 Σ5 (310) 和 (210)，Frolov 等人在高温模拟中发现了分裂的风筝形结构，能量为 0.911 和 0.936 J/m²。对 (210)，这低于这里找到的风筝形结构，而本搜索找不到它们。请用[晶界结构搜索](grain-boundary-search.md)寻找它们。
- **有些晶界在几个周期上发生重构**，单个周期的晶胞容纳不下这样的结构。增大 `repeat` 就可以容纳，并且可以只移除晶面的一部分。不过，所有只移除整个晶面的初始结构仍按晶界周期重复，它们弛豫后的结构也是如此。
- **晶粒太薄**时，`energies` 中可能有错误的能量，甚至低到零。盒子中有两个晶界，它们可以相互吸引、移动并相遇，最后留下完美晶体或单个平板。镁的 {10-12} 孪晶在 15 Å 厚的晶粒中就是这样。最终结果不受影响，因为如果晶界移过了晶粒的中心，MDAPY 会舍弃这个结构。
- **温度为 0 K。**
- **`EAM.zhou` 的势函数**在 fcc 的第五近邻壳层附近截断，而没有趋于零，因此能量有约 0.1 mJ/m² 的台阶。

## 化合物 { #compounds }

化合物需要有反演中心，例如岩盐结构、CsCl 和 L1<sub>2</sub>。闪锌矿没有反演中心，盒子中的两个晶界会不同，只能确定两者能量的平均值。

对化合物不移除原子，只尝试保持成分不变的切法。成分不同的晶界，其能量取决于各元素的化学势。

## 检验 { #checks }

我们用 [Mishin 等 2001](../reference/references.md#mishin2001) 的势函数计算铜，并与 [Frolov 等 2013](../reference/references.md#frolov2013) 的风筝形结构比较：

| 晶界 | 能量 (J/m²) | 文献值 | 过剩体积 (Å) | 文献值 |
|---|---|---|---|---|
| Σ5 (310) | 0.9048 | 0.9047 | 0.316 | 0.316 |
| Σ5 (210) | 0.9511 | 0.951 | 0.322 | 0.322 |

锆的孪晶使用 Mendelev 和 Ackland (2007) 的势函数，a = 3.234 Å，c/a = 1.598。文献值来自 [MacKain 等 2017](../reference/references.md#mackain2017)：

| 孪晶 | 能量 (J/m²) | 文献值 |
|---|---|---|
| {10-11} | 0.150 | 0.150 |
| {11-22} | 0.210 | 0.209 |
| {10-12} | 0.265 | 0.264 |
| {11-21} | 0.144 | 0.144 |

对使用 Tersoff (1988) 势函数的硅，文献值来自 Lazebnykh 和 Mysovsky（[arXiv:1308.3802](https://arxiv.org/abs/1308.3802)）。对 Σ5 (310)，他们给出 0.63 J/m²，`spacing` 为 0.35 Å 时搜索给出 0.632 J/m²。对 Σ3 (211) 和 Σ29 (520)，搜索没有找到他们的结构：他们给出 0.69 和 0.77 J/m²，而在单个周期的晶胞中，`spacing` 为 0.7 Å 时，搜索给出 0.96 和 1.02 J/m²。

我们还用相同的势函数在 LAMMPS 中弛豫了相同的初始结构（`fix box/relax`，沿 z、xz 和 yz），包括铜和硅的几种晶界，以及一种 hcp 晶体的四种孪晶。能量与 MDAPY 的结果相差不超过 10<sup>-5</sup> J/m²。共格孪晶的能量与 [`twin_lamellae`](../structures/build/polycrystals.md) 构建并弛豫后的结构相同。

## 错误 { #errors }

以下情况抛出 `InvalidParameter`：

- 晶体不是该晶界所需的晶胞，或没有反演中心；
- 没有能保持化合物成分的切法；
- `spacing`、`thickness` 或 `max_force` 不为正。

如果没有一个初始结构弛豫成功，例如因为 `max_steps` 太小，或者两个晶界在所有初始结构中都相遇了，则抛出 `CalculationFailed`。

## 定义 { #definition }

设弛豫后的盒子能量为 $E$，体积为 $V$，含 $N$ 个原子和两个面积为 $A$ 的晶界；晶体中每个原子的能量为 $e$，体积为 $v$。晶界的能量和过剩体积为

$$
\gamma = \frac{E - N e}{2A}, \qquad [V] = \frac{V - N v}{2A}.
$$

## 另见 { #see-also }

- [晶界结构搜索](grain-boundary-search.md)还对初始结构退火，晶胞更大，晶界处的原子数也可以任意。
- [晶界](../structures/build/grain-boundaries.md)介绍怎样构建晶界。
- [缺陷能量](defect-energies.md)介绍表面和层错。

<!-- translated from 6fff8cfa002c -->

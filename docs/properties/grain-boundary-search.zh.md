# 晶界结构搜索

<p class="runs-on" markdown>**运行于** 处理器 · [GPU](../simulation/gpu.md)</p>

[`grain_boundary_energy`](grain-boundary-energy.md) 在 0 K 弛豫许多初始结构，因此每个初始结构都落入最近的极小值。有些晶界还有能量更低的结构，它到达不了，因为原子必须先重新排列，或者因为这种结构每隔几个晶界周期才重复一次，并且多出或缺少一个晶面的一部分原子。`grain_boundary_search` 也搜索这些结构。它在多种大小的晶胞中随机生成初始结构，晶界处的原子数也各不相同，然后用分子动力学对每个初始结构退火，再次弛豫。

下面的例子在五个周期乘两个周期的晶胞中搜索铜的 Σ5 (210) 晶界，原子多出五分之四个晶面，大约需要 20 秒：

```python
from mdapy.build import GrainBoundary, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import grain_boundary_energy, grain_boundary_search
from mdapy.simulation import minimize

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu")
crystal = minimize(crystal, copper, cell="isotropic", max_stress=1e-4).system
boundary = GrainBoundary((0, 0, 1), 5, (2, 1, 0))

result = grain_boundary_search(
    crystal,
    boundary,
    copper,
    temperature=(500, 1000),  # K，每个初始结构在其中随机取一个温度
    starts=6,
    repeats=[(5, 2)],
    excess_atoms=0.8,
    steps=5000,
    thickness=20,
    region=8,
    seed=4,
)
result.lowest.energy  # J/m²，约 0.826
result.lowest.excess_atoms  # 0.8 个晶面
result.relaxed_energies.min()  # J/m²，退火前约 0.86

simple = grain_boundary_energy(crystal, boundary, copper, thickness=20)
simple.energy  # J/m²，约 0.850：风筝形结构，没有额外的原子
```

下面把两种结构并排绘制，原子按[中心对称参数](../analysis/csp.md)着色：

```python
import numpy as np

from mdapy.identify import CentroSymmetryParameter
from mdapy.transform import replicate
from mdapy.visualization import render, write_png


def picture(system, repeat):
    wide = replicate(system, repeat)
    csp = CentroSymmetryParameter().compute(wide).csp
    near = np.abs(wide["positions"][:, 2] - wide.box.matrix[2, 2] / 2) < 12
    return render(wide, atoms=near, color=csp, colormap="plasma", value_range=(0, 12),
                  view="right", box=False, width=640, height=480)  # fmt: skip


write_png(
    "images/grain-boundary-search.png",
    np.hstack(
        [picture(simple.system, (4, 8, 1)), picture(result.lowest.system, (1, 4, 1))]
    ),
)
```

![同一晶界的两种结构](images/grain-boundary-search.png)

*铜的 Σ5 (210) 晶界的两种结构，沿 [001] 观察。左：`grain_boundary_energy` 找到的风筝形结构。右：搜索得到的能量更低的结构，多出五分之四个晶面的原子。*

不给出 `excess_atoms` 时，每个初始结构随机取自己的原子数。`structures` 包含找到的每一种不同的结构。下面打印每种原子数对应的能量最低的结构：

```python
lowest = {}
for one in result.structures:  # 按能量从低到高
    lowest.setdefault(round(one.excess_atoms, 3), one)
for atoms, one in sorted(lowest.items()):
    print(atoms, one.repeat, round(one.energy, 3), round(one.excess_volume, 2))
```

## 参数 { #parameters }

`grain_boundary_search(crystal, boundary, calculator, *, temperature, starts=100, repeats=None, excess_atoms=None, steps=10000, timestep=0.002, seed=1, region=10.0, thickness=30.0, max_force=1e-3, max_steps=10000, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 立方或六方晶胞，与 [`grain_boundary_energy`](grain-boundary-energy.md#parameters) 相同，采用[计算器给出的晶格常数](grain-boundary-energy.md#the-crystal-first) |
| `boundary` | `GrainBoundary` 或 `TwinBoundary` | | | [晶界](../structures/build/grain-boundaries.md) |
| `calculator` | `Calculator` | | | 任意能给出能量、力和维里的[计算器](../simulation/potentials/calculators.md) |
| `temperature` | float64 或 2 个 float64 | | K | 退火温度，或一个范围，每个初始结构在其中随机取一个温度 |
| `starts` | int32 | `100` | | 初始结构的数目。种子相同时，较长的搜索以较短搜索的那些初始结构开头 |
| `repeats` | 2 个 int32 的序列 | 从 `(1, 1)` 到 `(3, 3)` 的全部 | | 要搜索的晶胞，用沿两个方向的晶界周期数表示。每个初始结构随机取一个 |
| `excess_atoms` | float64 或 2 个 float64 | `None` | | 晶界处超出整数个晶面的原子数，用占一个晶面的比例表示，从 0 到 1，或一个范围，每个初始结构在其中随机取值。`None` 允许任何数目。只用于仅含一种原子的晶体 |
| `steps` | int32 | `10000` | | 每个初始结构的分子动力学步数 |
| `timestep` | float64 | `0.002` | ps | 时间步长 |
| `seed` | int32 | `1` | | 所有随机数的种子，为正数 |
| `region` | float64 | `10.0` | Å | 与晶界的距离在此以内的原子在退火中移动。最多为 `thickness` 的一半 |
| `thickness` | float64 | `30.0` | Å | 搜索时每个晶粒的厚度 |
| `max_force` | float64 | `1e-3` | eV/Å | 弛豫结束时剩余的最大力 |
| `max_steps` | int32 | `10000` | | 每次弛豫的最大步数 |
| `progress` | 可调用对象 | `None` | | 以 `progress(done, total)` 的形式调用，给出已完成的初始结构数 |
| `cancel` | `CancelToken` | `None` | | [停止搜索](../structures/parallelism.md)，这时抛出 `Cancelled` |

### 每个初始结构的处理过程 { #what-happens-to-each-start }

1. **随机生成。** MDAPY 随机选取 `repeats` 中的一个晶胞、第二个晶粒沿晶界的平移，以及切割位置（如果晶体可以在不同的原子面之间切开）。距离小于晶体最近邻距离一半的原子会合并。然后从晶界旁移除随机数目的原子，从零个到比一整个晶面少一个。`excess_atoms` 限定留下多少原子。
2. **弛豫。** 初始结构的弛豫方式与 `grain_boundary_energy` 相同，能量保存在 `relaxed_energies` 中。
3. **退火。** 进行分子动力学模拟，与晶界的距离在 `region` 以内的原子使用 [Langevin](../simulation/controls.md) 热浴。前 70 % 的步数保持选定的温度，其余步数中原子降温到该温度的十分之一。`region` 以外的原子保持完美晶体：第一个晶粒固定，第二个作为一个刚体移动，因此它可以沿晶界滑移，并停在合适的距离，但不能转动。
4. **再次弛豫。** 这时所有原子都可以自由移动，能量保存在 `annealed_energies` 中。

两个弛豫后的结构都算作结果，所以即使退火得到更差的结构，也不会有损失。最后，能量最低的结构用两倍厚的晶粒再弛豫一次。

### 怎样选择参数 { #choosing }

- **温度。** 温度低时原子不会重新排列，而在熔点附近晶界是无序的，降温时也不会重新变得有序。最合适的温度无法事先知道，并且因晶界而异，因此请给出一个范围，例如熔点的 0.3 到 0.8 倍，然后查看 `annealed_energies` 随 `temperatures` 的变化。
- **晶胞。** 要得到多出部分晶面的结构，晶胞必须足够大，使这一部分恰好是整数个原子。周期是[构建出的盒子](../structures/build/grain-boundaries.md)的前两个向量，可能比论文中的短：对 fcc 晶体的 Σ5 (210)，第二个周期是垂直于倾转轴的周期的一半，因此文献中 7×2 的晶胞在这里是 `(7, 4)`。晶胞尽可能接近矩形。更大的晶胞包含更多的结构，但每个初始结构更难找到其中能量最低的那个，耗时也更长。请先用默认值，再加入更大的晶胞。
- **原子数。** 大晶胞允许许多种原子数，而大多数初始结构的原子数并没有对应的好结构。请画出最低能量随 `excess_atoms` 的变化，再把 `excess_atoms` 设在曲线的极小值附近，用更多的步数重新搜索。
- **步数和初始结构数。** 更大的晶胞需要更长的退火。如果增加初始结构或更换 `seed` 都不再找到更低的能量，并且有几个初始结构都找到了最低的能量，搜索就收敛了。
- **多个进程。** 各个初始结构互相独立。要使用许多核心，请在多个进程中用不同的种子运行搜索，每个进程使用一个[线程](../structures/parallelism.md)，再取其中最低的结果。

## 结果 { #results }

函数返回 `GrainBoundarySearchResult`：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `lowest` | `GrainBoundaryStructure` | | 能量最低的结构，晶粒厚度为 `thickness` 的两倍 |
| `structures` | `GrainBoundaryStructure` 的元组 | | 所有不同的结构，按能量排序，晶粒厚度为 `thickness` |
| `converged` | bool | | 晶粒加厚一倍时，`lowest` 的能量变化是否小于 5 mJ/m² 或小于 1 % |
| `thickness_change` | float64 | J/m² | 上述变化：晶粒加厚后的能量减去厚度为 `thickness` 时的能量 |
| `repeats` | (S, 2) int64 | | 每个初始结构的晶胞，以晶界周期数表示 |
| `excess_atoms` | (S,) float64 | | 每个初始结构超出整数个晶面的原子数，用占一个晶面的比例表示 |
| `temperatures` | (S,) float64 | K | 每个初始结构的退火温度 |
| `relaxed_energies` | (S,) float64 | J/m² | 每个初始结构在退火前弛豫得到的能量；失败时为 NaN |
| `annealed_energies` | (S,) float64 | J/m² | 每个初始结构在退火后弛豫得到的能量；失败时为 NaN |

`GrainBoundaryStructure` 是一个弛豫后的结构：

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `energy` | float64 | J/m² | 单位面积的能量 |
| `excess_volume` | float64 | Å | 晶界增加的体积，除以面积 |
| `excess_atoms` | float64 | | 晶界处超出整数个晶面的原子数，从 0 到 1 |
| `repeat` | 2 个 int32 | | 晶胞中的晶界周期数 |
| `annealed` | bool | | 如果结构来自退火，则为 `True`；如果初始结构直接弛豫到它，则为 `False` |
| `temperature` | float64 | K | 为它的初始结构选取的温度 |
| `system` | `System` | | 原子，带有 `grain` 列。盒子中有两个等价的晶界 |

如果两个结构超出整数个晶面的原子数相同，并且能量和过剩体积的差别分别在 0.2 mJ/m² 和 0.002 Å 以内，它们就算同一个结构。MDAPY 保留晶胞较小的那个。

## 局限 { #limits }

- **搜索是随机的。** 它找到的最低能量是真实值的上界。
- **能量对应 0 K。** 在有限温度下，另一种结构的自由能可能更低。
- **盒子中有两个晶界。** 只对其中一个退火，另一个由它反演得到，因此晶体需要有反演中心。`converged` 说明两个晶界是否互相影响。
- **化合物**保持其成分。MDAPY 不从中移除原子，只搜索平移、切割位置和原子的排列。
- **LAMMPS 计算器**可以使用，但这里 LAMMPS 只计算力，由 MDAPY 移动原子，见[在 LAMMPS 中运行](../simulation/in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

## 检验 { #checks }

我们用 [Mishin 等 2001](../reference/references.md#mishin2001) 的势函数计算铜，并与 [Frolov 等 2013](../reference/references.md#frolov2013) 的结构比较。$[n]$ 是超出整数个晶面的原子数：

| 晶界 | 结构 | `repeats` | $[n]$ | 能量 (J/m²) | 文献值 | 过剩体积 (Å) | 文献值 |
|---|---|---|---|---|---|---|---|
| Σ5 (310) | 风筝形结构 | `(1, 1)` | 0 | 0.9048 | 0.9047 | 0.317 | 0.316 |
| Σ5 (310) | 分裂的风筝形结构 | `(5, 2)`、`(10, 2)` | 2/5 | 0.9108 | 0.911 | 0.234 | 0.233 |
| Σ5 (210) | 风筝形结构 | `(2, 1)` | 0 | 0.9511 | 0.951 | 0.323 | 0.322 |
| Σ5 (210) | 分裂的风筝形结构 | `(15, 2)` | 7/15 | 0.9359 | 0.936 | 0.172 | 0.172 |
| Σ5 (210) | 填充的风筝形结构 | `(7, 4)` | 6/7 | 0.9528 | 0.953 | 0.302 | 0.301 |

填充的风筝形结构和 (310) 的分裂风筝形结构不需要很长的搜索。退火 20 000 步时，96 个初始结构中有 78 个得到填充的风筝形结构，不退火时只有 2 个。在晶胞 `(5, 2)` 中退火 10 000 步时，16 个初始结构中有 3 个得到 (310) 的分裂风筝形结构，不退火时一个也没有。

(210) 的分裂风筝形结构更难找到：在 580 到 900 K 之间退火 100 000 步时，120 个初始结构中有 16 个得到它，不退火时一个也没有。较小的晶胞包含相似的结构，能量也低于风筝形结构，退火 20 000 步就能找到：`(2, 2)` 中 $[n]$ = 1/2 时为 0.942 J/m²，`(7, 2)` 中 $[n]$ = 3/7 时为 0.941 J/m²。

如果两个函数找到同一个结构，其能量与 `grain_boundary_energy` 的相同，铜和镁的一种孪晶都是如此。

对钛的 {31-40} 倾转晶界，使用 Hennig 等 (2008) 的势函数时，[Chen 等 2024](../reference/references.md#chen2024) 给出基态为 0.351 J/m²，我们得到 0.350 J/m²。多出半个晶面时，他们最好的结构为 0.509 J/m²。在含二到四个周期的晶胞中，48 个初始结构各退火 6000 步，得到 0.518 J/m²，因此没有找到这个结构。

## 错误 { #errors }

以下情况抛出 `InvalidParameter`：

- 晶体不是该晶界所需的晶胞，或没有反演中心；
- 没有能保持化合物成分的切法，或对化合物给出了 `excess_atoms`；
- `excess_atoms` 不在 0 到 1 之间，或某个晶胞中没有任何原子数落在它的范围内；
- `starts`、`steps` 或 `seed` 不是正整数，`repeats` 为空，或者 `timestep`、`region`、`thickness`、`max_force` 或某个温度不为正；
- `region` 超过晶粒厚度的一半。

如果没有一个初始结构弛豫成功，则抛出 `CalculationFailed`；取消搜索时抛出 `Cancelled`。某个初始结构的分子动力学或弛豫失败不会中止搜索，它的能量为 NaN。

## 定义 { #definition }

能量和过剩体积的定义与 [`grain_boundary_energy`](grain-boundary-energy.md#definition) 相同。晶界处原子数的计数方法与 [Frolov 等 2013](../reference/references.md#frolov2013) 和 [Chen 等 2024](../reference/references.md#chen2024) 相同。从一个晶粒中移除一整个晶面后，晶界不变，因此只计余数：

$$
[n] = \frac{N \bmod N_\text{plane}}{N_\text{plane}},
$$

其中 $N$ 是包含一个晶界的两个晶粒的原子数，$N_\text{plane}$ 是晶胞中一个晶面的原子数。对 Σ5 的风筝形结构，$[n] = 0$。

如果一个晶面由几层原子组成，例如许多六方晶体的孪晶，$[n]$ 的零点就是一种约定。MDAPY 从两个晶粒都终止于这些原子层之间最宽间隙的情形开始计数。Chen 等从终止于不同间隙的晶粒开始计数，因此对钛的 {31-40} 倾转晶界，他们的 $[n] = 0.5$ 在这里是 0。

!!! quote "请引用"
    [Frolov 等 (2013)](../reference/references.md#frolov2013)，他们证明了晶界处的原子数必须可以变化；以及 [Chen 等 (2024)](../reference/references.md#chen2024)，他们提出了使用随机初始结构和分子动力学的搜索。[Zhu 等 (2018)](../reference/references.md#zhu2018) 则用进化算法搜索。

## 另见 { #see-also }

- [晶界能](grain-boundary-energy.md)是 0 K 下更快的搜索，请先使用它。
- [晶界](../structures/build/grain-boundaries.md)介绍怎样构建晶界。

<!-- translated from 75c26eb36f13 -->

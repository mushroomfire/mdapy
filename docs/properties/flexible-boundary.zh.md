# 用少量原子计算位错芯

位错周围的原子在很远处仍有位移，所以只有几百个原子的模型，边界离位错芯很近。如果把边界上的原子固定在弹性场给出的位置，它们就会挤压位错芯。`relax_dislocation` 让这些原子跟着移动，就像它们处在无限大的简谐晶体中一样。这样，计算位错芯只需要很少一部分原子，用 [DFT](../dft/dft.md) 或其他昂贵的计算器也能弛豫。

这种方法叫柔性边界（flexible boundary）。它需要晶体的弹性常数和[力常数](force-constants.md)，两者都可以用同一个计算器在小晶胞中算出：

```python
import numpy as np
from mdapy.build import DISLOCATIONS, build_crystal, dislocation_cylinder
from mdapy.calculators import EAM
from mdapy.properties.defects import relax_dislocation
from mdapy.properties.phonons import phonons

name, potential = "bcc screw", EAM.zhou(["W"])
a, elastic = 3.1648, (522.5, 204.2, 160.8)  # 钨：Å 和 GPa，该势函数的值

# 晶胞的力常数，坐标轴与位错的相同，沿位错线一个周期
axes = DISLOCATIONS[name].orientation
cell = build_crystal("bcc", a, elements="W", orientation=axes)
constants = phonons(cell, potential, supercell=(4, 6, 1))

# 位错线周围 12 Å 内是自由原子，外面 12 Å 厚的外壳跟随它们
options = {"elements": "W", "fixed": 12.0}
elastic_field = dislocation_cylinder(name, a, elastic, 24.0, **options)
perfect = dislocation_cylinder(name, a, elastic, 24.0, **options, displaced=False)

# 开始时把原子随机移动一点，使位错芯可以失去对称性
kick = np.random.default_rng(1).normal(0, 0.05, (len(perfect), 3))
start = elastic_field.with_columns(positions=elastic_field["positions"] + kick)

core = relax_dislocation(elastic_field, perfect, potential, constants, start=start)
len(core.system), core.steps  # 309 个原子，大约 12 步
```

`core.system` 是弛豫后的原子。下面的例子画出位错芯，再取不同大小的模型，分别用柔性边界和固定边界计算，与 5400 个原子的圆柱比较：

```python
from mdapy.analysis import DifferentialDisplacement
from mdapy.simulation import minimize
from mdapy.visualization import plot

burgers = np.array([0, 0, -a * np.sqrt(3) / 2])
displacements = DifferentialDisplacement(perfect, burgers, cutoff=1.2 * a)


def cylinder(radius, fixed):
    # 弹性场、完美晶体，以及位错芯对称性较低的初始构型
    model = {"radius": radius, "elements": "W", "fixed": fixed}
    field = dislocation_cylinder(name, a, elastic, **model)
    crystal = dislocation_cylinder(name, a, elastic, **model, displaced=False)
    x = crystal["positions"] - crystal.box.origin - crystal.box.matrix.sum(axis=0) / 2
    near = 0.1 * np.exp(-(x[:, 0] ** 2 + x[:, 1] ** 2) / 10)[:, None]
    move = near * np.sin(x[:, :1] + 2 * x[:, 1:2] + [0, 1, 2])
    return field, crystal, field.with_columns(positions=field["positions"] + move), x


def near_line(system, crystal, x):
    # 位错线 6 Å 以内原子的位移，按固定的顺序
    near = np.flatnonzero(np.hypot(x[:, 0], x[:, 1]) < 6)
    near = near[np.lexsort(np.round(x[near], 3).T)]
    u = (system["positions"] - crystal["positions"])[near]
    return u - u.mean(axis=0)


_, crystal, begin, x = cylinder(100.0, 12.0)
large = near_line(minimize(begin, potential, max_force=1e-4).system, crystal, x)
radii, off = [6, 8, 10, 12, 16, 20, 26], []
for radius in radii:
    field, crystal, begin, x = cylinder(radius + 12.0, 12.0)
    flexible = relax_dislocation(field, crystal, potential, constants, start=begin)
    fixed = minimize(begin, potential, max_force=1e-3)
    cores = [near_line(r.system, crystal, x) for r in (fixed, flexible)]
    off.append([np.sqrt(((u - large) ** 2).sum(axis=1).mean()) for u in cores])

with plot.style():
    fig, axs = plot.figure("double", ncols=2)
    plot.differential_displacement(displacements.compute(core.system), ax=axs[0])
    middle = perfect.box.origin + perfect.box.matrix.sum(axis=0) / 2
    axs[0].set(xlim=middle[0] + [-9, 9], ylim=middle[1] + [-7, 7])
    for line, label in zip(np.transpose(off), ("fixed", "flexible")):
        axs[1].semilogy(radii, line, "o-", label=label)
    axs[1].set(xlabel="radius of the free atoms (Å)", ylabel="error of the places (Å)")
    axs[1].legend()
    plot.save(fig, "images/flexible-boundary", formats=("png",))
```

![用柔性边界计算的钨中螺位错](images/flexible-boundary.png)

*左：钨中 1/2⟨111⟩ 螺位错的位错芯，在小圆柱中弛豫，画成[微分位移](../analysis/dislocation-cores.md)图。右：位错线 6 Å 以内的原子与大圆柱中位置的偏差（均方根）。模型增大时，柔性边界的误差下降得快得多。*

## 选择模型的大小 { #choose-the-cell }

`dislocation_cylinder` 把原子分成两个区域。离位错线不超过 `radius - fixed` 的原子是自由原子，由计算器的力推动，直到力消失。厚度为 `fixed` 的外壳中是外层原子，它们跟随自由原子移动。

**自由原子。** 位错线与外层原子之间至少留 10 Å。如果位错会分解，每个不全位错外侧都要留出这个距离，因为不全位错靠近外层原子时，外层原子无法正确跟随。以镍的刃位错为例，用 Angelo 等人的势函数，两个不全位错在大圆柱中相距 29.4 Å。自由原子的半径为 20 Å 时，算出的距离是 25 Å；28 Å 时是 28.6 Å；40 Å 时是 29.3 Å。

**外壳。** 外壳的外缘是一个表面，它的力不能影响到自由原子。对短程势函数，外壳厚度取截断半径的两倍总是足够的。计算器没有截断半径时，看结果中的 `surface_force`：这是在完美晶体的圆柱中算出的、表面作用在自由原子上的最大的力。每一步都会减去表面的力，这样可以消除它的大部分影响，所以外壳可以更薄。在外壳只有 4.6 Å 厚的钨圆柱中，减去它之后，原子位置的误差从 2.4e-3 Å 降到 6e-5 Å。

**用 DFT 计算金属。** 这时表面的影响深得多。在 33 Å 厚的铝薄片中，深度为 14 Å 处，未移动的原子受的力仍有约 0.02 eV/Å。所以外壳再厚也挡不住这些力，必须把它们减去。减去之后仍有剩余：薄片剪切 2 % 到 5 % 时，离表面 7 Å 以外还剩 1e-3 到 8e-3 eV/Å；内部原子随机移动 0.05 Å 时，还剩 0.01 eV/Å，约为这些移动所产生的力的 1 %。比这小得多的力没有多少意义，所以 `max_force` 取 3e-3 eV/Å 左右，再用更大的 `radius` 重新弛豫，看结果有什么变化。

弹性常数也需要[很密的 k 点网格](../dft/convergence.md#elastic-constants-of-a-metal)，圆柱则需要沿位错线有足够多的 k 点。以铝为例，沿 2.85 Å 的周期取 12 个 k 点时，弹性常数的误差最大为 15 GPa；取 20 个时，最大为 6 GPa。

下图是用 PBE 计算的铝中螺位错：218 个原子，其中 80 个自由，10 步弛豫到 3e-3 eV/Å。在一块 NVIDIA A100 上，接着上一步的能带计算时（`restart=True`），一步约需 6 分钟；从自由原子开始则需 15 分钟。位错芯变得比初始的弹性场更宽。两个不全位错相互重叠，所以它们之间的距离与测量方法有关，结果与文献接近（[比较的细节](../dft/verification.md#a-dislocation-core-in-aluminum)）。

![用 DFT 计算的铝中螺位错](images/flexible-boundary-dft.png)

*左：用微分位移表示的位错芯。右：弛豫前后滑移面上的错排量。灰线标出 Burgers 矢量的四分之一和四分之三。*

**力常数。** 力常数只决定外层原子怎样跟随，所以不必很精确。以铝的螺位错为例，超胞太小，使力常数对应的弹性常数偏差达 13 GPa 时，原子位置只改变 1e-3 Å。`elastic` 中某个弹性常数有 5 % 的误差，影响更大，为 1.3e-3 到 2.5e-3 Å。超胞沿位错线只需要一个周期。

**力的收敛标准。** 位错芯有一些很软的方向，所以力很小时，原子离最终位置可能仍然较远。下表列出所有力都小于 `max_force` 时原子与最终位置的偏差，分别是铝中已分解的螺位错（Mendelev 等人的势函数）和钨中紧凑的螺位错：

| `max_force`（eV/Å） | Al：步数 | Al：均方根误差 / 最大误差（Å） | W：步数 | W：均方根误差 / 最大误差（Å） |
|---|---|---|---|---|
| 1e-2 | 8 | 3.7e-2 / 9.2e-2 | 12 | 1.9e-4 / 7.1e-4 |
| 3e-3 | 14 | 9.9e-4 / 4.1e-3 | 13 | 8.9e-5 / 3.5e-4 |
| 1e-3 | 16 | 1.5e-4 / 4.0e-4 | 14 | 3.3e-5 / 1.3e-4 |
| 1e-4 | 18 | 1.0e-5 / 3.3e-5 | 16 | 4.3e-6 / 1.5e-5 |

!!! warning "容易滑移的位错可能离开中心"
    外层原子是简谐的，由此略去的微小非简谐力会拉动位错，而晶格对 fcc 金属中刃位错的束缚很弱。在铝中（Mendelev 等人的势函数），两个不全位错相距 13 Å。自由原子的半径为 14 或 16 Å 时，位错停在离中心 4 到 8 Å 处；半径不小于 18 Å 时，偏离在 1 Å 左右以内。在所有这些模型中，不全位错之间距离的误差都不超过 1.5 %。所以弛豫之后要检查位错的中心，例如看[错排量](../analysis/dislocation-cores.md)在哪里达到 Burgers 矢量的一半。如果中心移动超过一个原子行，就增加自由原子：每个不全位错外侧至少留 12 Å。

在 GPU 上，势函数默认用混合精度计算，舍入误差使最大的力无法降到约 1e-4 eV/Å 以下。如果 `max_force` 要更小，用 `precision="double"`。

## 从其他构型开始 { #another-start }

位错芯往往有几种结构，而对称的初始构型可能一直保持对称。要从别的构型开始，把它作为 `start` 传入，`system` 则保持 `dislocation_cylinder` 建好的样子。`start` 中只有自由原子的位置起作用，外层原子会随之移动，所以它们不取决于弛豫从哪里开始。

不要改动 `system` 中的位置，否则外层原子在整个弛豫中都会带着错误的位移场。要接着以前的弛豫继续算，把它的 `system` 作为 `start` 传入。

计算溶质原子时，改变 `system` 中的元素，`perfect` 和力常数保持不变。

## 硅和其他有多个子晶格的晶体 { #silicon-and-other-crystals-of-several-sublattices }

在金刚石结构中，应变会使两个子晶格相对移动。弹性场不包含这种移动，但可以由力常数算出。因此也要把力常数传给 `dislocation_cylinder`：

<!-- skip-test -->
```python
model = ("diamond 60", a, elastic, 26.0)
options = {"elements": "Si", "fixed": 10.0}
elastic_field = dislocation_cylinder(*model, **options, force_constants=constants)
perfect = dislocation_cylinder(*model, **options, displaced=False)
```

如果没有传入，`relax_dislocation` 会拒绝计算这种晶体，因为得到的位错芯会比固定边界的还差。

## 参数 { #parameters }

`relax_dislocation(system, reference, calculator, force_constants, *, start=None, max_force=1e-3, max_steps=200, max_step=0.2, callback=None, log=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | [`dislocation_cylinder`](../structures/build/dislocations.md) 建立的圆柱，原子处在弹性场中。`movable` 为 `True` 的是自由原子，其余的跟随它们 |
| `reference` | `System` | | | 同一个圆柱，用 `displaced=False` 建立 |
| `calculator` | `Calculator` | | | 计算力，可以在 CPU 或 GPU 上 |
| `force_constants` | `Phonons` 或 `ForceConstants` | | | 晶体的力常数，所用晶胞的坐标轴和沿 z 的周期与圆柱相同 |
| `start` | `System` | `system` | | 初始构型，只有自由原子起作用 |
| `max_force` | float64 | 1e-3 | eV/Å | 每个自由原子受的力都小于它时，弛豫收敛 |
| `max_steps` | int32 | 200 | | 最多的步数，每步计算一次力 |
| `max_step` | float64 | 0.2 | Å | 一步中原子的最大位移 |
| `callback` | callable | `None` | | 每步之后以 `callback(step, system, max_force)` 调用。返回 `True` 时停止弛豫 |
| `log` | 路径或流 | `None` | | 写入每一步最大的力 |

## 结果 { #results }

函数返回 `RelaxedDislocationResult`：

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 弛豫后的圆柱，包含所有原子 |
| `converged` | bool | 每个自由原子受的力是否都降到 `max_force` 以下 |
| `steps` | int32 | 步数 |
| `forces` | (N, 3) float64 | 最后的力，单位 eV/Å，不含表面的力。外层原子的值是 NaN |
| `max_forces` | (steps + 1,) float64 | 自由原子受到的最大的力，单位 eV/Å，包括开始时和每步之后 |
| `surface_force` | float64 | 在完美晶体的圆柱中，表面作用在自由原子上的最大的力，单位 eV/Å |

结果中没有能量。计算器的能量包含圆柱的表面，外层原子移动时它会改变；而无限大晶体中位错的弹性能是无限大的。

如果弛豫达到 `max_steps`，函数会发出警告，并返回当时的结果。

晶胞中可以有任意多个原子。Green 函数只在开始时计算一次，需要几秒。每一对自由原子与任意原子占用 72 字节内存：总共 1500 个原子、其中 900 个自由时，约为 0.1 GB。

## 错误 { #errors }

`relax_dislocation` 在下面的情况会抛出 `InvalidParameter`：

- `system` 和 `reference` 不是同一个圆柱，或者 `start` 的原子或盒子不同；
- 所有原子都是自由的，或者没有自由原子；
- 力常数的晶胞与圆柱的坐标轴、晶格常数或沿 z 的周期不同；
- 晶体不稳定，也就是有某个波会降低它的能量；
- 力常数含有长程偶极作用（`with_dielectric`）；
- 晶体的子晶格在应变下会相对移动，而 `dislocation_cylinder` 没有得到力常数；
- Green 函数需要的内存超过机器内存的一半。

## 定义 { #definition }

在简谐晶体中，作用在原子上的力 $\mathbf f$ 产生的位移是

$$\mathbf u_i = \sum_j \mathbf G_{ij}\,\mathbf f_j, \qquad \sum_j \mathbf G_{ij}\mathbf D_{jk} = \mathbf 1\,\delta_{ik},$$

其中 $\mathbf D$ 是力常数，$\mathbf G$ 是晶格 Green 函数。沿位错线没有任何变化，所以它们都是对沿 z 的各个周期求和的结果。在远处，$\mathbf G$ 趋于弹性理论的对数函数。

MDAPY 对每隔 $N \times N$ 个晶胞重复一次的晶格计算 $\mathbf G$：在除零以外的每个波矢处求动力学矩阵的逆，并以受力处的位移为零点。这样得到的误差是 $1/N^2$ 的级数，所以用四个 $N$ 就能外推到无限大的晶格，不需要单独处理弹性部分。

所有原子的位移都是弹性场，加上 $\mathbf G$ 乘以作用在自由原子上的一组力。这组力用准牛顿法（L-BFGS）求出，二阶导数的逆以 $\mathbf G$ 作为初始猜测。因此，每一步都同时移动自由原子和外层原子，步数几乎不随模型大小变化。

文献中的方法（[Sinclair 等 (1978)](../reference/references.md#sinclair1978)、[Trinkle (2008)](../reference/references.md#trinkle2008)、[Tan 和 Trinkle (2016)](../reference/references.md#tan2016)）把原子分成三个区域。它先固定周围的原子，弛豫最里面的原子，再用 $\mathbf G$ 消除周围原子受的力，如此重复。两种做法得到同样的位错芯：对铁和钨中的螺位错，结果相差不超过 2e-6 Å。

<!-- translated from 7fe7d58b4492 -->

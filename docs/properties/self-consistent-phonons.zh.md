# 自洽声子

`self_consistent_phonons` 按量子统计计算晶体在给定温度下的声子，因此包含原子的零点运动。有些晶体用[简谐声子](phonons.md)描述不好，用分子动力学也不合适，这时就用它：轻原子的晶体，低于德拜温度的情形，以及静止时不稳定、靠原子振动才维持住的晶体。后一类晶体的简谐声子有虚频，自由能也就没有定义。

这个函数寻找在给定温度下最接近真实晶体的简谐晶体。它按原子在简谐晶体中的运动方式，随机移动超胞中的原子，用你的势函数计算受力，再拟合出新的力常数。如此反复，直到力常数不再变化。在所有简谐晶体中，这个结果的自由能最低。

下面以体心立方镁为例，使用 EAM 势函数。这种晶体静止时不稳定：波矢为 N 的横波会把它变成密排六方结构。计算不到一秒：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import phonons, primitive_cell, self_consistent_phonons
from mdapy.simulation import minimize

potential = EAM.zhou(["Mg"])
crystal = build_crystal("bcc", 3.57, elements="Mg")
cell = primitive_cell(minimize(crystal, potential, cell="isotropic").system)

cold = phonons(cell, potential)
hot = self_consistent_phonons(cell, potential, 300.0)

print(cold.frequencies([0, 0, 0.5])[0])  # THz，在 N 点：-1.03，虚频
print(hot.phonons.frequencies([0, 0, 0.5])[0])  # 1.27
print(hot.free_energy(), hot.free_energy_error)  # 每个原子的 eV
print(hot.pressure, hot.pressure_error)  # GPa
```

`hot.phonons` 是一个 [`Phonons`](phonons.md#results)，因此声子谱、态密度和其他结果的用法都与简谐声子相同：

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    for result, name, color in (
        (cold, "at rest", "0.6"),
        (hot.phonons, "300 K", "#0072B2"),
    ):
        bands = result.band_structure("bcc")
        lines = ax.plot(bands.distances, bands.frequencies, color=color, lw=1.2)
        lines[0].set_label(name)
    ax.set_xticks([d for d, _ in bands.labels], [label for _, label in bands.labels])
    for d, _ in bands.labels:
        ax.axvline(d, color="0.8", lw=0.6)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xlim(bands.distances[0], bands.distances[-1])
    ax.set_ylabel("Frequency (THz)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    plot.save(fig, "images/self-consistent-phonons", formats=("png",))
```

![静止时和 300 K 时体心立方镁的声子](images/self-consistent-phonons.png)

*体心立方镁的声子谱：简谐声子（灰色）和 300 K 的自洽声子（蓝色），盒子相同。虚频画成负值。静止时，有一支在 N 点附近是虚频。300 K 时所有频率都是实数。*

!!! warning "频率为实数不能证明晶体稳定"
    自洽力常数属于一个确实存在的简谐晶体，所以在超胞的波矢处，频率总是实数。在这个例子里，100 K 时频率也是实数，但用同一个势函数在 100 K 做分子动力学，晶体会离开 bcc 结构；从 200 K 起才保持 bcc。原子稍微移动时晶体是否稳定，要看[自由能的曲率](free-energy-curvature.md)。另一种结构是否更稳定，则要比较自由能，或者在量子效应很小时做分子动力学。

## 参数 { #parameters }

`self_consistent_phonons(cell, potential, temperature, *, supercell=None, quantum=True, start=None, num_frames=100, max_rounds=30, tolerance=0.02, symmetry=None, seed=1, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cell` | `System` | | | 晶体的晶胞，各方向都周期，最好用原胞。每个原子需要有元素或质量。盒子保持不变 |
| `potential` | `Calculator` | | | 任意能计算能量和力的计算器 |
| `temperature` | float64 | | K | 温度。0 K 时只剩零点运动 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 移动原子所用的超胞，默认值与 [`phonons`](phonons.md#parameters) 相同 |
| `quantum` | bool | `True` | | 使用量子统计；`False` 时使用经典统计 |
| `start` | `Phonons` | | | 作为起点的声子，晶胞和超胞要相同。默认从简谐声子开始 |
| `num_frames` | int32 | 100 | | 每一轮的超胞数，必须是偶数，至少为 4 |
| `max_rounds` | int32 | 30 | | 最多做多少轮 |
| `tolerance` | float64 | 0.02 | THz | 频率的变化和频率的统计误差都低于这个值时，计算停止。两者都是对各模式的均方根 |
| `symmetry` | bool 或 `None` | `None` | | 是否使用由 [spglib](../analysis/space-group.md) 找到的晶体对称性。`None` 等同于 `True` |
| `seed` | int32 | 1 | | 随机位移的种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用，两个数是已计算的超胞数和总数，`total` 按做满 `max_rounds` 计算 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

**计算多个温度。** 把一个温度的结果作为下一个温度的 `start`，可以少做几轮：

```python
start = None
for temperature in (200.0, 400.0, 600.0):
    result = self_consistent_phonons(cell, potential, temperature, start=start)
    start = result.phonons
    print(temperature, result.free_energy(), result.num_frames)
```

**需要多少构型。** 各轮的构型都会用上，每个构型带一个权重。因此减小 `num_frames` 会多做几轮，但精度下降不多，适合 DFT。要减小统计误差，就调低 `tolerance`：计算会增加轮数，直到达到要求。误差与构型数的平方根成反比。

**可以移动的原子位置。** 如果对称性允许原子在晶胞内移动，它们的平均位置会随温度变化。函数把平均位置和力常数一起求出，`phonons.cell` 中的原子就在这些位置上。

**体积。** 盒子保持不变。要考虑热膨胀，可以在几个体积下重复计算，取 `pressure` 符合要求的那一个。

## 结果 { #results }

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `phonons` | `Phonons` | | 自洽力常数对应的声子 |
| `converged` | bool | | 是否达到 `tolerance`。如果没有，增大 `max_rounds` 或 `num_frames` |
| `free_energy(mesh=20)` | float64 | eV/atom | 自由能，包含晶体静止时的能量。简谐部分在波矢网格上求和；`mesh=None` 时只对超胞的波矢求和 |
| `free_energy_error` | float64 | eV/atom | 自由能的标准误差 |
| `anharmonic_energy` | float64 | eV/atom | 平均势能减去简谐晶体的平均势能 |
| `frequency_error` | float64 | THz | 频率的标准误差，取均方根 |
| `stress`、`stress_error` | (3, 3) float64 | GPa | 应力及其标准误差，包含原子运动的贡献，拉伸为正。计算器不能计算维里时为 `None` |
| `pressure`、`pressure_error` | float64 | GPa | 压强及其标准误差 |
| `temperature`、`quantum` | float64、bool | K | 温度和所用的统计 |
| `num_frames` | int64 | | 计算过的超胞总数 |
| `effective_frames` | float64 | | 有效构型数，即多少个等权重的构型含有同样多的信息 |
| `curvature(cutoff_third, cutoff_fourth=None)` | `FreeEnergyCurvature` | | [自由能曲率](free-energy-curvature.md)对应的声子，可以看出晶体是否稳定 |
| `history` | float64 数组的字典 | | 每轮一个值：`change` 和 `error`（THz）、`lowest_frequency`（THz）、`free_energy` 和 `free_energy_error`（eV/atom，对应 `mesh=None`），以及 `effective_frames` |

### 频率的含义 { #what-the-frequencies-mean }

自洽频率属于最接近真实晶体的那个简谐晶体，它们决定原子的平均运动和自由能。中子或 X 射线散射测得的频率，则与原子平均位置移动时自由能的曲率有关。这个曲率还多出两项，分别来自能量的三阶和四阶导数（[Bianco 等 (2017)](../reference/references.md#bianco2017)）。三阶导数的那一项会降低频率。二级相变表现在曲率上，在自洽频率中看不出来。[`SelfConsistentPhonons.curvature`](free-energy-curvature.md) 用这次计算的超胞算出曲率。这里不计算声子寿命。

[`thermal_phonons`](thermal-phonons.md) 用经典分子动力学的数据拟合力常数，得到的频率包含三阶导数引起的软化。因此它们低于 `self_consistent_phonons` 在 `quantum=False` 时的频率，差别与温度成正比。用 EAM 势函数计算铜时，这一差别在 75 K 最大为 0.03 THz，在 300 K 最大为 0.11 THz。

| | `phonons` | `thermal_phonons` | `self_consistent_phonons` |
|---|---|---|---|
| 原子 | 静止 | 经典，由分子动力学得到 | 量子或经典 |
| 低温 | 适用 | 不适用 | 适用 |
| 静止时不稳定的晶体 | 不适用 | 在分子动力学中稳定时适用 | 适用 |
| 自由能 | 简谐 | 简谐 | 包含非简谐部分，是真实值的上限 |
| 原子的分布 | | 真实分布 | 高斯分布 |

## 使用其他程序计算的力 { #with-forces-from-another-program }

一轮计算的两个步骤也可以分开调用，例如用 DFT 任务计算力。`Phonons.thermal_supercells(temperature, *, count=1, quantum=True, seed=None)` 返回 `2 * count` 个随机移动了原子的超胞：每组位移和它的反向位移各一个。算出它们的力之后，用 [`force_constants`](force-constants.md) 拟合下一组力常数。重复这两步，直到频率不再变化。非简谐性很强的晶体，频率可能一步高一步低地来回摆动，所以每次只向新的力常数走一半：

```python
from mdapy.properties.phonons import ForceConstants, force_constants

# 从另一个温度的结果开始
start = phonons(cell, potential, supercell=4)
hotter = self_consistent_phonons(cell, potential, 600.0, start=start)
result = hotter.phonons
for step in range(6):
    frames = result.thermal_supercells(300.0, count=50, seed=step)
    frames = [potential.compute(f, ("energy", "forces")).attach(f) for f in frames]
    fitted = force_constants(cell, frames).second
    mixed = 0.5 * (result.force_constants + fitted)  # 只走一半
    result = ForceConstants(cell, result.supercell, mixed).phonons()
    print(result.frequencies([0, 0, 0.5])[0])
```

这里用 EAM 势函数代替其他程序。循环的每一步只用到这一步的构型，也不计算自由能。如果把那个程序包装成计算器，`self_consistent_phonons` 会用上所有构型，并计算自由能，详见[编写计算器](../simulation/potentials/writing.md)。

## 错误 { #errors }

`self_consistent_phonons` 会抛出：

- `InvalidParameter`：盒子不是各方向都周期；温度为负，或者在 0 K 使用经典统计；`num_frames` 是奇数或小于 4；其他参数超出范围；势函数不能计算能量和力；`start` 属于另一个晶体或超胞；一轮的构型太少，不足以确定力常数。
- `Cancelled`：计算被取消。

做满 `max_rounds` 时不会报错，请查看 `converged`。如果在超胞的波矢之间出现虚频，`free_energy` 会抛出 `InvalidParameter`，这时应换用更大的超胞。声子有虚频时，`thermal_supercells` 会抛出 `InvalidParameter`。

## 定义 { #definition }

设简谐晶体的力常数为 $\Phi$，原子的平均位置为 $R$，位移 $u$ 服从高斯分布。对势能 $V$，真实晶体的自由能 $F$ 满足

$$
F \le F_\Phi + \Big\langle V - \tfrac12\, u\,\Phi\,u \Big\rangle_{R,\Phi},
$$

其中 $F_\Phi$ 是简谐晶体的自由能，平均对它的分布进行。右边取最小值的条件是

$$
\langle f \rangle_{R,\Phi} = 0, \qquad
\Phi = \Big\langle \frac{\partial^2 V}{\partial R\,\partial R} \Big\rangle_{R,\Phi}
$$

（[Hooton (1955)](../reference/references.md#hooton1955)，[Errea 等 (2014)](../reference/references.md#errea2014)）。对高斯分布，二阶导数的这个平均，也正是用最小二乘法拟合移动后原子的受力 $f$ 所得到的 $\Phi$（[van Roekeghem 等 (2021)](../reference/references.md#vanroekeghem2021)）。所以 MDAPY 直接拟合力常数，拟合时使用晶体的对称性，并包括超胞中的所有原子对。位移的协方差为

$$
\langle u\,u^T \rangle = M^{-1/2} \sum_\mu e_\mu \frac{\hbar}{2\omega_\mu}
\coth\!\Big(\frac{\hbar\omega_\mu}{2 k_B T}\Big) e_\mu^T\, M^{-1/2},
$$

其中 $M$ 是质量，$\omega_\mu$ 和 $e_\mu$ 是各模式的频率和极化矢量。经典情形下，两个矢量之间的因子换成 $k_B T/\omega_\mu^2$。

前面各轮的构型服从不同的分布。每个构型的权重为 $\rho / \sum_k (n_k/N)\,\rho_k$，其中 $\rho$ 是当前的分布，$\rho_k$ 是第 $k$ 轮的分布，$N$ 个构型中有 $n_k$ 个来自这一轮。应力是自由能对应变的导数（[Monacelli 等 (2018)](../reference/references.md#monacelli2018)）。把构型分成十组，每次去掉一组重新计算，就得到误差。

!!! quote "请引用"
    方法请引用 [Errea 等 (2014)](../reference/references.md#errea2014)，拟合请引用 [van Roekeghem 等 (2021)](../reference/references.md#vanroekeghem2021)。

<!-- translated from 5f1a434cac8b -->

# 熔点

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`mdapy.properties.thermodynamics.melting_point(crystal, potential, temperature)` 从一个初始猜测出发，用[分子动力学](../simulation/running.md)中的两相法给出晶体的熔点，动力学在 MDAPY 中运行，[LAMMPS 计算器](../simulation/potentials/lammps.md)则在 LAMMPS 中运行：固体和液体在恒焓恒压下共处一个盒子，两者间的界面移动，直到达到共同温度。某一相占据整个盒子的运行给出新的猜测，直到两相都能保持。

<!-- skip-test -->
```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize
from mdapy.properties.thermodynamics import melting_point

potential = EAM("Cu_mishin1.eam.alloy", device="cuda")  # LAMMPS 的文件
# 四个原子的晶胞用 CPU 计算：对 GPU 的近邻列表来说它太小
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"),
    EAM("Cu_mishin1.eam.alloy"),
    cell="full",
    max_stress=1e-4,
).system

result = melting_point(crystal, potential, 1000.0)
result.temperature, result.error  # 1324 K，1.2 K
result.attempts  # 搜索过程
```

最后一次运行，其温度和固体原子比例不再漂移：

<!-- skip-test -->
```python
from mdapy.visualization import plot

with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(result.time, result.temperatures)
    top.axhline(result.temperature, color="0.6", lw=0.8)
    top.set_ylabel("Temperature (K)")
    bottom.plot(result.fraction_time, result.fractions)
    bottom.set_ylabel("Solid fraction")
    bottom.set_xlabel("Time (ps)")
    plot.save(fig, "images/melting-point", formats=("png",))
```

![两相达到共同温度](images/melting-point.png)

*用 Mishin 等人 EAM 势函数的铜，16456 个原子，初始猜测 1000 K，在一块 V100 GPU 上用 51 分钟。从 1000 和 1150 K 开始的运行凝固了；从 1322 K 开始的运行保持两相，但五段之后其温度在各段之间仍变化超过 3 K；下一次从 1326 K 开始，两段结果一致地给出 1324 K。这里是其最后一段。*

晶体重复到约 `num_atoms` 个原子，盒子沿第三个矢量的长度是沿其他矢量的三倍；界面横跨该矢量。每次运行：

1. 把晶体带到目标温度和压强并取其平均盒子；
2. 让一半保持静止（[`Hold`](../simulation/controls.md)），在恒定体积下用 Nosé–Hoover 控温器把另一半熔化，温度取目标温度的两倍，并继续升温，直到原子移动了约一个原子间距；
3. 把熔化的一半冷却到目标温度并使其稳定；
4. 释放晶体，在该温度下短暂弛豫盒子压强，然后两者在恒焓下分段运行，每段长 `coexistence`，两段或更多（最多五段），直到温度不再漂移：在最后一段内部及相对前一段都不漂移。

熔化的运行说明起始温度过高，凝固的说明过低，无论其温度最终变为多少；下一个猜测相差 15 %，或取两个此类界限的中点。保持两相但结束时某一相少于五分之一，或温度仍在漂移的运行，从其温度趋向之处重新开始。

固体原子与液体原子按[相邻原子键取向序的一致性](../analysis/steinhardt.md)区分，近邻数取晶体第一壳层的数目：fcc 和 hcp 为 12，bcc 为 14，金刚石为 4。

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 晶体，已弛豫，带 `element` 列，每个方向都周期；界面横跨其第三个矢量 |
| `potential` | `Calculator` | | | 相互作用：任何计算能量、力和维里的计算器；动力学在 MDAPY 中运行，LAMMPS 计算器则在 LAMMPS 中运行 |
| `temperature` | float64 | | K | 初始猜测 |
| `pressure` | float64 | 0 | GPa | 压强 |
| `num_atoms` | int32 | 16000 | | 盒子大约含有的原子数；慢的势函数可取少些 |
| `repeat` | (3,) int32 | | | `crystal` 沿其各矢量的重复数，代替 `num_atoms`；第三个取为偶数 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10 | ps | 两相接触前每个阶段的时间 |
| `coexistence` | float64 | 500 | ps | 两相每一段的时间；盒子越大需要越长 |
| `tolerance` | float64 | 3 | K | 温度仍可允许的漂移量（从某段的第三个四分之一到最后四分之一，以及从前一段到本段），在此之内才作为结果；若其统计误差的两倍更大，则取该值 |
| `max_runs` | int32 | 8 | | 最大运行次数 |
| `barostat_damping` | float64 | 1000 个时间步 | ps | 控压器的阻尼时间 |
| `seed` | int32 | 1 | | 随机数种子 |
| `progress` | callable | `None` | | 以 `progress(done, total)`调用：已运行的步数和总步数，总步数按用满 `max_runs` 次运行计 |
| `cancel` | `CancelToken` | `None` | | 停止计算，计算抛出 `Cancelled` |

尺寸和时间都有影响。小盒子中温度和界面涨落太大，大盒子中热量需要更长时间穿过。对慢的势函数，可通过 `num_atoms`、`repeat` 和 `coexistence` 取小于默认值的规模和时间，代价是离散更大。对上面的铜，从 1000、1327 和 1700 K 的猜测出发：

| 原子数 | `coexistence`（ps） | 熔点（K） |
|---|---|---|
| 4000 | 100 | 1328、1333、1326 |
| 4000 | 500 | 1321、1322、1321 |
| 16000 | 100 | 1321、1322、1320 |
| 16000 | 500 | 1325、1323、1325 |

而 16384 个原子的[自由能](free-energy.md)在 1326 K 处相交。`error` 是单次运行的统计误差，小于上述离散，因此用另一个 `seed` 重复运行比 `error` 更能说明误差。

## 结果 { #results }

返回一个 `MeltingPointResult`；数组是只读的。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 熔点：最后一段后半部分的平均温度 |
| `error` | float64 | K | 该平均值的标准误差，由该段分块得到：单次运行的统计误差，小于其他猜测或种子的运行之间的离散 |
| `pressure` | float64 | GPa | 压强 |
| `attempts` | `MeltingAttempt` 的元组 | | 每次运行的每一段，按顺序 |
| `time` | (S,) float64 | ps | 最后一段的时间 |
| `temperatures` | (S,) float64 | K | 最后一段的温度 |
| `pressures` | (S,) float64 | GPa | 最后一段的压强 |
| `fractions` | (F,) float64 | | 最后一段中固体原子的比例 |
| `fraction_time` | (F,) float64 | ps | 这些比例对应的时间 |
| `system` | `System` | | 结束时的原子，带布尔列 `solid` |

`MeltingAttempt` 含 `start`（该运行起始温度，K）；`outcome`（`"melted"`、`"frozen"` 或 `"coexisting"`）；`temperature`（后半段平均温度，K）；`fraction`（结束时固体原子比例）；以及 `drift`（从第三个四分之一到最后四分之一平均温度的变化量，K）。

[`free_energy`](free-energy.md) 用另一种方式给出熔点，即两相自由能的交点。

## 错误 { #errors }

当选项无效、盒子不是每个方向都周期、晶体的一半无法熔化、在 `max_runs` 内没有出现两相共存的运行、`potential` 不是计算器，或动力学失败时，`melting_point` 抛出 `InvalidParameter`；晶体没有 `element` 列时抛出 `MissingProperty`；被中止时抛出 `Cancelled`。

!!! quote "请引用"
    该方法引用 [Morris et al. (1994)](../reference/references.md#morris1994)。

<!-- translated from b9d53839a0b1 -->

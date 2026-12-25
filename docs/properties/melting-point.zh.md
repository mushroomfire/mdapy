# 熔点

<p class="runs-on" markdown>**运行环境** CPU · [GPU](../simulation/gpu.md)（势函数在 GPU 上时） · [LAMMPS](../simulation/in-lammps.md)</p>

`melting_point` 用两相法计算晶体的熔点。在恒焓恒压的[分子动力学](../simulation/running.md)中，固体和液体共处一个盒子。两者之间的界面不断移动，直到两相温度相同，这个温度就是熔点。你需要给出温度的初始猜测。如果其中一相占满了盒子，说明猜测偏差太大，函数会用更好的猜测重新尝试。

示例是使用 Mishin 等人的 EAM 势函数的铜，从 1000 K 的猜测开始：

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

绘制最后一次运行中的温度和固态原子的比例，检查两者是否都不再漂移：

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

![固液共存的铜在最后 500 ps 中的温度和固态原子的比例](images/melting-point.png)

*最后一次运行的最后一段中的温度和固态原子的比例，共 16456 个铜原子。灰线是熔点，1324 K。从 1000 K 和 1150 K 开始的运行凝固了。从 1322 K 开始的运行保持了两相，但五段之后，各段之间的温度变化仍然超过 3 K。接下来从 1326 K 开始的运行在两段后就稳定了。全部计算在一块 V100 上用时 51 分钟。*

## 运行过程 { #how-a-run-goes }

晶体被重复到约 `num_atoms` 个原子，盒子沿第三个矢量的长度是沿另外两个矢量的三倍，界面横切第三个矢量。每次运行分为四步：

1. 使晶体达到给定的温度和压强，并取它的平均盒子。
2. 用 [`Hold`](../simulation/controls.md) 固定一半，在恒定体积下以两倍温度熔化另一半。如果其中的原子移动的距离还没有达到约一个近邻间距，就继续加热。
3. 把熔化的一半冷却到给定温度，并使它稳定下来。
4. 放开晶体。先在恒温恒压下短时间运行，然后两半一起在恒焓下分段运行，每段的长度为 `coexistence`，至少两段，最多五段。温度稳定时运行结束，即在最后一段之内稳定，并且与前一段相比也稳定。

如果盒子熔化，说明这次运行的起始温度太高；如果凝固，说明太低。下一次的猜测相应降低或升高 15 %。一旦高低两侧都有了界限，就取两者的中点。如果两相都还在，但其中一相不到盒子的五分之一，或温度仍在漂移，下一次运行就从这次运行所趋向的温度开始。

固态原子由[它的键与近邻的键在取向上的一致程度](../analysis/steinhardt.md)来识别。近邻数取晶体第一壳层的原子数，例如 fcc 和 hcp 为 12，bcc 为 14，金刚石为 4。

## 参数 { #parameters }

`melting_point(crystal, potential, temperature, *, pressure=0.0, num_atoms=16000, repeat=None, timestep=0.001, equilibration=10.0, coexistence=500.0, tolerance=3.0, max_runs=8, barostat_damping=None, seed=1, progress=None, cancel=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 弛豫后的晶体，带有 `element` 列，各方向都周期。界面横切它的第三个矢量 |
| `potential` | `Calculator` | | | 任意能给出能量、力和维里的计算器。动力学在 MDAPY 中运行；用 [LAMMPS 计算器](../simulation/potentials/lammps.md)时在 LAMMPS 中运行 |
| `temperature` | float64 | | K | 熔点的初始猜测 |
| `pressure` | float64 | 0 | GPa | 压强 |
| `num_atoms` | int32 | 16000 | | 盒子中大约有多少个原子 |
| `repeat` | (3,) int32 | | | 代替 `num_atoms`：沿 `crystal` 的各矢量重复多少次。第三个数为奇数时加一 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `equilibration` | float64 | 10 | ps | 两相接触之前每个阶段的时长 |
| `coexistence` | float64 | 500 | ps | 两相共存时每段的时长 |
| `tolerance` | float64 | 3 | K | 从一段的第三个四分之一到最后四分之一，以及从一段到下一段，温度的变化都不超过这个值时，算作稳定。如果统计误差的两倍更大，就以它为准 |
| `max_runs` | int32 | 8 | | 最多运行多少次 |
| `barostat_damping` | float64 | 1000 个时间步长 | ps | 恒压器的阻尼时间 |
| `seed` | int32 | 1 | | 随机数种子，为正 |
| `progress` | callable | `None` | | 以 `progress(done, total)` 的形式调用，参数是已运行的步数，以及 `max_runs` 次运行最多可能需要的步数 |
| `cancel` | `CancelToken` | `None` | | 停止计算，并抛出 `Cancelled` |

### 尺寸和时间 { #size-and-time }

盒子太小时，温度和界面的涨落太大。盒子很大时，热量穿过它需要更长时间，因此 `coexistence` 必须更长。势函数较慢时，可能不得不使用比默认值更少的原子或更短的时间，结果就更分散。对上面的铜，从 1000、1327 和 1700 K 的猜测开始的运行给出：

| 原子数 | `coexistence` (ps) | 熔点 (K) |
|---|---|---|
| 4000 | 100 | 1328, 1333, 1326 |
| 4000 | 500 | 1321, 1322, 1321 |
| 16000 | 100 | 1321, 1322, 1320 |
| 16000 | 500 | 1325, 1323, 1325 |

16384 个原子的[自由能](free-energy.md)在 1326 K 相交。结果中的 `error` 是单次运行的统计误差，可能小于表中结果的离散程度。要了解熔点有多准确，请换一个 `seed` 重复计算。

## 结果 { #results }

`melting_point` 返回 `MeltingPointResult`。所有数组都只读。

| 属性 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `temperature` | float64 | K | 熔点，即最后一段后半部分的平均温度 |
| `error` | float64 | K | 该平均值的标准误差，由这一段的分块得到 |
| `pressure` | float64 | GPa | 压强 |
| `attempts` | `MeltingAttempt` 的元组 | | 每次运行的每一段，按顺序排列 |
| `time` | (S,) float64 | ps | 最后一段中各次记录的时间，从恒焓运行开始时算起 |
| `temperatures` | (S,) float64 | K | 这些时刻的温度 |
| `pressures` | (S,) float64 | GPa | 这些时刻的压强 |
| `fractions` | (F,) float64 | | 固态原子的比例，在最后一段中取十次 |
| `fraction_time` | (F,) float64 | ps | 这些比例对应的时间 |
| `system` | `System` | | 结束时的原子，带有布尔列 `solid` |

`MeltingAttempt` 描述其中一段：

- `start` 是该次运行的起始温度，单位 K。
- `outcome` 是 `"melted"`（熔化）、`"frozen"`（凝固）或 `"coexisting"`（共存）。
- `temperature` 是该段后半部分的平均温度，单位 K。
- `fraction` 是该段结束时固态原子的比例。
- `drift` 是平均温度从该段的第三个四分之一到最后四分之一的变化，单位 K。

## 错误 { #errors }

以下情况 `melting_point` 抛出 `InvalidParameter`：

- 某个选项无效，或 `potential` 不是计算器；
- 盒子不是各方向都周期；
- 无论温度多高，需要熔化的那一半晶体都不熔化；
- `max_runs` 次运行中，没有一次以两相共存且温度稳定结束；
- 动力学运行失败。

晶体没有 `element` 列时抛出 `MissingProperty`，取消计算时抛出 `Cancelled`。

!!! quote "请引用"
    所用方法：[Morris 等 (1994)](../reference/references.md#morris1994)。

<!-- translated from 4d74c70d9539 -->

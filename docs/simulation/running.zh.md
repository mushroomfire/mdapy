# 运行分子动力学

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)</p>

`MolecularDynamics` 让体系中的原子随时间运动。你给它一个结构和一个计算力的[计算器](potentials/calculators.md)，指定要保持的温度和压强，它就会返回模拟过程中的热力学状态、你要求保存的那些步的原子，以及结束时的体系。

下面的例子让铜晶体从 600 K 开始，先在 300 K、零压下达到平衡（`"npt"`），再固定盒子，在 300 K 下继续运行（`"nvt"`）：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))  # 864 个原子

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, thermo=100)
    md.run(2500, ensemble="nvt", temperature=300, save_every=500)
    md.thermo  # polars DataFrame：步数、时间、温度、能量等
    md.frames  # 第二段模拟中每 500 步保存的原子
    hot = md.system  # 结束时的原子，带速度和镜像标志
```

`thermo` 包含两段模拟，所以一张图就能看出温度和晶格常数怎样稳定下来：

```python
from mdapy.visualization import plot

thermo = md.thermo
a = (thermo["volume"] / 216) ** (1 / 3)  # 6 x 6 x 6 晶胞的晶格常数
with plot.style():
    fig, (top, bottom) = plot.figure("single", 100, nrows=2, sharex=True)
    top.plot(thermo["time"], thermo["temperature"])
    top.set_ylabel("Temperature (K)")
    bottom.plot(thermo["time"], a)
    bottom.set_ylabel("Lattice parameter (Å)")
    bottom.set_xlabel("Time (ps)")
    for ax in (top, bottom):
        ax.axvline(10.0, color="0.5", linestyle="--")  # 先 npt，后 nvt
    plot.save(fig, "images/dynamics", formats=("png",))
```

![分子动力学中的温度和晶格常数](images/dynamics.png)

*从 600 K 开始的铜，温度和晶格常数随时间的变化。一开始就有一半动能变成势能，之后恒温器把温度保持在 300 K。恒压器让盒子膨胀，晶格常数从 0 K 时的 3.615 Å 增大到 300 K、零压下的 3.648 Å。虚线之后盒子固定（nvt）。*

想看更长的例子，见[铜团簇熔化](../examples/cluster-melting.md)，从搭建结构一直做到分析结果。

换势函数时，只需要换计算器。这里换成通用的 [MIRAP](potentials/mirap.md) 模型；任何有 [ASE 计算器](potentials/ase-calculators.md)的模型也是同样的用法：

<!-- skip-test -->
```python
from mdapy.calculators import MIRAP

model = MIRAP("mirap-m-omat.txt.xz")
small = build_crystal("fcc", 3.615, elements="Cu", repeat=(3, 3, 3))
with MolecularDynamics(small, model, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="nvt", temperature=300, thermostat="langevin", seed=2)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, save_every=100)
```

## 在哪里运行 { #where-it-runs }

模拟在哪里运行由计算器决定，调用的写法不变。

- **在 CPU 上**：只要没有选下面两种，就在 CPU 上运行，适合几个到几十万个原子的体系。体系更大时，用 `mpirun` 启动脚本，由[多个进程](processes.md)分担。
- **在 GPU 上**：创建势函数时加上 `device="cuda"`，整个模拟就都在显卡上进行，可以算到几百万个原子，见[在 GPU 上](gpu.md)。
- **在 LAMMPS 中**：使用 [LAMMPS 计算器](potentials/lammps.md)，这样能用上 MDAPY 没有的势函数和 fix，见[在 LAMMPS 中](in-lammps.md)。

MDAPY 和 LAMMPS 的结果逐步一致，只有 Langevin 动力学的随机力除外，因为两者产生随机数的方式不同。有几项功能只有 MDAPY 自带的分子动力学才有。想配合 LAMMPS 势函数使用这些功能，就加上 `engine="mdapy"`，这时由 MDAPY 移动原子，[LAMMPS 只计算力](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。

无论在哪里运行，都可以用[控制项](controls.md)在模拟过程中固定、移动、推动或加热一部分原子，让盒子变形，或者对晶体做压痕和冲击。

## 固定原子 { #atoms-held-still }

想让一些原子在整个模拟中不动，就给体系加一列 `movable`。它是 (N, 3) 的 bool 数组，和 VASP 的选择性动力学（selective dynamics）一样：某个方向的值为 False，原子就不沿这个方向运动。这时计算温度，也只计入原子能运动的方向。只有 MDAPY 自带的分子动力学支持这一列，所以使用 LAMMPS 计算器时要加上 `engine="mdapy"`。使用恒压器时，这些原子随盒子一起移动，相对于盒子的位置不变。

## 开放边界 { #open-boundaries }

如果盒子沿某个矢量不是周期的，原子就可能从这个方向离开盒子，比如自由表面膨胀或者团簇蒸发的时候。MDAPY 会保留这些原子。`system` 和各帧里的盒子会相应放大，把这些原子包进来，并留出盒子矢量长度 1e-4 倍的余量，但不会比开始时的盒子小，这与 LAMMPS 的 `m` 边界相同。`thermo` 里的 `volume` 和 `pressure` 也按放大后的盒子计算。想做空间分箱平均，又不希望分箱的位置随盒子变化，可以用 [`SpatialBinning` 的 `bounds`](../analysis/spatial-binning.md#fixed-bins)。

## 参数 { #parameters }

`mdapy.simulation.MolecularDynamics(system, potential, *, timestep=0.001, log=None, beads=1, comm=None, engine=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 要模拟的原子，需要有 `element` 列（在 MDAPY 中也可以是 `mass` 列）；可以带 `velocities` 列，单位 Å/ps，也可以带 `movable` 列（仅限 MDAPY）。在 MDAPY 中，如果有 `mass` 列，质量就取自该列，否则取各元素的标准质量。LAMMPS 使用标准质量或势函数文件中的质量，如果该列中是其他质量，运行会被拒绝 |
| `potential` | 计算器 | | | 计算相互作用的计算器，要能计算能量和力；使用恒压器时还要能计算维里 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `log` | str、路径或流 | `None` | | [日志](records.md#log)写到哪里：文件（原有内容会被覆盖），或者 `sys.stdout` 之类的流 |
| `beads` | int32 | 1 | | 每个原子的环聚合物有多少个珠子，用于考虑原子核的量子效应，见[路径积分](pimd.md) |
| `comm` | mpi4py 通信器 | `None` | | 共同完成这个模拟的进程，默认是 MPI 启动的全部进程。设为 `MPI.COMM_SELF` 时，每个进程各自运行一个模拟，见[在多个进程上](processes.md#a-simulation-on-each-process) |
| `engine` | str | `None` | | 由哪个程序移动原子。`"mdapy"` 可以搭配任意计算器，`"lammps"` 只能搭配 LAMMPS 计算器。默认情况下，LAMMPS 计算器在 LAMMPS 中运行，其他计算器在 MDAPY 中运行 |

## 运行 { #running }

| 方法或属性 | 含义 |
|---|---|
| `velocities(temperature, *, seed)` | 按给定温度（K）为原子生成高斯分布的随机速度。除非用 `movable` 列固定了原子，总动量为零。种子和原子相同，得到的速度就相同，与原子位置无关 |
| `run(steps, ...)` | 运行 `steps` 个时间步，参数见下 |
| `iterate(steps, *, save_every, ...)` | 和 `run` 一样运行，参数也相同，但可以用循环每隔 `save_every` 步取出一次原子，不必都留在内存里，见[把帧写入文件](records.md#frames-in-files) |
| `command(commands)` | 把一行或多行命令交给 LAMMPS（仅限 LAMMPS），见[在 LAMMPS 中](in-lammps.md#lammps-commands) |
| `lammps` | LAMMPS 实例本身（仅限 LAMMPS） |
| `close()` | 结束模拟并释放资源；离开 `with` 块时会自动执行 |

```text
md.run(
    steps,
    *,
    ensemble="nve",
    temperature=None,
    pressure=None,
    barostat="iso",
    thermostat="nose-hoover",
    thermostat_damping=None,
    barostat_damping=None,
    seed=None,
    keep_momentum=False,
    hugoniot=None,
    shock_velocity=None,
    msst=None,
    thermo=100,
    save_every=None,
    controls=None,
    progress=None,
    cancel=None,
    restart=None,
    restart_every=None,
)
```

| `run` 的参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `ensemble` | str | `"nve"` | | `"nve"`、`"nvt"`、`"npt"` 或 `"nph"`，模拟冲击时用 `"nphug"` 或 `"msst"`，见[系综](ensembles.md) |
| `temperature` | float64 或 (float64, float64) | | K | `"nvt"` 和 `"npt"` 中恒温器的目标温度；给两个值时，分别是开始和结束时的温度，用来升温或降温。使用 `beads` 时，`"nve"` 也接受它 |
| `pressure` | float64 或 (float64, float64) | | GPa | `"npt"`、`"nph"` 和 `"nphug"` 中恒压器的目标压强；给两个值时，压强在模拟中从第一个值变到第二个值（`"nphug"` 不支持） |
| `barostat` | str | `"iso"` | | 盒子可以怎样变化：`"iso"`、`"aniso"`、`"tri"`、`"xy"`、`"x"`、`"y"` 或 `"z"`，见[恒压器](ensembles.md#barostats) |
| `thermostat` | str | `"nose-hoover"` | | `"nose-hoover"` 是恒温器链，`"langevin"` 用摩擦力和随机力控温，见[恒温器](ensembles.md#thermostats) |
| `thermostat_damping` | float64 | 100 个时间步 | ps | 恒温器的阻尼时间，必须为正；使用珠子时，设为 `math.inf` 则不对质心控温，见[路径积分](pimd.md#parameters) |
| `barostat_damping` | float64 | 1000 个时间步 | ps | 恒压器的阻尼时间，必须为正 |
| `seed` | int32 | `None` | | Langevin 动力学随机力的种子，必须为正（在 LAMMPS 中不超过 900000000）。为 `None` 时每次运行都不同。几段模拟用同一个种子时，[随机数会接着往下取](ensembles.md#seeds-over-several-runs) |
| `keep_momentum` | bool | `False` | | 使用 Langevin 动力学时，让随机力不改变总动量，见[恒温器](ensembles.md#thermostats) |
| `hugoniot`、`shock_velocity`、`msst` | | `None` | | 用于 `"nphug"` 和 `"msst"`，见 [Hugoniostat](hugoniostat.md#parameters) 和[多尺度冲击技术](msst.md#parameters) |
| `thermo` | int32 | 100 | | 每隔多少步记录一次热力学状态；开始和结束时总会记录 |
| `save_every` | int32 | `None` | | 每隔多少步把原子存进 `frames`；用 `iterate` 时必须设定 |
| `controls` | 序列 | `None` | | 模拟过程中作用在原子、盒子、时间步长或势函数上的控制项：`Hold`、`Move`、`AddForce`、`Langevin`、`Deform`、`AdaptiveTimestep`、`Switch`、`Wall`、`Indenter`、`ElectronicStopping`、`TwoTemperature`、`SpinLangevin`、`SwapAtoms`、`ChangeElements`、`ExchangeAtoms`、`ForceBias` 或 `Deposit`，见[原子组与控制项](controls.md) |
| `progress` | callable | `None` | | 用来显示进度的函数，以 `progress(done, total)` 的形式调用，参数是已经运行的步数和总步数 |
| `cancel` | `CancelToken` | `None` | | 用来中途取消模拟，取消后抛出 `Cancelled` |
| `restart` | str 或路径 | `None` | | 续算文件，每隔 `restart_every` 步以及结束时写入模拟的完整状态，之后可以接着算（仅限 MDAPY），见[续算文件](restart.md) |
| `restart_every` | int32 | 1000 | | 每隔多少步写一次续算文件 |

温度或压强给了两个值时，会在整段模拟中线性变化，与多久记录一次无关。同时使用 Langevin 动力学和恒压器时，恒压器的质量按开始时的温度计算。

## 初始速度 { #starting-velocities }

如果 `system` 有 `velocities` 列，模拟就从这些速度开始；调用 `md.velocities` 会把它们换成所有原子的随机速度。如果只想让一部分原子运动，或者要在随机速度之外再加一个速度，可以用 `thermal_velocities` 自己生成这一列。种子相同时，它返回的速度与 MDAPY 自带的分子动力学中 `md.velocities` 设置的相同。

下面把铜晶体中 x < 20 Å 的部分当作飞片，温度设为 300 K，让它以 1 km/s（即 10 Å/ps）撞向静止的其余部分：

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics, thermal_velocities

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(12, 4, 4))
flyer = crystal["positions"][:, 0] < 20.0
v = thermal_velocities(crystal, 300.0, seed=1, mask=flyer)
v[flyer, 0] += 10.0
with MolecularDynamics(crystal.with_columns(velocities=v), EAM.zhou(["Cu"])) as md:
    md.run(10)
```

| `thermal_velocities` 的参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 要赋予速度的原子，需要有 `mass` 或 `element` 列。`movable` 列为 False 的方向上速度为零，这时不再消除总动量 |
| `temperature` | float64 | | K | 温度，为零或正数 |
| `seed` | int32 | | | 随机数种子，必须为正 |
| `mask` | (N,) bool | 全部原子 | | 哪些原子获得速度；这些原子的总动量为零，其余原子保持静止 |

返回值是 (N, 3) 的 float64 数组，单位 Å/ps。速度服从高斯分布，并经过缩放，使动能与给定温度严格对应。计算时，`mask` 选中的 n 个原子共有 3n − 3 个自由度；如果有 `movable` 列，就只算其中允许运动的方向。

### 初级离位原子 { #a-knock-on-atom }

辐照损伤始于一个入射粒子撞上晶体中的某个原子，这个原子叫初级离位原子，它再去撞别的原子，形成级联碰撞。`set_pka` 用来设置这个起点：它让一个原子（默认是离盒子中心最近的那个）沿某个方向获得一定的动能，不改变其他原子的速度。下面的例子在 300 K 的钽钨晶体中，让一个钽原子沿 [1 3 5] 方向获得 5 keV：

```python
import numpy as np

from mdapy.build import build_crystal
from mdapy.simulation import set_pka, thermal_velocities

crystal = build_crystal("bcc", 3.2, elements="W", repeat=(10, 10, 10))
kinds = np.resize(np.array(["Ta", "W"]), len(crystal))
crystal = crystal.with_columns(element=kinds)
warm = crystal.with_columns(velocities=thermal_velocities(crystal, 300.0, seed=1))
shot = set_pka(warm, 5000.0, (1, 3, 5), element="Ta")
```

| `set_pka` 的参数 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 所有原子，需要有 `mass` 或 `element` 列 |
| `energy` | float64 | | eV | 这个原子的动能，必须为正 |
| `direction` | (3,) float64 | | | 速度的方向；长度多少都可以，但不能为零 |
| `index` | int32 | 离中心最近的原子 | | 选哪个原子 |
| `element` | str | 任意 | | 没有设 `index` 时，选这种元素中离中心最近的原子 |

返回的体系带有 `velocities` 列，单位 Å/ps。如果原来的体系没有速度，其他原子的速度就是零。到盒子中心的距离按周期边界计算。[辐照损伤](../examples/radiation-cascade.md)这个例子模拟了完整的级联碰撞。

## 结果 { #results }

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 当前的原子和盒子，带有 `velocities` 和 `image` 列，`info` 里有 `timestep` 和 `time`。初始体系的其他列也会保留，只有力和能量除外，因为它们已经过时。镜像标志从初始体系的镜像标志继续累加，所以接连做几次模拟时，解折叠的位置是连续的 |
| `thermo` | polars `DataFrame` | 到目前为止各段模拟的热力学状态，每次记录占一行 |
| `frames` | `System` 元组 | 到目前为止各段模拟按 `save_every` 保存的原子，每一帧的列与 `system` 相同 |
| `step` | int64 | 当前的时间步序号 |

`thermo` 有哪些列，以及某些系综和控制项会增加哪些列，见[记录与帧](records.md#columns-of-thermo)。

## 错误 { #errors }

| 抛出错误的调用 | 错误 | 什么情况下出现 |
|---|---|---|
| `MolecularDynamics` | `InvalidParameter` | 势函数不是计算器；时间步长不是正数；`log` 既不是路径也不是流，或者无法写入；`engine` 不是 `"mdapy"` 或 `"lammps"`，或者选了 `"lammps"` 却没有用 LAMMPS 计算器；MDAPY 自带的分子动力学在多个进程上使用 LAMMPS 计算器；在 LAMMPS 中，有元素没有对应的原子类型、`movable` 列固定了原子，`mass` 列与 LAMMPS 中的质量相差超过 0.5 %，或者 LAMMPS 不接受某条命令 |
| | `MissingProperty` | 体系没有元素；在 MDAPY 中则是既没有质量也没有元素 |
| | `ImportError` | 使用 LAMMPS 计算器，但没有安装 LAMMPS 的 Python 模块 |
| `velocities`、`thermal_velocities` | `InvalidParameter` | 温度为负，或者种子不是正数；对 `thermal_velocities`，还包括掩码不是每个原子一个 bool |
| `thermal_velocities` | `MissingProperty` | 体系没有质量，也没有元素 |
| `set_pka` | `InvalidParameter` | 能量不是正数；方向不是三个有限的数，或者为零；给的索引没有对应的原子；同时设了 `index` 和 `element`；体系中没有这种元素的原子 |
| | `MissingProperty` | 体系没有质量，也没有元素；体系没有元素，却设了 `element` |
| `run`、`iterate` | `InvalidParameter` | 步数为负；系综、恒压器或恒温器的名称不存在；阻尼时间、`thermo`、`save_every` 或 `seed` 不是正数；没有使用珠子却设了 `thermostat_damping=math.inf`；设了 `keep_momentum=True`，却没有在 `"nvt"` 或 `"npt"` 中使用 `"langevin"` 恒温器，或者有原子被固定或按给定速度移动 |
| | | 在 `"nve"`（没有 `beads`）或 `"nph"` 中给了 `temperature`，或者在 `"nve"` 或 `"nvt"` 中给了 `pressure`，因为这些系综不控制它们。要设定开始时的温度，请用 `velocities` |
| | | 使用恒温器但没有设正的温度，或者没有可以运动的原子；使用恒压器但没有设压强，或者在 MDAPY 中所用的计算器不能计算维里，或者在 `"nph"` 和 `"nphug"` 中原子的温度为零（没有速度） |
| | | 使用恒压器，但盒子既不是各方向都周期，也不是沿前两个矢量周期；用了 `"x"`、`"y"` 或 `"z"`，但盒子沿该轴不是周期的，或者第一个矢量不沿 x，或者第二个矢量不在 xy 平面内 |
| | | `"nphug"` 给了两个压强、给了温度、用了 Langevin 动力学、`Langevin` 控制项或 `"xy"`，或者盒子不是周期的；`hugoniot` 不是三个数，或其中的体积不是正数，或者用在了 `"nphug"` 和 `"msst"` 以外的系综上；`"msst"` 的错误见[多尺度冲击技术](msst.md#errors) |
| | 警告 | 给了模拟用不到的选项：系综没有的 `thermostat` 或 `barostat`，或者没有用 `"langevin"` 恒温器却给了 `seed` |
| | `CalculationFailed` | 在 MDAPY 中，能量或力不再是有限值 |
| `iterate` | `InvalidParameter` | 没有设 `save_every`。它会立即检查自己的参数，`run` 的其他错误则在读取各帧时才抛出 |
| `run`、`iterate`、`velocities`、`command` | `InvalidParameter` | 还在读取某次 `iterate` 的帧时就调用 |
| `command` | `InvalidParameter` | 在 MDAPY 中调用；LAMMPS 不接受某条命令 |
| `lammps` | `InvalidParameter` | 在 MDAPY 中访问，或者在 `close` 之后访问 |

!!! quote "请引用"
    使用 MDAPY 自带分子动力学的恒温器和恒压器时，引用 [Martyna 等 (1994)](../reference/references.md#martyna1994)、[Shinoda 等 (2004)](../reference/references.md#shinoda2004) 和 [Tuckerman 等 (2006)](../reference/references.md#tuckerman2006)。使用 Langevin 动力学时，引用 [Bussi 和 Parrinello (2007)](../reference/references.md#bussi2007)。

<!-- translated from e11f51cf5e81 -->

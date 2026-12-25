# 运行分子动力学

<p class="runs-on" markdown>**运行位置** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)</p>

`mdapy.simulation.MolecularDynamics(system, potential, *, timestep=0.001, log=None, beads=1, comm=None, engine=None)` 运行一个体系的分子动力学，并给出热力学状态、途中的原子和结束时的体系。使用 MDAPY 的任意计算器（例如 [EAM](potentials/eam.md)、[MIRAP](potentials/mirap.md) 或 [ASE 计算器](potentials/ase-calculators.md)）时，它在 MDAPY 内部运行，在 CPU 上，或对 `device="cuda"` 的势函数在 NVIDIA [GPU](gpu.md) 上；使用 [LAMMPS 计算器](potentials/lammps.md)时则[在 LAMMPS 中](in-lammps.md)运行。两者接受同样的调用，逐步给出同样的运行。只有 MDAPY 动力学才有的功能，LAMMPS 计算器可通过 `engine="mdapy"` 获得：见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)。[铜团簇熔化](../examples/cluster-melting.md)示例完整演示了它从头到尾的一次运行。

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
    md.frames  # 第二次运行中每 500 步的原子
    hot = md.system  # 结束时的原子，带速度和镜像
```

两次运行中的热力学状态：

```python
from mdapy.visualization import plot

thermo = md.thermo
a = (thermo["volume"] / 216) ** (1 / 3)  # 6 x 6 x 6 晶胞的晶格参数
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

![分子动力学中的温度和晶格参数](images/dynamics.png)

*从 600 K 开始的铜：一半动能立即转入势能，恒温器把其余部分保持在 300 K。恒压器把盒子从 0 K 的晶格参数 3.615 Å 扩张到 300 K、零压下的 3.648 Å；虚线之后盒子固定（nvt）。*

同样的调用可以运行 LAMMPS 没有的计算器，这里是通用 [MIRAP](potentials/mirap.md) 模型，或任何带 ASE 计算器的模型，无需安装 LAMMPS：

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

同样的调用可在三处运行。在 CPU 上，MDAPY 适合几个到几十万个原子的体系，更大的体系由 `mpirun` 启动的[多个进程](processes.md)分担。势函数在 NVIDIA 或 AMD GPU 上时，整个运行都留在显卡上，可处理数百万原子：见[在 GPU 上](gpu.md)。使用 [LAMMPS 计算器](potentials/lammps.md)时[在 LAMMPS 中](in-lammps.md)运行，以使用 MDAPY 之外的势函数和 fix。[控制项](controls.md)在三种方式下都能固定、移动、推动、加热、变形、压入和冲击原子。

## 固定不动的原子 { #atoms-held-still }

`movable` 列（(N, 3) bool，同 VASP 的选择性动力学）使原子沿值为 False 的方向保持不动，仅限 MDAPY 动力学（使用 LAMMPS 计算器时需 `engine="mdapy"`）；此时温度只计原子能运动的方向。恒压器使它们随盒子移动，相对盒子的位置不变。

## 开放边界 { #open-boundaries }

沿非周期的盒子矢量，原子可以离开盒子，例如膨胀的自由表面或蒸发的团簇；动力学会保留它们。运行在 `system` 和帧中给出的盒子会增大以容纳它们，但永远不小于 `system` 的盒子，并留有矢量长度 1e-4 的余量，与 LAMMPS 的 `m` 边界增大方式相同；`thermo` 的 `volume` 和 `pressure` 是该盒子的值。若要让分箱位置固定、不随盒子改变，请使用 [`SpatialBinning`](../analysis/spatial-binning.md#fixed-bins) 的 `bounds`。

## 参数 { #parameters }

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `system` | `System` | | | 原子，带 `element` 列（或在 MDAPY 中带 `mass` 列），有速度时带单位为 Å/ps 的 `velocities`，以及 `movable` 列（仅 MDAPY） |
| `potential` | 计算器 | | | 相互作用：`LAMMPS` 计算器在 LAMMPS 中运行；任何其他计算器在 MDAPY 中运行，需要能给出能量和力，用恒压器时还需给出维里 |
| `timestep` | float64 | 0.001 | ps | 时间步长 |
| `log` | str、路径或流 | `None` | | 把运行写入该文件（覆盖原内容）或该流（例如 `sys.stdout`）：见[日志](records.md#log) |
| `beads` | int32 | 1 | | 每个原子的环形聚合物珠子数，用于量子原子核：见[路径积分](pimd.md) |
| `comm` | mpi4py 通信器 | `None` | | 共同运行该动力学的进程；`MPI.COMM_SELF` 表示每个进程有自己的动力学；默认是 MPI 启动的全部进程：见[在多个进程上](processes.md#a-simulation-on-each-process) |
| `engine` | str | `None` | | 由谁推进时间步：`"lammps"` 即 LAMMPS，只能配 LAMMPS 计算器；`"mdapy"` 即 MDAPY 自己的动力学，任何计算器（包括 LAMMPS 计算器）都可以：见 [MDAPY 动力学中的 LAMMPS 势函数](in-lammps.md#a-lammps-potential-in-mdapys-dynamics)；默认 LAMMPS 计算器用 LAMMPS，其他用 MDAPY |

## 运行 { #running }

| 方法或属性 | 含义 |
|---|---|
| `velocities(temperature, *, seed)` | 温度（K）下的随机速度，高斯分布，总动量为零；相同的种子和原子得到相同结果，与原子位置无关 |
| `run(steps, ...)` | 运行 `steps` 步，参数见下 |
| `iterate(steps, *, save_every, ...)` | 同 `run` 一样运行，参数相同，每隔 `save_every` 步，运行一到就给出原子，而不保留：见[写入文件的帧](records.md#frames-in-files) |
| `command(commands)` | 运行任意 LAMMPS 命令，一行或多行（仅 LAMMPS）：见[在 LAMMPS 中](in-lammps.md#lammps-commands) |
| `lammps` | LAMMPS 实例本身（仅 LAMMPS） |
| `close()` | 关闭实例；离开 `with` 块时也会关闭 |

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
| `ensemble` | str | `"nve"` | | `"nve"`、`"nvt"`、`"npt"` 或 `"nph"`，冲击则为 `"nphug"` 或 `"msst"`：见[系综](ensembles.md) |
| `temperature` | float64 或 (float64, float64) | | K | 恒温器的温度，或运行开始和结束时的值；用于 `"nvt"` 和 `"npt"`，有珠子时也用于 `"nve"` |
| `pressure` | float64 或 (float64, float64) | | GPa | 恒压器的压强，或开始和结束时的值；用于 `"npt"`、`"nph"` 和 `"nphug"`（后者只取一个值） |
| `barostat` | str | `"iso"` | | 盒子可以怎样变化：`"iso"`、`"aniso"`、`"tri"`、`"xy"`、`"x"`、`"y"` 或 `"z"`：见[恒压器](ensembles.md#barostats) |
| `thermostat` | str | `"nose-hoover"` | | Nosé–Hoover 恒温器链，或 `"langevin"` 动力学：见[恒温器](ensembles.md#thermostats) |
| `thermostat_damping` | float64 | 100 个时间步 | ps | 恒温器的阻尼时间，须为正；有珠子时 `math.inf` 使质心自由：见[路径积分](pimd.md#parameters) |
| `barostat_damping` | float64 | 1000 个时间步 | ps | 恒压器的阻尼时间，须为正 |
| `seed` | int32 | `None` | | Langevin 动力学随机力的种子，须为正（LAMMPS 中至多 900000000）；`None` 时不可预测；带种子的各次运行抽取[同一个序列](ensembles.md#seeds-over-several-runs) |
| `keep_momentum` | bool | `False` | | Langevin 动力学中使随机力保持总动量：见[恒温器](ensembles.md#thermostats) |
| `hugoniot`、`shock_velocity`、`msst` | | `None` | | 用于 `"nphug"` 和 `"msst"`：见 [Hugoniostat](hugoniostat.md#parameters) 和[多尺度冲击技术](msst.md#parameters) |
| `thermo` | int32 | 100 | | 每这么多步记录一次热力学状态，开始和结束时也记录 |
| `save_every` | int32 | `None` | | 每这么多步把原子保存在 `frames` 中；`iterate` 则直接给出原子，且必须给出此参数 |
| `controls` | 序列 | `None` | | `Hold`、`Move`、`AddForce`、`Langevin`、`Deform`、`AdaptiveTimestep`、`Switch`、`Wall`、`Indenter`、`ElectronicStopping`、`TwoTemperature`、`SpinLangevin`、`SwapAtoms` 或 `Deposit`：运行期间对原子、盒子、时间步长或势函数所做的操作；见[原子组与控制项](controls.md) |
| `progress` | callable | `None` | | 按已运行步数以 `progress(done, total)` 调用 |
| `cancel` | `CancelToken` | `None` | | 停止运行，此时抛出 `Cancelled` |
| `restart` | str 或路径 | `None` | | 每 `restart_every` 步以及结束时把运行的全部状态写入该文件，仅限 MDAPY：见[续算文件](restart.md) |
| `restart_every` | int32 | 1000 | | 两次续算文件之间的步数，与 `restart` 配合 |

一次运行在各记录步之间分段进行；各段的运行结果与一次连续运行相同，从起始值到终值变化的温度或压强跨越所有分段连续变化。Langevin 动力学配恒压器时，恒压器质量按起始温度确定。

## 初始速度 { #starting-velocities }

`system` 中若有速度，动力学就从它开始；`thermal_velocities` 为体系给出某温度下的速度，与 MDAPY 中用相同种子的 `velocities` 给出的相同，可给全部原子，也可给一部分原子而其余静止：例如一块 300 K 的铜飞片以 1 km/s（10 Å/ps）撞击其余部分，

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
| `system` | `System` | | | 原子，带 `mass` 或 `element` 列；`movable` 列使原子沿值为 False 的方向保持静止，此时不去除其总动量 |
| `temperature` | float64 | | K | 温度，不能为负 |
| `seed` | int32 | | | 随机数种子，须为正 |
| `mask` | (N,) bool | 全部原子 | | 获得速度的原子，它们之间总动量为零；其余原子没有速度 |

它返回 (N, 3) float64 速度，单位 Å/ps：高斯分布，并缩放使其动能等于该温度在 `mask` 中 n 个原子的 3n − 3 个方向上（或 `movable` 列放开的方向上）对应的动能。

### 撞出原子 { #a-knock-on-atom }

`set_pka` 用于启动碰撞级联：它给一个原子（初级离位原子）沿某方向的动能，默认是最靠近盒子中心的原子，其他原子的速度保持不变。下面是在温热的钽钨晶体中沿 [1 3 5] 给一个钽原子 5 keV：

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
| `system` | `System` | | | 原子，带 `mass` 或 `element` 列 |
| `energy` | float64 | | eV | 该原子的动能，须为正 |
| `direction` | (3,) float64 | | | 速度方向，长度任意但不能为零 |
| `index` | int32 | 最靠近中心的原子 | | 该原子 |
| `element` | str | 任意 | | 不给 `index` 时，取该元素中最靠近中心的原子 |

中心是盒子的中心，到中心的距离跨周期方向计算。它返回带单位为 Å/ps 的 `velocities` 列的体系；若原体系没有速度，其他原子的速度为零。示例[辐照损伤](../examples/radiation-cascade.md)从它开始运行级联。

## 结果 { #results }

| 属性 | 类型 | 含义 |
|---|---|---|
| `system` | `System` | 当前的原子，带 `velocities` 和 `image` 列、盒子，以及 `info` 中的 `timestep` 和 `time`；镜像标志从起始体系的标志接着计数，因此各次运行连接起来后，展开的位置是连续的；带 `system` 的其他列，但不包括力和能量，因为它们会过时 |
| `thermo` | polars `DataFrame` | 迄今全部运行的热力学状态，每条记录一行 |
| `frames` | `System` 元组 | `run` 的 `save_every` 在迄今全部运行中保存的原子，按 `system` 给出的形式 |
| `step` | int64 | 时间步序号 |

`thermo` 的各列以及系综和控制项增加的列见[记录与帧](records.md#columns-of-thermo)。

## 错误 { #errors }

| 抛出者 | 错误 | 条件 |
|---|---|---|
| `MolecularDynamics` | `InvalidParameter` | 势函数不是计算器；时间步长不为正；`log` 既不是路径也不是流，或无法写入；`engine` 不是 `"mdapy"` 和 `"lammps"`，或为 `"lammps"` 但没有 LAMMPS 计算器；在多个进程上的 MDAPY 动力学中使用 LAMMPS 计算器；在 LAMMPS 中，元素没有原子类型、`movable` 列固定了原子，或 LAMMPS 拒绝命令 |
| | `MissingProperty` | 体系没有元素（或在 MDAPY 中没有质量） |
| | `ImportError` | 使用 LAMMPS 计算器但没有 LAMMPS Python 模块 |
| `velocities`、`thermal_velocities` | `InvalidParameter` | 温度为负或种子不为正；对 `thermal_velocities`，mask 不是每个原子一个 bool |
| `thermal_velocities` | `MissingProperty` | 体系没有质量或元素 |
| `set_pka` | `InvalidParameter` | 能量不为正；方向不是三个有限数或为零；index 不对应原子；同时给出 `index` 和 `element`；没有原子是该元素 |
| | `MissingProperty` | 体系没有质量或元素；对没有元素的体系给出 `element` |
| `run`、`iterate` | `InvalidParameter` | 步数为负；系综、恒压器或恒温器未知；阻尼时间、`thermo`、`save_every` 或 `seed` 不为正；没有珠子时 `thermostat_damping=math.inf` |
| | | 在 `"nve"`（没有珠子时）或 `"nph"` 中给出 `temperature`，或在 `"nve"` 或 `"nvt"` 中给出 `pressure`，因为没有东西维持它们：起始温度由 `velocities` 给出 |
| | | 恒温器没有正的温度或没有可自由运动的原子；恒压器没有压强，或在 MDAPY 中所用计算器不给维里，或 `"nph"` 和 `"nphug"` 中原子没有温度 |
| | | 盒子无法采用的恒压器：非全周期盒子中的 `"aniso"` 或 `"tri"`，前两个矢量方向不周期的盒子中的 `"xy"`，该轴不周期或不是 LAMMPS 形式的盒子中的 `"x"`、`"y"` 或 `"z"` |
| | | `"nphug"` 给了两个压强、温度、Langevin 动力学、控制项、`"xy"`，或盒子非周期；`hugoniot` 不是三个数且体积为正，或给了其他系综；`"msst"` 的错误见[多尺度冲击技术](msst.md#errors) |
| | 警告 | 运行不读取的其他选项：该系综没有的恒温器、恒压器或阻尼时间，或没有 `"langevin"` 恒温器时的 `seed` |
| | `CalculationFailed` | 在 MDAPY 中能量或力变为非有限值 |
| `iterate` | `InvalidParameter` | 没有 `save_every`；它立即检查自身选项，`run` 的其余错误在读取帧时抛出 |
| `run`、`iterate`、`velocities`、`command` | `InvalidParameter` | 在读取 `iterate` 的帧期间调用 |
| `command` | `InvalidParameter` | 在 MDAPY 中调用；LAMMPS 拒绝命令 |
| `lammps` | `InvalidParameter` | 在 MDAPY 中访问；`close` 之后 |

!!! quote "请引用"
    使用 MDAPY 自己的动力学时：恒温器和恒压器引用 [Martyna et al. (1994)](../reference/references.md#martyna1994)、[Shinoda et al. (2004)](../reference/references.md#shinoda2004) 和 [Tuckerman et al. (2006)](../reference/references.md#tuckerman2006)；Langevin 动力学引用 [Bussi and Parrinello (2007)](../reference/references.md#bussi2007)。

<!-- translated from e06467320b73 -->

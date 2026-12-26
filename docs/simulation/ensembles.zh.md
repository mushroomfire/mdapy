# 系综

<p class="runs-on" markdown>**运行环境** CPU · [GPU](gpu.md) · [LAMMPS](in-lammps.md)，对应 `fix nve`、`nvt`、`npt`、`nph` 和 `langevin`</p>

[`run`](running.md#running) 的 `ensemble` 指明动力学保持什么不变：能量、温度、压强，或对冲击而言波后的状态。恒温器保持温度，恒压器保持压强；它们的目标值可以在一次运行中变化。

把铜在零压下 20 ps 内从 300 K 加热到 900 K，盒子沿每个轴自由变化：晶格参数随温度增大，即热膨胀。

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))  # 864 个原子
copper = EAM.zhou(["Cu"])

with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(2500, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    start = len(md.thermo)
    md.run(
        10000,
        ensemble="npt",
        temperature=(300, 900),  # 开始时 300 K，结束时 900 K
        pressure=0.0,
        barostat="aniso",
        thermo=100,
    )
    heating = md.thermo[start:]
```

```python
from mdapy.visualization import plot

a = (heating["volume"] / 216) ** (1 / 3)  # 6 x 6 x 6 晶胞的晶格参数
with plot.style():
    fig, ax = plot.figure("single", 70)
    ax.plot(heating["temperature"], a, ".", markersize=3)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Lattice parameter (Å)")
    plot.save(fig, "images/ensembles", formats=("png",))
```

![零压下加热的铜的晶格参数](images/ensembles.png)

*每个点是运行中的一条记录：原子温度在从 300 K 升到 900 K 的目标值附近散布，盒子在零压下随之变化。*

| `ensemble` | 保持不变 | LAMMPS |
|---|---|---|
| `"nve"` | 能量 | `fix nve` |
| `"nvt"` | 温度，用恒温器 | `fix nvt`，或 `fix langevin` 加 `fix nve` |
| `"npt"` | 温度和压强，用恒温器和恒压器 | `fix npt`，或 `fix langevin` 加 `fix nph` |
| `"nph"` | 压强，仅用恒压器 | `fix nph` |
| `"nphug"` | 压强，以及能量处于某参考态的 Hugoniot 曲线上：见 [Hugoniostat](hugoniostat.md) | `fix nphug` |
| `"msst"` | 沿某一轴的应力处于冲击的 Rayleigh 线上：见[多尺度冲击技术](msst.md) | `fix msst` |

## 恒温器 { #thermostats }

默认的 `thermostat="nose-hoover"` 是由三个 Nosé–Hoover 恒温器组成的链：确定性的，同样的起点给出同样的运行。`thermostat="langevin"` 给每个原子加摩擦力和随机力，同 LAMMPS 的 `fix langevin` 配 `fix nve` 或 `fix nph`，随机数来自 `seed`。`thermostat_damping`（默认 100 个时间步）是恒温器把温度带到目标值所用的时间。[`Langevin` 控制项](controls.md)则只是一组原子的热浴。

Nosé–Hoover 链只缩放原子已有的速度。静止在平衡位置附近的晶体，无论目标温度是多少，都会在许多皮秒内停留在 0 K 附近，因此应先用 [`md.velocities`](running.md#parameters) 给原子速度；若十个阻尼时间之后原子仍然是冷的，`run` 会发出警告。Langevin 动力学自己就能加热静止的原子。

`keep_momentum=True` 使随机力之和为零，从而在没有固定或移动原子时保持总动量。每个原子按其质量分担总和的一部分，这正是噪声赋予质心的速度：于是无论质量如何，速度都符合固定动量下的平衡分布。在 GPU 混合精度下，单精度的力本身会使动量略有移动。

以 LAMMPS 为引擎时，这对应 `fix langevin ... zero yes`，它让每个原子承担相等的份额。质量相等时两者相同；质量不等时温度偏高，对 $N$ 个原子，偏高量与目标温度之比为

$$
\frac{\langle m \rangle \langle 1/m \rangle - 1}{N - 1}
$$

其中的均值是质量 $m$ 及其倒数在原子上的平均：32 个原子且其中一半质量是另一半的四倍时为 1.8 %，1000 个原子时为 0.06 %。

### 多次运行中的种子 { #seeds-over-several-runs }

在 MDAPY 动力学中，一个 `seed` 的随机数是 `MolecularDynamics` 各次运行上的同一个序列：带种子的运行从上一次用该种子的运行停下处继续，因此用同一种子先 `run(300)` 再 `run(700)` 就是 `run(1000)`，一系列短运行的循环，或平衡及其之后的运行，其噪声永不重复，就像 LAMMPS 中一直保持定义的 fix 在脚本的多次运行中延续其随机数。这对 `run` 的 `seed`，以及 `Langevin`、`TwoTemperature`、`SpinLangevin`、`SwapAtoms` 和 `Deposit` 控制项的种子都成立，在 CPU、GPU 和[多个进程](processes.md)上都成立，并经由[续算文件](restart.md)保持，续算文件记录每个种子用到了哪里。每类噪声各自记录自己的种子，首次出现的种子从它的第一个数开始；同一运行中种子相同的热浴抽取序列中同样的数，各用于自己的原子。不给种子时每次运行抽取新的种子。

以 LAMMPS 为引擎时，该序列不会跨运行延续，因为 MDAPY 为每次运行重新定义 fix，但没有哪次运行会再次抽取以前运行抽过的数：用某种子的第一次运行把该种子本身交给 LAMMPS，之后每次用它的运行则交给由该种子、噪声种类和运行序号生成的另一个种子。同样顺序的同样运行给出同样的原子；但在此情况下 `run(300)` 再 `run(700)` 不等于 `run(1000)`。

## 恒压器 { #barostats }

`barostat_damping`（默认 1000 个时间步）是恒压器把压强带到目标值所用的时间。`barostat` 指明盒子可以怎样变化：

| `barostat` | 盒子 | LAMMPS |
|---|---|---|
| `"iso"` | 各方向同样变化 | `iso` |
| `"aniso"` | 沿各轴变化，要求盒子各方向均为周期 | `aniso` |
| `"tri"` | 任意变化，要求盒子各方向均为周期 | `tri` |
| `"xy"` | 沿前两个矢量同样变化，第三个保持不变，要求盒子沿这两个方向周期 | `x`、`y`、`couple xy` |
| `"x"`、`"y"`、`"z"` | 仅沿该轴变化，其他保持不变，要求盒子沿该轴周期，且第一个矢量沿 x、第二个在 xy 平面内 | `x`、`y` 或 `z` |

[二维薄片](../properties/sheets.md#molecular-dynamics)只在其平面内变化。

## MDAPY 如何积分 { #how-mdapy-integrates }

一次运行中的一步，按 MDAPY 执行的顺序（[MSST](msst.md) 有自己的顺序）：

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 460}}}%%
flowchart TB
    A["<b>步开始</b>：Deposit 移出一些原子并放入另一些，然后重算力 · Switch 的权重"] --> B
    B["<b>恒温器的前半步</b><br/>Langevin 和热浴：半步的摩擦和噪声<br/>恒压器与原子的 Nosé–Hoover 链；恒压器的速度"] --> C
    C["<b>半步踢动</b>：用力把速度更新半步"] --> D
    D["<b>漂移</b>：位置更新一整步；恒压器下盒子也更新"] --> E
    E["<b>壁面</b>把越过它的原子放回"] --> F
    F["<b>力</b>：计算器，使用带 1 Å skin 的近邻列表，原子移动过远时重建<br/>随后是 Switch 的混合 · Indenter · ElectronicStopping · AddForce<br/>最后 Hold 和 Move 设定其原子的速度"] --> G
    G["<b>半步踢动</b>"] --> H
    H["<b>恒温器的后半步</b>，顺序相反"] --> I
    I["<b>步结束</b>：SwapAtoms 交换原子，然后重算力 · Deform 改变盒子 · AdaptiveTimestep 设定下一步长"] --> R{"该记录<br/>了吗？"}
    R -- "是" --> W["thermo · 帧 · log · restart"]
    R -- "否" --> N(["下一步，从头开始"])
    W --> N
```

在 [GPU](gpu.md) 上，上图中的各步都在显卡上执行；每一步只复制回恒温器和恒压器所需的几个数。使用[路径积分](pimd.md)时，力对每个珠子分别计算。[控制项](controls.md#how-they-act)在图中标有其名称的框处起作用。

MDAPY 以相同的步骤积分 LAMMPS 的 fix `nve`、`nvt`、`npt`、`nph`、`nphug` 和 `msst` 所积分的运动方程：velocity Verlet、三个 Nosé–Hoover 恒温器链，以及对盒子长度和倾斜的 Martyna–Tobias–Klein 恒压器。它的物理常数是 MDAPY 的（CODATA 2018），与 LAMMPS metal 单位的常数相差约百万分之一。Langevin 动力学在每步之前和之后各加半步的摩擦力和随机力。每一步调用一次计算器；带 1 Å skin 的近邻列表可用于多步，恒压器或 `Deform` 改变盒子时也是如此，直到原子运动和盒子应变合起来可能把不在列表中的原子对带进截断半径。质量取 `mass` 列或元素的质量。LAMMPS 取元素的质量或势函数文件（例如 EAM 文件）中的质量；使用 `LAMMPS` 计算器时，若 `mass` 列与之相差超过 0.5 %，`MolecularDynamics` 抛出 `InvalidParameter`：MDAPY 自己的动力学（`engine="mdapy"`）采用该列的质量。

## 错误 { #errors }

系综、恒温器和恒压器抛出 [`run`](running.md#errors) 中为它们列出的错误。

!!! quote "请引用"
    使用 MDAPY 自己的动力学时：恒温器和恒压器引用 [Martyna et al. (1994)](../reference/references.md#martyna1994)、[Shinoda et al. (2004)](../reference/references.md#shinoda2004) 和 [Tuckerman et al. (2006)](../reference/references.md#tuckerman2006)；Langevin 动力学引用 [Bussi and Parrinello (2007)](../reference/references.md#bussi2007)。

<!-- translated from 24fc75c5c0c1 -->

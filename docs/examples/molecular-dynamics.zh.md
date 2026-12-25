# 从 MDAPY 运行 LAMMPS

[`MolecularDynamics`](../simulation/running.md) 从 Python 在 LAMMPS 中运行分子动力学：原子来自一个 `System`，由 LAMMPS 移动它们，MDAPY 沿途保存热力学状态和原子，供它的分析直接读取。本页加热铜直到熔化，并在两个温度下拉伸它，然后说明这一接口不适用于什么，以及如何用 Kokkos 在多个线程或 GPU 上运行 LAMMPS。

需要 LAMMPS 的 Python 模块，且编译时包含势函数所需的样式，见 [LAMMPS 文档](https://docs.lammps.org/Python_install.html)。势函数是一个 [LAMMPS 计算器](../simulation/potentials/lammps.md)：可以是 LAMMPS 在 metal 单位下计算的任何相互作用。这里用 Zhou 等人的铜 EAM 势，MDAPY 把它写成供 LAMMPS 读取的文件：

<!-- skip-test -->
```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM, LAMMPS
from mdapy.simulation import MolecularDynamics

EAM.zhou(["Cu"]).write("Cu_zhou.eam.alloy")
potential = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_zhou.eam.alloy Cu", elements=["Cu"]
)
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
```

## 加热直到熔化 { #heating-until-it-melts }

先在 300 K、零压强下运行 10 ps，然后在 100 ps 内从 300 K 加热到 2200 K，每 5 ps 保存一次原子。864 个原子的 55000 步约需半分钟：

<!-- skip-test -->
```python
with MolecularDynamics(crystal, potential, timestep=0.002) as md:
    md.velocities(300, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0)
    md.run(
        50000,
        ensemble="npt",
        temperature=(300, 2200),
        pressure=0.0,
        thermo=500,
        save_every=2500,
    )
    thermo, frames = md.thermo, md.frames
```

`thermo` 是每 500 步状态的 polars 表；`frames` 是每 2500 步的原子，每个都是一个 `System`。用 [q6 键](../analysis/steinhardt.md)衡量的原子有序性可以区分固体和液体：

<!-- skip-test -->
```python
from mdapy.analysis import SteinhardtParameters
from mdapy.visualization import plot


def thermostat(time):
    """The temperature of the thermostat at a time in ps."""
    return 300 + (2200 - 300) * (time - 10) / 100


q6 = SteinhardtParameters([6], num_neighbors=12, solid=True)
solid = [q6.compute(frame).solid.mean() for frame in frames]
heated = thermo.filter(thermo["time"] >= 10)
n = len(crystal)

with plot.style():
    fig, (a, b, c) = plot.figure("double", 55, nrows=1, ncols=3, sharex=True)
    a.plot(thermostat(heated["time"]), heated["potential_energy"] / n)
    a.set_ylabel("Potential energy (eV/atom)")
    b.plot(thermostat(heated["time"]), heated["volume"] / n)
    b.set_ylabel("Volume (Å³/atom)")
    c.plot([thermostat(f.info["time"]) for f in frames], solid, marker="o")
    c.set_ylabel("Solid fraction")
    for ax, label in zip((a, b, c), "abc"):
        ax.set_xlabel("Temperature of the thermostat (K)")
        plot.panel_label(ax, label)
    plot.save(fig, "images/md-melting", formats=("png",))
```

![从 300 K 加热到 2200 K 的铜的势能、体积和固体分数](images/md-melting.png)

*a、b：能量和体积随温度稳定上升，在晶体熔化处发生突变。c：按 q6 键判断处于固态环境中的原子。*

晶体在约 1550 K 熔化。没有表面作为起点时，晶体要远高于熔点才熔化，而以 19 K/ps 加热时它也没有多少时间这样做；固液共存的温度才是熔点，[`melting_point`](../properties/melting-point.md) 由同时含有两相的盒子求出它。

## 恒温拉伸 { #stretching-at-constant-temperature }

在 `run` 的 `controls` 中加入 [`Deform`](../simulation/deformation.md)，在盒子于零压强下弛豫之后，沿 x 以每 ps 0.1 % 的速率拉伸到 10 %，温度分别为 1 K 和 300 K；在 LAMMPS 中它就是 `fix deform`：

<!-- skip-test -->
```python
from mdapy.simulation.controls import Deform

curves = {}
for temperature in (1.0, 300.0):
    with MolecularDynamics(crystal, potential, timestep=0.002) as md:
        md.velocities(2 * temperature, seed=1)
        md.run(
            10000,
            ensemble="npt",
            temperature=temperature,
            pressure=0.0,
            barostat="aniso",
        )
        start = len(md.thermo)
        md.run(
            50000,
            ensemble="nvt",
            temperature=temperature,
            thermo=250,
            controls=Deform(xx=0.001),
        )
        stretched = md.thermo[start:]
    volume = stretched["volume"].to_numpy()
    stress = np.stack(stretched["stress"].to_numpy())
    curves[temperature] = (volume / volume[0] - 1, stress[:, 0])
```

同样的应变但不加热：应变晶体的应力，由势函数直接给出。

<!-- skip-test -->
```python
import mdapy

strains = np.linspace(0, 0.1, 11)
static = []
for strain in strains:
    matrix = crystal.box.matrix * [[1 + strain], [1], [1]]
    strained = crystal.with_box(mdapy.Box(matrix), scale_positions=True)
    static.append(potential.compute(strained, ("energy", "virial")).stress[0, 0])

with plot.style():
    fig, ax = plot.figure("single")
    for temperature, (strain, stress) in curves.items():
        ax.plot(strain * 100, stress, label=f"{temperature:.0f} K")
    ax.plot(strains * 100, static, "o", color="black", label="0 K, static")
    ax.set_xlabel("Strain along x (%)")
    ax.set_ylabel("Stress along x (GPa)")
    ax.legend()
    plot.save(fig, "images/md-stretch", formats=("png",))
```

![铜沿 x 拉伸时的应力-应变曲线：1 K、300 K，以及无动力学的 0 K](images/md-stretch.png)

*1 K 时，运行结果跟随静态晶体的应力直到约 7 % 应变，此后晶体失稳，应力不再上升；保持完美的静态晶体则继续上升。300 K 时晶体更软。曲线从一开始就弯曲：该势函数的铜在零应变时刚度为 168.5 GPa，随拉伸而下降。*

盒子在 y 和 z 方向的尺寸保持不变，因此这是单轴应变。要得到单轴应力（y 和 z 在零压强下自由），在 `Deform` 旁边加上 `ensemble="npt"`、`pressure=0.0` 和 `barostat="aniso"`，即可使它们保持零应力。

## 能做什么 { #what-it-does }

| 任务 | 做法 |
|---|---|
| 保持温度、压强或两者 | `run(steps, ensemble="nvt", temperature=300)`、`"npt"` 配 `pressure=0.0`、`"nph"` 或 `"nve"` |
| 加热、冷却、压缩 | 给一对数值，`temperature=(300, 2200)` 或 `pressure=(0, 10)`，在运行过程中从第一个值变到第二个值 |
| 让盒子改变形状 | `barostat="aniso"` 沿各轴，`"tri"` 任意变化，`"xy"` 在[二维薄片](../properties/sheets.md)平面内 |
| 保留原子供分析 | `save_every=` 给出 `frames`，每个是一个 `System`，可用于 MDAPY 的任何分析；`md.iterate(steps, save_every=...)` 随运行逐个给出，用于写文件或分析，不保留任何帧 |
| 从结束处继续 | `md.system` 保存原子（含速度和镜像标志），可用于 [`minimize`](../simulation/minimize.md)、分析或写文件 |
| 固定、移动、推动或加热原子组，使盒子变形 | `run` 的 `controls=`：`Hold`、`Move`、`AddForce`、`Langevin` 和 `Deform`，它们成为 LAMMPS 的 fix（[原子组与控制项](../simulation/controls.md)） |
| 添加 LAMMPS 的 fix 或 compute | 在 `run` 之前用 `md.command(...)`，之后 `unfix` |
| 读取 LAMMPS 保存的内容 | `md.lammps`，即 LAMMPS 实例，例如 `md.lammps.get_thermo("pe")` 或 `extract_compute` |

MDAPY 的若干函数以这种方式运行分子动力学：[弹性常数](../properties/md-elastic.md)、[自由能](../properties/free-energy.md)、[熔点](../properties/melting-point.md)、[压强-温度相图](../properties/pressure-temperature.md)和[有限温度层错](../properties/stacking-fault-temperature.md)；[有限温度声子](../properties/thermal-phonons.md)在 MDAPY 中运行其分子动力学，对 LAMMPS 计算器则在 LAMMPS 中运行。

## 不适用的情形 { #what-it-is-not-made-for }

| 不适用于 | 原因 | 替代做法 |
|---|---|---|
| 电荷、键和分子：带电荷平衡的 ReaxFF、水、聚合物 | LAMMPS 按 `atom_style atomic` 保存原子：位置、速度和类型 | 使用 LAMMPS 输入脚本；用 [`mdapy.io.read_trajectory`](../structures/trajectory.md) 读它的 dump 文件 |
| metal 以外的单位 | MDAPY 的单位就是 metal 单位：Å、eV、ps | 用适用于 metal 单位的势函数 |
| 多节点的 MPI | MDAPY 在自己的进程中运行 LAMMPS | 用 Kokkos 使用单节点的线程或一块 GPU（见下）；需要更多时，用 `mpirun` 运行输入脚本，再用 MDAPY 处理其 dump 文件 |
| 自定义积分器，如剪切流的 `fix nvt/sllod` | 每次 `run` 都会添加它自己的恒温器或恒压器，第二个会使原子移动两次 | 改用 LAMMPS 的 fix 和 `md.command("run 10000")`：`thermo` 和 `frames` 只记录 `run`，之后由 `md.system` 读取原子 |
| 在 `frames` 中保存大体系的许多帧 | `frames` 留在内存中 | `mdapy.io.write(path, md.iterate(...))`，随运行写入（[写入文件的帧](../simulation/records.md#frames-in-files)），或 `md.command("dump ...")`；用 `mdapy.io.read_trajectory` 读取 |

## 用 Kokkos 使用多线程和 GPU { #several-threads-and-gpus-with-kokkos }

用 [KOKKOS 包](https://docs.lammps.org/Speed_kokkos.html)编译的 LAMMPS 可在 CPU 的多个线程或 GPU 上运行它的样式。用计算器的 `cmdargs` 打开；`-sf kk` 采用每个样式的 Kokkos 版本，这里是 `eam/alloy/kk`：

<!-- skip-test -->
```python
threads = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_zhou.eam.alloy Cu",
    elements=["Cu"],
    cmdargs=["-k", "on", "t", "4", "-sf", "kk"],
)
```

| 运行位置 | `cmdargs` | LAMMPS 编译要求 |
|---|---|---|
| 4 个线程 | `["-k", "on", "t", "4", "-sf", "kk"]` | 带 Threads 或 OpenMP 后端的 KOKKOS |
| 1 块 GPU | `["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half"]` | 带 CUDA、HIP 或 SYCL 的 KOKKOS |

其余保持不变：`MolecularDynamics(crystal, threads)`，除舍入误差外结果相同。没有 Kokkos 版本的样式照旧在单线程上运行；LAMMPS 在日志中说明哪个样式在哪里运行，在 `cmdargs` 中加 `"-log", "md.log"` 可保留日志：`KOKKOS mode ... is enabled` 和 `pair eam/alloy/kk`。Kokkos 在一个进程中只启动一次，因此第一个带 Kokkos 的实例的设置对其他实例同样有效，MDAPY 在 Python 退出时关闭它。[CrCoNi 示例](crconi.md#from-molecular-dynamics)就是这样用 `pair_style nep/kk` 在 GPU 上运行分子动力学的。

## 另见 { #see-also }

- [LAMMPS 计算器](../simulation/potentials/lammps.md)和[运行分子动力学](../simulation/running.md)。
- [原子组与控制项](../simulation/controls.md)和[变形](../simulation/deformation.md)。
- [记录与帧](../simulation/records.md)和 [Steinhardt 参数](../analysis/steinhardt.md)。

下一篇（性质部分）：[铜的缺陷能量](defect-energies.md)。

<!-- translated from 02facbf9740c -->

# 从 MDAPY 运行 LAMMPS

如果你的势函数是 LAMMPS 的，[`MolecularDynamics`](../simulation/running.md) 可以从 Python 在 LAMMPS 中运行 MD。原子来自一个 `System`，由 LAMMPS 移动它们。MDAPY 在运行过程中记录热力学状态和原子，其形式可供它的分析直接使用。

本页加热铜直到熔化，然后在两个温度下拉伸它。最后说明这个接口不适用于什么，以及如何用 Kokkos 在多个线程或 GPU 上运行 LAMMPS。

需要 LAMMPS 的 Python 模块，编译时要包含势函数所用的 style，方法见 [LAMMPS 文档](https://docs.lammps.org/Python_install.html)。势函数是一个 [LAMMPS 计算器](../simulation/potentials/lammps.md)，可以是 LAMMPS 在 metal 单位制下计算的任何相互作用。本页使用 Zhou 等人的铜 EAM 势函数，MDAPY 把它写成供 LAMMPS 读取的文件：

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

先在 300 K 和零压强下运行 10 ps，然后在 100 ps 内把晶体从 300 K 加热到 2200 K，每 5 ps 记录一次原子。864 个原子的 55000 步约需半分钟：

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

`thermo` 是 polars 表，包含每 500 步的状态。`frames` 是列表，包含每 2500 步的原子，每个都是一个 `System`。要区分固体和液体，可以利用原子的有序程度，它由 [q6 键](../analysis/steinhardt.md)得到：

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

*从 300 K 加热到 2200 K 的铜。a、b：势能和体积随温度平稳上升，在晶体熔化处突变。c：处于固态环境中的原子的分数，由原子的 q6 键判断。*

晶体在约 1550 K 熔化，但这不是它的熔点。没有表面的晶体缺少熔化开始的地方，要远高于熔点才会熔化。以 19 K/ps 加热，留给它熔化的时间也很少。熔点是固体与液体共存的温度，[`melting_point`](../properties/melting-point.md) 用同时包含两相的盒子求出它。

## 恒温拉伸 { #stretching-at-constant-temperature }

要在运行过程中拉伸盒子，请把 [`Deform`](../simulation/deformation.md) 传给 `run` 的 `controls`，LAMMPS 这时使用它的 `fix deform`。盒子先在零压强下弛豫，然后沿 x 以每 ps 0.1 % 的速率拉伸到应变 10 %。在 1 K 和 300 K 下各做一次：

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

作为比较，下面的代码在原子不运动的情况下计算晶体在同样应变下的应力，并绘制曲线：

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

![铜沿 x 拉伸时应力随应变的变化：1 K、300 K，以及无动力学的 0 K](images/md-stretch.png)

*铜沿 x 拉伸时的应力，来自 1 K 和 300 K 的 MD（线）以及静态晶体（点）。*

在 1 K 时，MD 的应力与静态晶体一致，直到约 7 % 的应变。晶体在那里失稳：应力下降，之后只缓慢上升。静态晶体不会失稳，因为它的原子始终位于完美的点阵上，因此应力继续上升。在 300 K 时，晶体在失稳之前更软。曲线从一开始就弯曲，因为铜的刚度随拉伸下降。对这个势函数，零应变时的刚度为 168.5 GPa。

盒子沿 y 和 z 的尺寸不变，因此这是单轴应变。要得到单轴应力，y 和 z 必须能自由变化。请把 `Deform` 与 `ensemble="npt"`、`pressure=0.0` 和 `barostat="aniso"` 结合使用，使沿 y 和 z 的应力保持为零。

## 能做什么 { #what-it-does }

| 任务 | 做法 |
|---|---|
| 保持温度、压强或两者 | `run(steps, ensemble="nvt", temperature=300)`、`"npt"` 配 `pressure=0.0`、`"nph"` 或 `"nve"` |
| 加热、冷却、压缩 | 给出一对数值，即 `temperature=(300, 2200)` 或 `pressure=(0, 10)`，运行过程中从第一个值变到第二个值 |
| 让盒子改变形状 | `barostat="aniso"` 沿各轴，`"tri"` 任意变化，`"xy"` 在[二维薄片](../properties/sheets.md)的平面内 |
| 记录原子供分析 | `save_every=` 填充 `frames`，每一帧是一个 `System`，可用于 MDAPY 的任何分析；`md.iterate(steps, save_every=...)` 在运行过程中逐帧给出，供写文件或分析，不保存任何帧 |
| 从结束处继续 | `md.system` 包含原子及其速度和镜像标志，可用于 [`minimize`](../simulation/minimize.md)、分析或写文件 |
| 固定、移动、推动或加热原子组，使盒子变形 | `run` 的 `controls=`：`Hold`、`Move`、`AddForce`、`Langevin` 和 `Deform`，它们成为 LAMMPS 的 fix（[原子组与控制项](../simulation/controls.md)） |
| 添加 LAMMPS 的 fix 或 compute | 在 `run` 之前用 `md.command(...)`，之后用 `unfix` |
| 从 LAMMPS 读取数据 | `md.lammps`，即 LAMMPS 实例，例如 `md.lammps.get_thermo("pe")` 或 `extract_compute` |

有几种性质计算在给出 LAMMPS 计算器时，也在 LAMMPS 中运行 MD：[弹性常数](../properties/md-elastic.md)、[自由能](../properties/free-energy.md)、[熔点](../properties/melting-point.md)、[压强–温度相图](../properties/pressure-temperature.md)、[有限温度下的层错](../properties/stacking-fault-temperature.md)和[有限温度下的声子](../properties/thermal-phonons.md)。

## 不适用的情形 { #what-it-is-not-made-for }

| 不适用于 | 原因 | 替代做法 |
|---|---|---|
| 电荷、键和分子：带电荷平衡的 ReaxFF、水、聚合物 | LAMMPS 按 `atom_style atomic` 保存原子：位置、速度和类型 | 使用 LAMMPS 输入脚本，用 [`mdapy.io.read_trajectory`](../structures/trajectory.md) 读取它的 dump 文件 |
| metal 以外的单位制 | MDAPY 使用 metal 单位制：Å、eV、ps | 使用 metal 单位制的势函数 |
| 自己选用的积分器，例如用于剪切流的 `fix nvt/sllod` | 每次 `run` 都会添加自己的恒温器或恒压器，再加一个会使原子移动两次 | 使用 fix 和 `md.command("run 10000")`；`thermo` 和 `frames` 只记录 `run`，但之后 `md.system` 会读取原子 |
| 在 `frames` 中保存大体系的许多帧 | `frames` 留在内存中 | `mdapy.io.write(path, md.iterate(...))`，在运行过程中写入（[写入文件的帧](../simulation/records.md#frames-in-files)），或 `md.command("dump ...")`；用 `mdapy.io.read_trajectory` 读取 |

可以在许多进程或节点上运行。请用 `mpirun` 启动同一个脚本，见[用 MPI 在多个进程上运行 LAMMPS](mpi.md)。

## 用 Kokkos 使用多线程和 GPU { #several-threads-and-gpus-with-kokkos }

如果 LAMMPS 编译时包含 [KOKKOS 包](https://docs.lammps.org/Speed_kokkos.html)，就可以在 CPU 的多个线程或 GPU 上运行它的 style。用计算器的 `cmdargs` 打开这项功能。参数 `-sf kk` 选用每个 style 的 Kokkos 版本，这里是 `eam/alloy/kk`：

<!-- skip-test -->
```python
threads = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_zhou.eam.alloy Cu",
    elements=["Cu"],
    cmdargs=["-k", "on", "t", "4", "-sf", "kk"],
)
```

| 在哪里运行 | `cmdargs` | LAMMPS 编译时包含 |
|---|---|---|
| 4 个线程 | `["-k", "on", "t", "4", "-sf", "kk"]` | KOKKOS，使用 Threads 或 OpenMP 后端 |
| 1 块 GPU | `["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "newton", "on", "neigh", "half"]` | KOKKOS，使用 CUDA、HIP 或 SYCL |

其余都不变：调用 `MolecularDynamics(crystal, threads)`，除舍入误差外结果一致。没有 Kokkos 版本的 style 照旧在一个线程上运行。要查看哪个 style 在哪里运行，请在 `cmdargs` 中加入 `"-log", "md.log"` 以保留 LAMMPS 的日志，并在其中查找 `KOKKOS mode ... is enabled` 和 `pair eam/alloy/kk`。

Kokkos 在一个进程中只启动一次。因此，第一个使用 Kokkos 的实例的设置，对之后的所有实例都有效。MDAPY 在 Python 退出时关闭 Kokkos。[CrCoNi 示例](crconi.md#from-molecular-dynamics)就以这种方式，用 `pair_style nep/kk` 在 GPU 上运行 MD。

## 另见 { #see-also }

- [LAMMPS 计算器](../simulation/potentials/lammps.md)和[运行分子动力学](../simulation/running.md)。
- [原子组与控制项](../simulation/controls.md)和[变形](../simulation/deformation.md)。
- [记录与帧](../simulation/records.md)和 [Steinhardt 参数](../analysis/steinhardt.md)。

下一篇（性质部分）：[铜的缺陷能量](defect-energies.md)。

<!-- translated from f5bcf1a16bde -->

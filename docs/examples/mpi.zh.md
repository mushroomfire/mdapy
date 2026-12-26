# 用 MPI 在多个进程上运行 LAMMPS

LAMMPS 可以用 MPI 在多个进程上运行大体系。每个进程拥有盒子的一部分以及其中的原子。通过 MDAPY 使用 LAMMPS 的脚本也可以这样运行。`mpirun` 在每个进程中启动同一个脚本，所有进程一起执行每个 LAMMPS 调用。[LAMMPS 计算器](../simulation/potentials/lammps.md)和 [`MolecularDynamics`](../simulation/running.md) 都是如此。LAMMPS 把原子分给各进程，每个进程都得到完整的结果。

本页在 LAMMPS 中用多个进程加热一个含孔洞的铜晶体，并求出其中保持 fcc 的比例。一个脚本构建结构并运行，LAMMPS 在运行中写出帧。第二个脚本随后用全部核心分析这些帧。

MDAPY 自带的分子动力学使用 MDAPY 的势函数时，也能在多个进程上运行，见[在多个进程上](../simulation/processes.md)。

## 需要什么 { #what-it-needs }

需要三样东西：

- 用 MPI 编译成共享库的 LAMMPS；
- 它的 Python 模块，安装在运行 MDAPY 的 Python 中；
- 用同一个 MPI 编译的 [mpi4py](https://mpi4py.readthedocs.io)。

```bash
cmake -S lammps/cmake -B build -D BUILD_MPI=yes -D BUILD_SHARED_LIBS=yes -D PKG_MANYBODY=yes
cmake --build build -j 8
cmake --build build --target install-python  # 安装到运行 MDAPY 的 Python 中
pip install mpi4py
```

来自 pip 或 conda 的 LAMMPS 可能在编译时没有使用 MPI。这时每个进程各自运行一个 LAMMPS，每个都包含整个体系。要确认这一点，请查看 `lammps().has_mpi_support`。[LAMMPS 手册](https://docs.lammps.org/Python_install.html)介绍了其他编译方式。

## 构建与运行 { #building-and-running }

将下面的脚本保存为 `void.py`，并把 LAMMPS 的势函数 [`Cu_mishin1.eam.alloy`](https://github.com/lammps/lammps/blob/develop/potentials/Cu_mishin1.eam.alloy) 放在同一文件夹中：

<!-- skip-test -->
```python
from mpi4py import MPI  # 放在最前，使 MPI 在 LAMMPS 之前启动

from mdapy.build import build_crystal
from mdapy.calculators import LAMMPS
from mdapy.simulation import MolecularDynamics

comm = MPI.COMM_WORLD
main = comm.rank == 0  # 主进程，rank 为 0

# 1. 构建：只在主进程上进行；其他进程接收它的体系。
system = None
if main:
    crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(30, 30, 30))
    x, y, z = crystal.box.matrix.sum(axis=0) / 2  # 盒子中心
    void = (
        f"(positions.x - {x})**2 + (positions.y - {y})**2 + (positions.z - {z})**2 < 64"
    )
    system = crystal.filter(f"~({void})")  # 半径 8 Å 的孔洞
    print(f"{len(system)} atoms on {comm.size} processes", flush=True)
system = comm.bcast(system, root=0)

# 2. LAMMPS：在所有进程上一起进行：相同的调用，相同的顺序。
potential = LAMMPS(
    "pair_style eam/alloy\npair_coeff * * Cu_mishin1.eam.alloy Cu", elements=["Cu"]
)
with MolecularDynamics(system, potential, timestep=0.002) as md:
    md.velocities(1800.0, seed=1)
    # LAMMPS 运行中每 1000 步写一帧，不保留任何帧
    md.command(
        "dump frames all custom 1000 void.*.lammpstrj id element x y z\n"
        "dump_modify frames element Cu time yes"
    )
    md.run(5000, ensemble="npt", temperature=900.0, pressure=0.0, thermo=500)
    md.command("undump frames")
    thermo = md.thermo

# 3. 热力学状态：由主进程写出。
if main:
    columns = ["time", "temperature", "potential_energy", "pressure", "volume"]
    thermo.select(columns).write_csv("thermo.csv")
```

脚本分为三部分，它们在不同的地方运行：

1. **主进程构建体系。** 其他进程在 `comm.bcast` 处等待，它把主进程的体系发给它们。`System` 可以像任何其他 Python 对象一样在进程间传递。
2. **每个进程都运行 LAMMPS。** 每个进程都创建计算器和 `MolecularDynamics`，并按相同的顺序做相同的调用，因为它们共同驱动一个跨越所有进程的 LAMMPS。dump 从第 0 步开始，每 1000 步写出一帧及其时间。写每一帧时，主进程每次接收一个进程的原子并写出，因此内存中不保留任何帧。
3. **主进程写出热力学数据。** 每个进程的 `thermo` 都相同，因此只由主进程写出。

用下面的命令在 8 个进程上运行脚本：

```bash
MDAPY_NUM_THREADS=1 mpirun -np 8 python void.py
```

在使用 Slurm 的集群上，由 `srun` 启动进程。请指定集群的 MPI 插件，通常是 PMIx：

```bash
MDAPY_NUM_THREADS=1 srun -n 16 --mpi=pmix python void.py
```

脚本写出帧文件 `void.0.lammpstrj` 到 `void.5000.lammpstrj`（共 21 MB）以及 `thermo.csv`。

## 分析 { #analysing }

将下面的脚本保存为同一文件夹中的 `analyse.py`。用 `python analyse.py` 运行它，即一个进程使用全部核心：

<!-- skip-test -->
```python
from mdapy.identify import CommonNeighborAnalysis
from mdapy.io import read_trajectory
from mdapy.visualization import render

cna = CommonNeighborAnalysis()
with read_trajectory("void.*.lammpstrj") as trajectory:
    for frame in trajectory:  # 内存中每次只有一帧
        fcc = cna.compute(frame).counts()["fcc"] / len(frame)
        print(f"{frame.info['time']:5.1f} ps: {fcc:.1%} fcc")
    last = trajectory[-1]

# 过孔洞的 8 Å 切片，俯视
middle = last.box.origin + last.box.matrix.sum(axis=0) / 2
slab = abs(last["positions.z"] - middle[2]) < 4
render(
    last,
    "void.png",
    atoms=slab,
    color=cna.compute(last),
    legend=True,
    view="top",
    width=800,
    height=800,
)
```

对 16 个进程产生的帧，它输出

```text
  0.0 ps: 99.8% fcc
  2.0 ps: 85.7% fcc
  4.0 ps: 85.9% fcc
  6.0 ps: 86.0% fcc
  8.0 ps: 85.9% fcc
 10.0 ps: 85.7% fcc
```

并画出最后一帧的切片：

![900 K 下铜中过孔洞的切片，按结构着色](images/mpi.png)

*穿过孔洞的切片，孔洞半径为 8 Å，已在 900 K 下运行 10 ps。大多数原子仍是 fcc。其余原子散布在晶体中，由于热振动而被归为“other”。*

LAMMPS 在 dump 中按自己存储原子的顺序写出原子，每个原子带有 `id`。统计结构时，顺序没有影响。[写入文件的帧](../simulation/records.md#frames-in-files)说明如何把 dump 中的原子与体系中的原子对应起来。

## 需要多长时间 { #how-long-it-takes }

下面是 `void.py` 在 Aalto 大学 Triton 集群的一个节点（Intel Xeon Gold 6248，与其他作业共享）上的用时，LAMMPS 为用 Open MPI 4.1.6 编译的 stable_30Sep2026：

| 进程数 | 时间 | 加速倍数 |
|---:|---:|---:|
| 1 | 952 s | |
| 4 | 283 s | 3.4 |
| 16 | 87 s | 10.9 |

`analyse.py` 用 16 个线程需要 5 到 8 s，包括绘制图片。无论用多少进程，fcc 原子的比例都相同。

## 为什么用两个脚本 { #why-two-scripts }

也可以把构建、运行和分析写在一个脚本里，用 `mpirun` 运行，运行结束后在主进程上分析。但原子更多、帧更多或分析更长时，这样会多占内存，并使一些核心闲置：

- **保存在内存中的帧会占满每个进程。** 使用 `save_every` 时，LAMMPS 把所有进程的原子汇集到每个进程，因此每个进程都会把每一个完整的帧保留到脚本结束。每个进程上，每个原子每帧约占 60 字节。一百万个原子的一百帧会在每个进程上占 6 GB，16 个进程共约 100 GB。在 4 个进程上的一次测试中，用 `save_every` 保留 108 000 个原子的 40 帧，每个进程多占 280 MB。用 dump 写出这些帧，多占的内存不到 25 MB，与帧数无关。
- **其他进程会空等。** `mpirun` 启动的所有进程都会保留到脚本结束，但只有 LAMMPS 用到全部进程。在主进程上做分析（例如对每一帧做位错分析）时，其他进程闲置。分析放在单独的脚本中，就可以使用全部核心，或者用 MDAPY 的线程，或者像[多进程筛选合金](high-throughput.md)那样每个进程处理一帧。出于同样的原因，多晶等大结构应在单独的脚本中构建，并写成 LAMMPS 的 data 文件。然后 `void.py` 可以在主进程上用 `mdapy.io.read` 读入。
- **每个进程都持有整个体系。** `comm.bcast` 把体系发给每个进程。然后每个进程把全部原子交给 LAMMPS，LAMMPS 只保留属于该进程那一部分的原子。对于数千万个原子，请改用 LAMMPS 自己的输入脚本运行。它在主进程上分块读取 data 文件，每个进程只保留每块中属于自己的原子。

## 需要注意的几点 { #what-to-keep-in-mind }

- **每一行都在每个进程上运行**，除非它在 `if main` 之下。不加这个条件时，构建和分析会在每个进程上重复一遍，每次都针对整个体系，得到的结果却相同。
- **每个 LAMMPS 调用都必须在每个进程上运行**，所以绝不要把它放在 `if main` 之下。计算器的 `compute`、`MolecularDynamics` 及其 `run` 和 `command`，以及调用它们的一切（例如使用 LAMMPS 计算器的 `minimize`）都是如此。只由一个进程发出的调用会永远等待其他进程。
- **各进程需要相同的输入。** 用 `comm.bcast` 把主进程生成的内容发给其他进程，并为每个随机选择给定种子。
- **只在主进程上写文件和输出信息。** 否则，每个进程会同时写同一个文件。
- **在 `mpirun` 下设置 `MDAPY_NUM_THREADS=1`。** 各进程已经用满全部核心，如果每个进程中还有 MDAPY 的线程，它们会争抢核心。分析有自己的脚本，在那里可以把每个核心都用作线程。
- **轨迹依赖于进程数**，原因是舍入。各进程对力求和的顺序不同，而在分子动力学中，这个微小的差异会增长，单独使用 LAMMPS 时也是如此。温度或 fcc 原子的比例等平均值则一致。
- **`minimize` 获益较少。** 它在 MDAPY 中移动原子，每一步都需要在每个进程上得到全部的力。用 8 个进程计算 108 000 个原子时，它的速度是单个进程的 1.6 倍，而分子动力学是 7.2 倍。对大体系，请使用 LAMMPS 的最小化器，它完全在各进程上运行：`md.command("minimize 0 1e-6 1000 10000")`。
- **小体系用多个进程获益很少**，因为每个进程只有很少的原子。使用 LAMMPS 线程的单个进程同样快，例如使用 Kokkos：`cmdargs=["-k", "on", "t", "8", "-sf", "kk"]`。

## 另见 { #see-also }

- [LAMMPS 计算器](../simulation/potentials/lammps.md)和[在多个进程上](../simulation/processes.md)。
- [运行分子动力学](../simulation/running.md)和[记录与帧](../simulation/records.md)。
- [共近邻分析](../analysis/cna.md)。

下一篇（图像与图表部分）：[穿越晶体的视频](movie.md)。

<!-- translated from d337241a9671 -->

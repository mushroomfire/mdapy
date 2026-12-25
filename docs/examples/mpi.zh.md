# 用 MPI 在多个进程上运行 LAMMPS

LAMMPS 用 MPI 在多个进程上运行大体系：每个进程拥有盒子的一部分及其原子。通过 MDAPY 驱动 LAMMPS 的脚本也能这样运行。`mpirun` 在每个进程中启动同一个脚本，经由 MDAPY 发出的每个 LAMMPS 调用（[LAMMPS 计算器](../simulation/potentials/lammps.md)和 [`MolecularDynamics`](../simulation/running.md)）都在所有进程上一起运行：LAMMPS 把原子分给各进程，结果完整地返回给每个进程。于是一个脚本构建结构并运行它，LAMMPS 在运行中写出帧；第二个脚本事后用全部核心分析它们。

MDAPY 自身的动力学配合 MDAPY 的势函数也能在多个进程上运行：见[在多个进程上](../simulation/processes.md)。本页在 LAMMPS 中用多个进程加热一个含孔洞的铜晶体，并求出其中保持 fcc 的部分。

## 需要什么 { #what-it-needs }

以共享库方式用 MPI 编译的 LAMMPS，其 Python 模块安装在运行 MDAPY 的 Python 中，以及用同一 MPI 编译的 [mpi4py](https://mpi4py.readthedocs.io)：

```bash
cmake -S lammps/cmake -B build -D BUILD_MPI=yes -D BUILD_SHARED_LIBS=yes -D PKG_MANYBODY=yes
cmake --build build -j 8
cmake --build build --target install-python  # 安装到运行 MDAPY 的 Python 中
pip install mpi4py
```

pip 或 conda 提供的 LAMMPS 可能编译时不带 MPI：那样每个进程各自运行一个 LAMMPS，每个都含整个体系。`lammps().has_mpi_support` 可以判断。其他编译方式见 [LAMMPS 手册](https://docs.lammps.org/Python_install.html)。

## 构建与运行 { #building-and-running }

将下面的内容保存为 `void.py`，并把 LAMMPS 的势函数 [`Cu_mishin1.eam.alloy`](https://github.com/lammps/lammps/blob/develop/potentials/Cu_mishin1.eam.alloy) 放在同一文件夹：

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

按运行位置，脚本分为三部分：

1. **构建，在主进程上。**其他进程在 `comm.bcast` 处等待，它把主进程的体系发给它们：`System` 像任何 Python 对象一样在进程间传递。
2. **LAMMPS，在每个进程上。**每个进程都创建计算器和 `MolecularDynamics`，并按相同顺序做相同的调用：每次调用都是让跨越所有进程的同一个 LAMMPS 做一件事。dump 从第 0 步起每 1000 步写一帧并附带时间：主进程逐个取来各进程的原子并写出，内存中不保留任何帧。
3. **热力学状态，来自主进程。**每个进程持有相同的 `thermo`；只由主进程写出。

用下面的命令在 8 个进程上运行：

```bash
MDAPY_NUM_THREADS=1 mpirun -np 8 python void.py
```

在使用 Slurm 的集群上，用 `srun` 启动进程，并指定该集群要求的 MPI 插件，常见的是 PMIx：

```bash
MDAPY_NUM_THREADS=1 srun -n 16 --mpi=pmix python void.py
```

它写出帧文件 `void.0.lammpstrj` 到 `void.5000.lammpstrj`（共 21 MB）以及 `thermo.csv`。

## 分析 { #analysing }

将下面的内容保存为同一文件夹中的 `analyse.py`，用 `python analyse.py` 运行，即一个进程使用全部核心：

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

对 16 个进程产生的帧，它打印

```text
  0.0 ps: 99.8% fcc
  2.0 ps: 85.7% fcc
  4.0 ps: 85.9% fcc
  6.0 ps: 86.0% fcc
  8.0 ps: 85.9% fcc
 10.0 ps: 85.7% fcc
```

并绘出最后一帧的切片：

![900 K 下铜中过孔洞的切片，按结构着色](images/mpi.png)

*半径 8 Å 的孔洞，在 900 K 下 10 ps 之后：大多数原子仍为 fcc，热振动使其余散布在晶体中的原子判为“other”。*

dump 中原子按 LAMMPS 保存它们的顺序排列，每个带有 `id`，统计结构数目时用不到；它们与体系原子的对应关系见[写入文件的帧](../simulation/records.md#frames-in-files)。

## 需要多长时间 { #how-long-it-takes }

在 Aalto 大学 Triton 集群的一个节点上（Intel Xeon Gold 6248，与其他作业共享），使用用 Open MPI 4.1.6 编译的 LAMMPS stable_30Sep2026，运行 `void.py`：

| 进程数 | 时间 | 加速倍数 |
|---:|---:|---:|
| 1 | 952 s | |
| 4 | 283 s | 3.4 |
| 16 | 87 s | 11.0 |

`analyse.py` 用 16 线程，连同出图需 5 到 8 s。fcc 原子的比例在任何进程数下都相同。

## 为什么用两个脚本 { #why-two-scripts }

构建、运行和分析也可以写在一个脚本里用 `mpirun` 运行，运行结束后在主进程上分析。但原子更多、帧更多或分析更长时，这样会耗费内存和核心：

- **保存在内存中的帧会占满每个进程。** `save_every` 的帧会完整地发给每个进程（LAMMPS 把所有进程的原子汇集到每个进程），并保留到脚本结束：每个进程上约为每原子每帧 60 字节。一百帧、一百万原子，每个进程要占 6 GB，16 个进程共 100 GB。在 4 个进程上，`save_every` 保留的 40 帧、108 000 个原子使每个进程多占 280 MB；改由 dump 写出则少于 25 MB，与帧数无关。
- **其他进程会空等。** `mpirun` 启动的每个进程都要占用到脚本结束，而只有 LAMMPS 用到它们全部：在主进程上做分析（例如对每一帧做位错分析）时其余进程闲置。单独成脚本时，分析可以用全部核心作为 MDAPY 的线程，或像[多进程筛选合金](high-throughput.md)那样每个进程处理一帧。大结构（如多晶）同样最好在单独的脚本中构建，写成 LAMMPS 的 data 文件，再由 `void.py` 在主进程上用 `mdapy.io.read` 读入。
- **每个进程都持有整个体系。** `comm.bcast` 把它发给每个进程，MDAPY 从每个进程把全部原子交给 LAMMPS，每个进程只保留自己的那部分。对数千万原子，应让 LAMMPS 用它自己的输入脚本运行：由主进程分块读取 data 文件，各进程保留每块中属于自己的原子。

## 需要注意的几点 { #what-to-keep-in-mind }

- **每一行都在每个进程上运行**，除非它在 `if main` 之下：在那里做构建和分析，会在每个进程上各重复一遍，每个都带整个体系，得到相同结果。
- **每个 LAMMPS 调用都在每个进程上运行**，绝不能放在 `if main` 之下：计算器的 `compute`、`MolecularDynamics` 及其 `run` 和 `command`，以及调用它们的函数，例如使用 LAMMPS 计算器的 `minimize`。只由一个进程发出的调用会一直等待其他进程。
- **各进程需要相同的输入。** 主进程生成的内容用 `comm.bcast` 发给其他进程，每个随机选择都给定种子。
- **文件和消息由主进程输出**；否则每个进程会同时写同一个文件。
- **在 `mpirun` 下设 `MDAPY_NUM_THREADS=1`**：进程本身已占用核心，各进程中的 MDAPY 线程会相互争抢。分析放在单独的脚本中时，用全部核心作为线程。
- **轨迹依赖于进程数**，原因是舍入：各进程按不同顺序对力求和，分子动力学使差异增长，单独运行 LAMMPS 时也是如此。温度或 fcc 原子比例等平均值则一致。
- **`minimize` 获益较少。** 它在 MDAPY 中移动原子，每一步都在每个进程上取得所有力：108 000 个原子在 8 个进程上快 1.6 倍，而分子动力学快 7.2 倍。大体系可以让 LAMMPS 的最小化器独自在各进程上运行：`md.command("minimize 0 1e-6 1000 10000")`。
- **小体系从多进程获益很少**，因为每个进程只有很少的原子。一个进程配 LAMMPS 的线程，例如用 Kokkos 的 `cmdargs=["-k", "on", "t", "8", "-sf", "kk"]`，效果一样好。

## 另见 { #see-also }

- [LAMMPS 计算器](../simulation/potentials/lammps.md)和[在多个进程上](../simulation/processes.md)。
- [运行分子动力学](../simulation/running.md)和[记录与帧](../simulation/records.md)。
- [共近邻分析](../analysis/cna.md)。

下一篇（图像与图表部分）：[穿越晶体的视频](movie.md)。

<!-- translated from b991207a16f1 -->

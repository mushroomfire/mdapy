# 日志、标签与续算

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

[DFT](dft.md) 的每次计算可以把各步写入日志，把所用的每个参数与结果一起保存，并可保存基态供下一次计算作为起点。训练集的标签把这些全部带进文件。

## 每次计算的日志和参数 { #the-log-and-the-parameters-of-each-computation }

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read, write

dft = DFT(300.0, kpoints=(2, 2, 2), sigma=0.2, log="dft.log")
system = read("al4.xyz")
write("labels.xyz", dft.compute(system, ("energy", "forces", "virial")).attach(system))
```

```text
# MDAPY 2.2.0, DFT, 2026-11-25 13:15:35
# engine: MDAPY on NVIDIA RTX A2000 12GB, compute capability 8.6
# machine: 12th Gen Intel(R) Core(TM) i5-12600K, 16 logical CPUs, 16 usable, 31.0 GB of memory
#
# calculation 1: 4 atoms, Al 4; mesh 2 2 2, 6 k-points, 8 operations, 10 bands, grid 24 24 24
# parameters: {"mdapy": "2.2.0", "arguments": {"encut": 300.0, "ecutrho": 1200.0, "kpoints": [2, 2, 2], "kspacing": 0.25, "smearing": "gaussian", "sigma": 0.2, "magmoms": null, "hubbard": {}, "functional": "pbe_pw", "tolerance": 1e-06, "max_iterations": 100, "mixing": 0.7, "magnetic_mixing": 1.0, "kerker": 1.5, "preconditioner": "kerker", "bands": 10, "seed": 0, "restart": false, "symmetry": true, "moment_radius": null, "precision": "double", "kernels": "mdapy"}, "pseudopotentials": {"Al": {"file": "Al_std.upf", "sha256": "b02eaa07c5d98f5eeae1bec4155854a7a94ea3635ca6b42e914f3f7ebd6912fb"}}, "internal": {"offset": [0.0, 0.0, 0.0], "minimum": 0.0, "history": 8, "metric_weight": 20.0, "davidson_iterations": 100, "davidson_basis": 2, "correct_forces": true, "magnetic_kerker": 0.0, "atomic_start": true, "kpoint_threads": 0, "first_tolerance": 0.0, "conditioning": 1000000.0, "output_energies": false, "adaptive_damping": false, "first_held": 0, "hold": 0.27211386245988, "hold_steps": 12}, "environment": {}, "gpu": "NVIDIA RTX A2000 12GB", "processes": 1}
# calculation  step         free_energy     change   residual  magnetization  absolute      fermi  davidson      wall
            1     1       -250.09668526        nan   4.48e-01         0.0000    0.0000     8.0558        39      0.11
            1     2       -250.00546055   9.12e-02   8.03e-02         0.0000    0.0000     8.0607        30      0.16
            1     3       -249.97892058   2.65e-02   8.11e-05         0.0000    0.0000     8.0699        22      0.21
            1     4       -249.97899110  -7.05e-05   4.58e-07         0.0000    0.0000     8.0696        38      0.25
            1     5       -249.97899131  -2.10e-07   2.63e-08         0.0000    0.0000     8.0696        36      0.29
# calculation 1: converged in 5 steps, 0.86 s; energy -249.978991 eV, largest force 0.184590 eV/Å, pressure -4.4583 GPa
```

`log` 接受路径，或 `sys.stdout` 之类的流。一个计算器的第一次计算会重写该文件，之后的计算在其后追加。文件头写明 MDAPY、GPU 和机器。此后每次计算写入：

- 一行给出原子、网格及其不可约 k 点、对称操作数、能带数和 FFT 网格；
- 一行 JSON 形式的参数，当它与上次写入的不同时；
- 自洽场每一步的一行，`precision="mixed"` 中单精度步的起止处有标记，带自旋时标出磁化强度保持为 `magmoms` 的那些步；
- 使用 [`rescue`](scf.md#rescuing-a-field) 时，若自洽场未收敛，写明接下来是第几次尝试、共几次以及改了什么；
- 结尾：步数、秒数、能量、最大力，有维里时还有压强，以及最后输入与输出密度的能量之差；若中途停止，写明停在何处和原因。

不是数据行的行以 `#` 开头，因此 `numpy.loadtxt("dft.log")` 能把所有计算的数据行读成一张表；第一列区分它们。

| 列 | 单位 | 含义 |
|---|---|---|
| `calculation` | | 该计算器的计算序号，即 `last["calculation"]` |
| `step` | | 自洽场步序号，从 1 起 |
| `free_energy` | eV | 该步由输入密度得到的自由能（Harris–Foulkes）；最后一步的值就是标签 |
| `change` | eV | 相对上一步的变化，第一步为 `nan` |
| `residual` | eV | 密度变化的 Hartree 能，即 `tolerance` 限定的量 |
| `magnetization` | Bohr 磁子 | 晶胞磁矩，无自旋时为 0 |
| `absolute` | Bohr 磁子 | 绝对磁化强度在晶胞上的积分，相互抵消的磁矩也计入；无自旋时为 0 |
| `fermi` | eV | 费米能级 |
| `davidson` | | 本征求解器的迭代次数，对各 k 点和自旋求和 |
| `wall` | s | 自洽场开始以来的秒数 |

日志不给计算增加任何本来没有的开销。一步的数值是自洽场本来就为每步保存、已在 CPU 上的数值，因此不需要再从 GPU 传回任何东西。没有日志时不报告任何步。在 MPI 下由第一个进程写；共用一块 GPU 的多个线程应给每个计算器各自的文件。

## 每个标签保存什么 { #what-each-label-keeps }

每次计算在 `last["parameters"]` 中保存所用的每个参数（默认值和 `"auto"` 已解析）：混合参数、`ecutrho`、网格、能带数、对称性、精度和计算内核，即实际运行的值。其结果把它们保存在 `info["dft"]` 中，`attach` 将其放入构型，`write` 写入扩展 XYZ 文件的每个构型。因此无论有无日志，标签都说明它是如何算出来的。带自旋时，结果还在 `info` 中保存 `magnetization` 和 `absolute_magnetization`，使一批标签的磁态可直接从文件比较。MDAPY 的后续版本默认值可能改变，可按记录重新计算某个标签：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read

frame = read("labels.xyz")
record = frame.info["dft"]
again = DFT(pseudopotentials="pseudo-dojo", **record["arguments"])
print(again.compute(frame).energy, frame.info["energy"])
```

| 键 | 含义 |
|---|---|
| `mdapy` | MDAPY 版本 |
| `arguments` | 给出相同计算的 `DFT` 参数：即[`DFT` 的参数](dft.md#parameters)中除 `pseudopotentials`、`gpu`、`comm`、`log` 和 `start` 之外的那些；`kpoints` 是网格本身（即使由 `kspacing` 选定），并附 `smearing` 和 `sigma` |
| `pseudopotentials` | 每种元素的文件名及其 SHA-256：同名的另一个文件是另一个赝势 |
| `internal` | `DFT` 不接受的自洽场设置，如 Pulay 混合的历史步数，按内部名称给出，单位与其他一致为 eV 和 Å |
| `environment` | 设置过的 `MDAPY_DFT_*` 环境变量 |
| `constraint_radii`、`constraint_inner_radii` | 使用 `constrain_moments` 时，每种元素球的外半径和内半径（Å），两者之间球的边缘平滑降到零；磁矩取决于它们 |
| `gpu`、`processes` | GPU，以及 `comm` 的进程数 |
| `commit` | MDAPY 源码（`"mdapy"`）及其 GPU 部分（`"gpu"`）的提交，若有未提交的改动带 `-dirty`，在 git 检出之外构建时为 `"unknown"` |
| `noncollinear_gga` | 非共线自旋且 PBE、PBEsol 或 HSE06 时梯度修正的形式（[非共线自旋](noncollinear.md)）：`"multicollinear"`，附 `|m|/n` 位于 `below` 和 `above` 之间的窗口和方向对数 `pairs`；或带自旋轨道耦合且初始磁矩平行时为 `"axis"`，附 `axis` |

计算结果的 `info["dft"]` 在 `last["parameters"]` 之外还增加：

| 键 | 含义 |
|---|---|
| `iterations` | 自洽场步数 |
| `accuracy` | 最后一步密度变化的 Hartree 能（eV），不超过 `tolerance` |
| `moments` | 带自旋时，说明磁矩含义的字典：`magmoms` 为 `"sphere"` 表示磁矩是半径 `sphere_radius`（Å）的球内磁矩，为 `"constraint"` 表示是约束所用球内的磁矩（使用 `constrain_moments` 或 `hessian` 时）；`sphere_radius` 为该半径 |
| `rescue` | 经过[补救](scf.md#rescuing-a-field)后的补救办法、步数和设置，以及磁矩的结局；此时 `arguments` 是第一次尝试的参数 |
| `energy_less_constraint` | 使用 `constrain_moments` 时，`energy` 是否为结果能量减去 `constraint_energy`：`"penalty"` 时为真，精确约束时为假 |

记录给出相同的计算，而非相同的数字：另一块 GPU 或另一套计算内核的累加顺序不同，结果在容差范围内一致。

## 基态文件 { #the-ground-state-in-a-file }

`save` 写出最后一次计算的基态，`start` 再读入它：第一次计算就从它的密度（以及 PAW 或 DFT+U 投影子的占据数）出发，取代自由原子的值，例如用另一个容差或更多自洽场步数计算同一结构。它的第一步在该势场中精确求解能带，几步即收敛：4 个原子的铝 3 步而非 7 步，PAW 硅 4 步而非 10 步。

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read

system = read("al32.xyz")
dft = DFT(500.0, kspacing=0.2)
dft.compute(system)
dft.save("al32.npz")

tighter = DFT(500.0, kspacing=0.2, tolerance=1e-9, start="al32.npz")
result = tighter.compute(system)  # 只需几步
```

该文件是 NumPy 的 `.npz`，`numpy.load(path)` 不用 pickle 即可读取。文件要么完整写出，要么完全不写，MPI 下由第一个进程写。它包含：

| 数组 | 形状 | 单位 | 含义 |
|---|---|---|---|
| `format`、`version` | | | `"MDAPY DFT ground state"` 和文件版本 1 |
| `parameters` | | | 计算记录（同 `last["parameters"]`），JSON 格式 |
| `elements` | (N,) str | | 原子 |
| `cell`、`positions` | (3, 3)、(N, 3) float64 | Å | 晶胞矢量（按行），以及原样给出的原子 |
| `energy`、`fermi` | float64 | eV | 自由能和费米能级 |
| `forces` | (N, 3) float64 | eV/Å | 力 |
| `density` | (spins, n1, n2, n3) float64 | 电子数/Å³ | 密度 FFT 网格上的值，含缀加电荷；带自旋时先向上后向下 |
| `kpoints`、`weights` | (K, 3)、(K,) float64 | | 以倒格矢分数表示的不可约 k 点及其权重（和为 1） |
| `eigenvalues` | (spins, K, bands) float64 | eV | 能带 |
| `occupations` | (spins, K, bands) float64 | | 每条能带的占据数，0 到 1（Methfessel–Paxton 和 Marzari–Vanderbilt 略超出）；无自旋时一条能带容纳 2 个电子，带自旋时 1 个 |
| `becsum` | (spins, pairs) float64 | | PAW 或 DFT+U 时投影子的占据数 |
| `magnetic_moments` | (N,) float64；非共线 (N, 3) float64 | Bohr 磁子 | 带自旋时，同 `last["magnetic_moments"]` |
| `fermi_levels` | (2,) float64 | eV | 使用 `total_magnetization` 时，自旋向上和向下的费米能级 |

本征值是自洽场最后一步的值，它对含电子的能带求解得精确，对空带求解得粗略，因为空带不进入密度：在一个铝薄层中，前者与求解到底的能带相差在 1e-6 eV 以内，空带相差在 4e-3 eV 以内；硅的最低空带在 3e-4 eV 以内。从文件读出的带隙带有其空带的误差。[电子结构](electronic-structure.md)把每条能带求解到底，但尚不支持约束磁矩。

`spins` 无自旋时为 1，带自旋时为 2；对旋量（[非共线磁性](noncollinear.md)），密度和 `becsum` 有四部分，即电子的以及沿 x、y、z 磁化强度的，能带只有一组。波函数不保存：密度几步就能让计算回到基态。

从文件启动的计算必须具有与之相同的元素（顺序相同）、晶胞和原子位置（在 1e-6 Å 以内，原子按晶胞矢量平移视为相同）、按 SHA-256 相同的赝势和相同的电荷；由于密度在其网格上，还须有相同的截断能、对称性和自旋。`InvalidParameter` 说明哪一项不同。在任何计算之前调用 `save` 抛出 `InvalidParameter`；读入的文件不是基态文件或版本更新时也是如此。

## 能带、态密度和场的文件 { #bands-densities-of-states-and-fields-in-files }

`write_electronic` 把[电子结构](electronic-structure.md)的一个结果写入文件，`read_electronic` 读回，以便在集群上计算、在另一台无需 GPU 的机器上绘图：

<!-- skip-test -->
```python
from mdapy.properties.electronic import (
    electronic_structure,
    read_electronic,
    write_electronic,
)

structure = electronic_structure(system, dft)
write_electronic("bands.npz", structure.band_structure("fcc"))
write_electronic("dos.npz", structure.projected_dos())
write_electronic("potential.npz", structure.electrostatic_potential())

potential = read_electronic("potential.npz")  # 一个 VolumetricField
z, mean = potential.planar_average("z")
```

它们接受 `ElectronicBandStructure`、`UnfoldedBandStructure`、`ElectronicDOS`、`ProjectedDOS` 或 `VolumetricField`。文件是 NumPy 的 `.npz`，`numpy.load` 不用 pickle 即可读取：`format` 为 `"MDAPY electronic structure"`；`version` 为 1；`kind` 为类名；类的每个属性对应一个数组，`labels` 和 `channels` 以 JSON 保存，场的盒子保存为 `cell` 和 `origin`。对其他结果，以及不属于此类、已损坏或版本更新的文件，抛出 `InvalidParameter`。[Cube 文件](fields.md#cube-and-vasp-files)可把场交给其他程序。

## 在分子动力学中 { #in-molecular-dynamics }

DFT 的日志和动力学的日志写入两个文件：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read
from mdapy.simulation import MolecularDynamics

dft = DFT(500.0, kspacing=0.3, restart="second_order", log="dft.log")
with MolecularDynamics(read("al32.xyz"), dft, timestep=0.002, log="md.log") as md:
    md.velocities(300, seed=1)
    md.run(1000, ensemble="nvt", temperature=300, thermo=10)
```

`md.log` 每 10 个动力学步记一行；`dft.log` 记录每个动力学步中自洽场的所有步。两者用同一文件会抛出 `InvalidParameter`。一千步动力学、每步约十个自洽场步，产生约 10 000 行，约 1.5 MB。

<!-- translated from c43831267c13 -->

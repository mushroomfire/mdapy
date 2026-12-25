# 日志、标签与续算

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md)</p>

[DFT](dft.md) 计算会留下三种记录。日志在计算过程中逐步写出每一步的情况。每个结果都带有计算时使用的参数，训练集文件中的每个标签也是如此。你还可以保存基态，供以后的计算作为起点。

## 日志与每次计算的参数 { #the-log-and-the-parameters-of-each-computation }

把 `log` 设为文件名，或设为 `sys.stdout` 这样的输出流：

<!-- skip-test -->
```python
from mdapy.calculators import DFT
from mdapy.io import read, write

dft = DFT(300.0, kpoints=(2, 2, 2), sigma=0.2, log="dft.log")
system = read("al4.xyz")
write("labels.xyz", dft.compute(system, ("energy", "forces", "virial")).attach(system))
```

对四个铝原子，日志如下：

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

同一个计算器的第一次计算会新建日志文件，以后的计算接着往后写。文件开头写明 MDAPY 的版本、GPU 和机器。然后每次计算依次写出：

- 一行概况：原子、网格和不可约 k 点数、对称操作数、能带数和 FFT 网格；
- 一行 JSON 格式的参数，只在与上一次写出的参数不同时才写；
- 自洽计算的每一步各一行。有两类步会标出从哪里开始、到哪里结束：`precision="mixed"` 时的单精度步，以及有自旋时把磁化强度固定为 `magmoms` 的步；
- 设置了 [`rescue`](scf.md#rescuing-a-field) 而计算不收敛时，写一行说明接下来是第几次尝试、总共有几次、改了什么；
- 最后一行：步数、用时（秒）、能量、最大的力、压强（计算了维里时），以及最后一步输入密度与输出密度的能量相差多少。如果计算提前停止，这一行会写明停在哪里、为什么停。

除了每一步的数据行，其他行都以 `#` 开头，所以 `numpy.loadtxt("dft.log")` 可以把所有计算的数据读成一张表，用第一列区分不同的计算。

| 列 | 单位 | 含义 |
|---|---|---|
| `calculation` | | 计算的编号，从该计算器的第一次计算数起，与 `last["calculation"]` 相同 |
| `step` | | 自洽计算的第几步，从 1 开始 |
| `free_energy` | eV | 这一步的自由能，由输入密度计算（Harris–Foulkes）。最后一步的值就是标签的能量 |
| `change` | eV | 自由能相对于上一步的变化；第一步为 `nan` |
| `residual` | eV | 密度变化的 Hartree 能，必须降到 `tolerance` 以下 |
| `magnetization` | Bohr 磁子 | 晶胞的磁矩，不考虑自旋时为 0 |
| `absolute` | Bohr 磁子 | 磁化强度绝对值在晶胞中的积分，相互抵消的磁矩也计算在内；不考虑自旋时为 0 |
| `fermi` | eV | 费米能级 |
| `davidson` | | 本征求解器的迭代次数，对所有 k 点和自旋求和 |
| `wall` | s | 自洽计算开始以来的时间 |

写日志不会拖慢计算，因为写出的数值本来就在 CPU 端。使用 MPI 时只有第一个进程写日志。如果几个线程共用一块 GPU，请给每个计算器单独的日志文件。

## 每个标签保存了什么 { #what-each-label-keeps }

不论是否写日志，标签都会记录自己是怎样算出来的。每次计算后，`last["parameters"]` 包含实际使用的全部参数，默认值和 `"auto"` 都换成了具体的值，例如混合比例、`ecutrho`、网格、能带数、对称性、精度和计算内核。计算结果的 `info["dft"]` 中也有同样的记录。`attach` 把这份记录放进构型，`write` 把它写入扩展 XYZ 文件的每一帧。有自旋时，`info` 还包含 `magnetization` 和 `absolute_magnetization`，这样只看文件就能比较各个标签的磁态。

以后的 MDAPY 版本即使改了默认值，也能根据这份记录重复计算：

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
| `mdapy` | MDAPY 的版本 |
| `arguments` | 能重复这次计算的 `DFT` 参数，包括 [`DFT` 的全部参数](dft.md#parameters)，但不含 `pseudopotentials`、`gpu`、`comm`、`log` 和 `start`。`kpoints` 记录的是网格本身，即使网格由 `kspacing` 确定 |
| `pseudopotentials` | 每种元素的赝势文件名及其 SHA-256，后者用来区分同名但内容不同的文件 |
| `internal` | 不属于 `DFT` 参数的自洽计算设置，以内部名称记录，单位为 eV 和 Å。例如 Pulay 混合使用前面多少步 |
| `environment` | 设置过的环境变量 `MDAPY_DFT_*` |
| `constraint_radii`、`constraint_inner_radii` | 使用 `constrain_moments` 时，每种元素的球的外半径和内半径，单位 Å。球的权重在两者之间平滑地降到零，磁矩的数值与两者都有关 |
| `gpu`、`processes` | GPU 的名称，以及 `comm` 的进程数 |
| `commit` | 构建 MDAPY（`"mdapy"`）及其 GPU 部分（`"gpu"`）时的 git 提交。如果有未提交的改动，后面加 `-dirty`；如果不是在 git 仓库中构建，则为 `"unknown"` |
| `noncollinear_gga` | 使用非共线自旋和 PBE、PBEsol 或 HSE06 时，梯度修正的形式（[非共线自旋](noncollinear.md)）。通常为 `"multicollinear"`，并记录 `|m|/n` 从 `below` 到 `above` 的窗口和方向对的数目 `pairs`；如果考虑自旋轨道耦合且初始磁矩相互平行，则为 `"axis"`，并记录 `axis` |

结果的 `info["dft"]` 比 `last["parameters"]` 多几个键：

| 键 | 含义 |
|---|---|
| `iterations` | 自洽计算的步数 |
| `accuracy` | 最后一步密度变化的 Hartree 能，单位 eV，不超过 `tolerance` |
| `moments` | 有自旋时，一个说明磁矩定义的字典。`magmoms` 为 `"sphere"` 表示磁矩在半径为 `sphere_radius`（Å）的球内积分；为 `"constraint"` 表示在约束所用的球内积分，使用 `constrain_moments` 或 `hessian` 时就是这样 |
| `rescue` | 经过[补救](scf.md#rescuing-a-field)后，记录所用的补救办法、步数和设置，以及磁矩的变化。这时 `arguments` 是第一次尝试的参数 |
| `energy_less_constraint` | 使用 `constrain_moments` 时，`energy` 是否已减去 `constraint_energy`：用 `"penalty"` 时为真，用精确约束时为假 |

按这份记录可以重复计算，但不能保证每一位数字都相同。换一种 GPU 或计算内核，求和的顺序就不同，因此结果只在收敛精度以内一致。

## 保存基态的文件 { #the-ground-state-in-a-file }

有时需要对同一个结构用更小的收敛容差或更多步数再算一次。`save` 把上一次计算的基态写入文件，参数 `start` 再把它读回来。新计算器的第一次计算就从这个密度出发，使用 PAW 或 DFT+U 时还用到投影子的占据数，而不是从自由原子开始。这样几步就能收敛：4 个铝原子只需 3 步，而不是 7 步；PAW 的硅只需 4 步，而不是 10 步。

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

文件采用 NumPy 的 `.npz` 格式，`numpy.load(path)` 不需要 pickle 就能读取。文件要么完整写出，要么完全不写；使用 MPI 时由第一个进程写。文件包含：

| 数组 | 形状 | 单位 | 含义 |
|---|---|---|---|
| `format`、`version` | | | `"MDAPY DFT ground state"` 和文件版本 1 |
| `parameters` | | | 计算的记录，即 `last["parameters"]`，JSON 格式 |
| `elements` | (N,) str | | 每个原子的元素 |
| `cell`、`positions` | (3, 3)、(N, 3) float64 | Å | 晶胞矢量（每行一个），以及你给出的原子坐标 |
| `energy`、`fermi` | float64 | eV | 自由能和费米能级 |
| `forces` | (N, 3) float64 | eV/Å | 力 |
| `density` | (spins, n1, n2, n3) float64 | 电子/Å³ | FFT 网格上的密度，包含缀加电荷；有自旋时先自旋向上，后自旋向下 |
| `kpoints`、`weights` | (K, 3)、(K,) float64 | | 不可约 k 点（以倒格矢的分数表示）及其权重，权重之和为 1 |
| `eigenvalues` | (spins, K, bands) float64 | eV | 能带 |
| `occupations` | (spins, K, bands) float64 | | 每条能带的占据数，从 0 到 1，使用 Methfessel–Paxton 或 Marzari–Vanderbilt 展宽时可能略微超出。占满的能带不考虑自旋时容纳 2 个电子，考虑自旋时容纳 1 个 |
| `becsum` | (spins, pairs) float64 | | 使用 PAW 或 DFT+U 时，投影子的占据数 |
| `magnetic_moments` | (N,) float64；非共线时 (N, 3) float64 | Bohr 磁子 | 有自旋时，与 `last["magnetic_moments"]` 相同 |
| `fermi_levels` | (2,) float64 | eV | 使用 `total_magnetization` 时，自旋向上和向下的费米能级 |

`spins` 在不考虑自旋时为 1，共线自旋时为 2。对[非共线磁性](noncollinear.md)，能带只有一组，而密度和 `becsum` 有四组：电子数，以及磁化强度的 x、y、z 分量。文件中没有波函数，因为只靠密度，几步就能回到基态。

如果要从这个文件读取带隙，请特别小心。文件中的本征值来自自洽计算的最后一步，这一步对空带的求解比较粗略，因为空带不影响密度。以一片铝为例，有电子占据的能带与完全收敛的结果相差不超过 1e-6 eV，空带则相差到 4e-3 eV。硅的最低空带相差不超过 3e-4 eV。[电子结构](electronic-structure.md)计算会使每条能带都收敛，但目前还不支持约束磁矩。

文件只能用作同一体系、同样设置的计算的起点。以下各项必须一致：

- 元素及其顺序，以及电荷；
- 晶胞和原子坐标，容差为 1e-6 Å，原子可以平移整数个晶胞矢量；
- 赝势，按 SHA-256 判断；
- 截断能、对称性和自旋，因为密度存储在由它们决定的网格上。

如果不一致，就会抛出 `InvalidParameter`，并说明哪里不同。如果在任何计算之前调用 `save`，或者文件不是基态文件、来自更新的版本，也会抛出这个错误。

## 把能带、态密度和标量场存入文件 { #bands-densities-of-states-and-fields-in-files }

你可以在集群上计算[电子结构](electronic-structure.md)，再在另一台机器上画图，画图不需要 GPU。`write_electronic` 把一个结果写入文件，`read_electronic` 把它读回来：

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

这两个函数支持 `ElectronicBandStructure`、`UnfoldedBandStructure`、`ElectronicDOS`、`ProjectedDOS` 和 `VolumetricField`。文件同样是 `.npz` 格式，`numpy.load` 不需要 pickle 就能读取。文件包含 `format`（`"MDAPY electronic structure"`）、`version`（1）、`kind`（类的名称），以及与类的每个属性对应的数组。`labels` 和 `channels` 以 JSON 存储，标量场的盒子存为 `cell` 和 `origin`。如果结果不属于这些类，或者文件不是这种文件、已损坏或来自更新的版本，就会抛出 `InvalidParameter`。要在其他程序中使用标量场，请写成 [cube 文件](fields.md#cube-and-vasp-files)。

## 用于分子动力学 { #in-molecular-dynamics }

用 DFT 做分子动力学（MD）时，DFT 和 MD 各写各的日志：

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

MD 每 10 步在 `md.log` 中写一行，而每次自洽计算的每一步都在 `dft.log` 中写一行。如果 1000 个时间步每步大约需要十步自洽迭代，总共就有约 10 000 行，约 1.5 MB。两个日志必须是不同的文件，否则会抛出 `InvalidParameter`。

<!-- translated from fdd6b408390e -->

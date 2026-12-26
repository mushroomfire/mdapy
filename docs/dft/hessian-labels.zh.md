# Hessian 标签 { #hessian-labels }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#hessian-labels)</p>

训练集的一个构型通常包含一个能量，以及每个原子的三个力分量。`DFT(hessian=True)` 再加上 Hessian，即能量对原子位置的二阶导数。N 个原子有 9N² 个数，它们说明任何一个原子移动时，每个力怎样变化。用它们训练，势函数就能学到能量的曲率，而声子和弹性常数正是由曲率决定的。对共线自旋的磁体，标签还说明原子移动时每个原子的磁矩怎样变化。

这些导数用[微扰理论](dfpt.md)计算，只需要一次自洽计算。下面的例子取一个有应变、原子有位移的铁晶胞，为它计算标签，写入文件，再读回来：

<!-- skip-test -->
```python
import numpy as np

from mdapy import io
from mdapy.build import build_crystal
from mdapy.calculators import DFT
from mdapy.mlip import perturb

frame = perturb(
    build_crystal("bcc", 2.87, elements="Fe"), 1, displacement=0.1, strain=0.02, seed=1
)[0]
dft = DFT(1200.0, magmoms={"Fe": 2.5}, moment_radius=0.8, hessian=True)
labelled = dft.compute(frame, ("energy", "forces", "virial")).attach(frame)
io.write("iron.xyz", labelled)

read = io.read("iron.xyz")
hessian = np.reshape(read.info["hessian"], (6, 6))  # eV/Å²：1x 1y 1z 2x 2y 2z
response = read.info["moment_response"]  # Bohr 磁子每 Å，每个原子一行
read.info["dft"]["hessian"]  # 标签是怎样算出来的
```

原子不必处于平衡位置，导数就在构型现有的位置处计算。

**计算量。** 计算器让每个原子沿 x、y、z 各位移一次，所以要求解 3N 个响应，每个响应都涉及所有能带和 k 点。因此这种标签适合十个原子左右的晶胞。以下是在一块 Tesla V100 上的耗时：

- 上面的例子有两个原子，9 × 9 × 9 的 k 点，耗时十分钟。
- 硅的 `encut` 为 435 eV，k 点为 2 × 2 × 2，8 个原子耗时 14 s，16 个原子耗时 131 s。单独的自洽计算只需要 1 到 2 s。

计算还要占用主机内存，16 个原子为 2.7 GB，32 个原子为 5.8 GB。

**热电子。** 当 `electron_temperature` 达到 k<sub>B</sub>T = 3 eV 或更高时，能量包含[能带以上的电子](hot-electrons.md#electrons-above-the-bands)的自由电子气，但力和 `hessian` 不包含。因此，对很热的构型，标签有多精确，取决于能带有多精确。我们取 40 000 K 的两个铝原子，把标签与原子移动后的力作了比较：使用默认的 `bands` 时偏差为 0.004 %，使用 60 条能带时小于 0.001 %。

## 参数 { #parameters }

| 名称 | `hessian=True` 时的含义 |
|---|---|
| `tolerance` | 不决定密度收敛到什么程度。自洽迭代一直进行到密度的变化小于 1e-12 eV，因为密度的误差会以一阶影响二阶导数 |
| `moment_radius` | 设置了 `magmoms` 时必须给出：测量磁矩的球的外半径，单位 Å。球的边缘是平滑的，从半径的 1/1.2 处开始，与 [`constrain_moments`](constraints.md) 相同。球之间不能接触。整个训练集要用同一个半径 |

其他参数与[计算器](dft.md#parameters)的相同。

## 结果 { #results }

标签保存在 `last` 和结果的 `info` 中。扩展 XYZ 文件和 MDAPY 文件保留它们的每一位数字：

| `info` 中的条目 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `hessian` | (9N²,) float64 | eV/Å² | 矩阵 ∂²E/∂u<sub>Ia</sub>∂u<sub>Jb</sub>，逐行排列，行和列的顺序为 1x, 1y, 1z, 2x, …。矩阵是对称的。在 `last` 中，它的形状为 (3N, 3N) |
| `hessian_projected` | bool | | `True`：已经去掉所有原子整体平移带来的部分（[见下文](#shifts-of-all-atoms)） |
| `moment_response` | (N, 3N) float64 | Bohr 磁子/Å | 设置了 `magmoms` 时：∂M<sub>I</sub>/∂u<sub>Jb</sub>，即原子 J 沿 b 移动时原子 I 的磁矩的变化 |
| `dft` → `hessian` | dict | | 标签是怎样得到的 |

有自旋时，`magmoms` 列是同样这些平滑球内的磁矩，`moment_response` 就是这些磁矩的变化。`mforces` 列为零，因为磁矩是自由的。字典 `info["dft"]["hessian"]` 包含：

| 键 | 单位 | 含义 |
|---|---|---|
| `method` | | `"perturbation theory"` |
| `unit`, `order` | | `"eV/Å²"` 和 `"1x 1y 1z 2x 2y 2z ..."`：`hessian` 的单位，以及它的行和列的顺序 |
| `moments` | | 设置了 `magmoms` 时：`"relaxed"`，因为磁矩跟随原子变化（[见下文](#relaxed-moments)） |
| `moment_response_of` | | 设置了 `magmoms` 时：`"magmoms"`，即 `moment_response` 描述的是哪一列的变化。不是 `sphere_moment`，它的球边缘是锐利的 |
| `kpoints` | | k 点网格 |
| `irreducible_displacements` | | 求解了多少个位移的响应，`DFT(hessian=True)` 时为 3N |
| `asr_residual` | eV/Å² | 所有原子一起平移时，力的变化有多大，它本应为零。取 Φ(Ia, Jb) 对所有原子 J 的和，这个值是和的绝对值在所有原子 I 和方向 a、b 中的最大值。这里 Φ 是由响应直接得到的矩阵，还没有投影和对称化，Ia 是求解了响应的位移 |
| `sym_error` | eV/Å² | Φ 与它的转置之差的最大绝对值 |
| `density_crossing` | eV/Å² | 响应中有多少来自某种自旋的密度过零的点。超过 0.05 时计算器发出警告（[分子和表面](dfpt.md#molecules-and-surfaces)） |
| `moment_mean_residual` | Bohr 磁子/Å | 设置了 `magmoms` 时：∂M<sub>I</sub>/∂u<sub>Jb</sub> 对 J 取平均，这个值是平均值的绝对值在所有 I 和 b 中的最大值。这个平均值已经减去 |
| `largest_moment_response` | Bohr 磁子/Å | 设置了 `magmoms` 时：`moment_response` 各元素绝对值的最大值 |
| `radius`, `inner_radius` | Å | 设置了 `magmoms` 时：球的外半径和内半径 |

## 弛豫的磁矩 { #relaxed-moments }

磁体的磁矩是自由的。原子移动时，磁矩也随之变化，取能量最低的值。`moment_response` 就是这种变化 dM<sub>I</sub>/du<sub>Jb</sub>，单位为 Bohr 磁子/Å。`hessian` 包含的是磁矩这样弛豫时的二阶导数，而不是磁矩固定时的二阶导数。

只以位置为变量的势函数，可以直接与 `hessian` 比较。如果势函数还以磁矩为变量，就要先消去磁矩。设能量为 E(u, M)，由条件 ∂E/∂M = 0 得到

$$
\Phi = E_{uu} - E_{uM}\,E_{MM}^{-1}\,E_{Mu}, \qquad
\frac{\mathrm dM}{\mathrm du} = -E_{MM}^{-1}\,E_{Mu}.
$$

也可以不求逆矩阵：计算势函数在 $(u \pm h v,\ M \pm h M' v)$ 处的力，其中 $M' = \mathrm dM/\mathrm du$ 取自标签，它们的中心差分就是 $-\Phi v$。

## 周期复制的晶体 { #a-crystal-repeated }

如果完美晶体的晶胞只有一两个原子，它的标签包含的声子信息很少，只涉及所有晶胞运动完全相同的那些声子。[`ElectronicStructure`](electronic-structure.md) 的 `hessian(supercell)` 可以给出更大晶胞的标签。它与 [`phonons`](dfpt.md) 一样，只计算小晶胞在若干波矢处的响应（这些波矢与大晶胞相容），并利用晶体的对称性，不需要计算超胞的自洽场：

<!-- skip-test -->
```python
from mdapy.properties.electronic import electronic_structure

iron = build_crystal("bcc", 2.83, elements="Fe")
dft = DFT(1200.0, kpoints=(16, 16, 16), magmoms={"Fe": 2.5}, moment_radius=0.8)
frame = electronic_structure(iron, dft).hessian(2)  # 2 × 2 × 2 个晶胞，16 个原子
io.write("iron-16.xyz", frame)
```

结果是一个 `System`，即按 [`replicate`](../structures/build/transform.md) 的方式重复的晶胞，带有 DFT 结果的各列和 `info`：`energy`、`virial` 和 `magnetization` 是超胞的值，`hessian`、`hessian_projected` 和 `moment_response` 的含义、单位、顺序和投影都与 `DFT(hessian=True)` 的一致。

两种方法用哪一种，取决于构型：

| 构型 | 使用 |
|---|---|
| 晶体重复而成，可以有应变，晶胞内的原子也可以偏离格点 | `hessian(supercell)` |
| 其他任何构型，例如各原子各自位移的构型、缺陷、液体或分子 | `DFT(hessian=True)` |

`supercell` 为一个或三个重复数。自洽计算的网格 `kpoints` 沿每个矢量都必须是 `supercell` 的整数倍：晶胞用 16 × 16 × 16 的网格，相当于它的 2 × 2 × 2 超胞用 8 × 8 × 8 的网格。`info["dft"]["arguments"]` 中的设置是这个构型的设置：超胞的这一网格、所有晶胞合计的 `bands`，以及 `magmoms`，如果它是逐个原子给出的，就按超胞的原子重复。

`info["dft"]["hessian"]` 说明标签是怎样得到的。其中 `method` 以 "unfolded from the wave vectors of the cell" 结尾。`cell` 描述实际计算的小晶胞，包含 `atoms`、`repeats`、`kpoints`、`bands` 和 `magmoms`。`irreducible_displacements` 是在所有波矢处求解的位移总数。

这个标签严格具有晶体的对称性。密度网格会略微破坏对称性，与[下文](#shifts-of-all-atoms)所说的整体平移一样。对同一个超胞，`DFT(hessian=True)` 不使用对称性，会保留这一部分。对两个有应变的铁晶胞，使用 pslibrary 的 PAW 数据集，`encut` 为 544 eV，`ecutrho` 为它的八倍，两个标签最多相差 0.2 eV/Å²。把 `DFT(hessian=True)` 的标签对晶体的反演取平均后，两者最多相差 2 × 10⁻⁵ eV/Å²。

## 所有原子的整体平移 { #shifts-of-all-atoms }

晶体的所有原子一起移动时，能量不变，力场总是满足这一点。但在 DFT 计算中，密度存放在网格上，原子相对格点移动时，能量会有微小的变化。因此计算器从力中减去对所有原子的平均值。`hessian` 是这样得到的力的导数，对应的移动保持平均位置不变，

$$
\Phi' = P\,\Phi\,P, \qquad P_{Ia,Jb} = \delta_{ab}\left(\delta_{IJ} - \frac{1}{N}\right),
$$

并作了对称化。它的行和列之和都为零，只有舍入误差，`moment_response` 各行之和也是这样。

下表用两个偏离格点的铁原子，说明预测原子移动后的力时，Φ' 比 Φ 好多少。表中是均方根误差，对应的移动保持平均位置不变，均方根大小为 1 Å。最后一列是导数本身的大小：

| 铁的赝势 | Φ (eV/Å²) | Φ' (eV/Å²) | 导数本身 (eV/Å²) |
|---|---|---|---|
| pslibrary 1.0.0，PAW | 0.38 到 0.46 | 0.004 到 0.005 | 9 到 12 |
| PseudoDojo，模守恒 | 0.11 到 0.13 | 0.001 | 9 到 11 |
| GBRV 1.5，超软 | 0.006 | 0.0002 | 12 到 15 |

`asr_residual` 说明网格带来的部分原来有多大。它与赝势和网格有关，下面是同样两个原子用 PBE 的结果：

| 铁的赝势 | `encut` (eV) | `ecutrho` / `encut` | `asr_residual` (eV/Å²) |
|---|---|---|---|
| pslibrary 1.0.0，PAW | 544 | 8, 12, 20 | 1.01, 0.52, 0.19 |
| PseudoDojo，模守恒 | 544 | 4, 6, 8 | 0.19, 0.03, 0.004 |
| GBRV 1.5，超软 | 680 | 8, 12, 16 | 0.03, 0.05, 0.04 |

原因是密度变化太陡，网格不足以描述它。影响最大的是交换关联的梯度修正：对 GBRV 的铁，LDA 的 `asr_residual` 至多是 PBE 的 1/13。

`asr_residual` 超过 0.5 eV/Å² 时，计算器发出警告。提高 `ecutrho` 可以减小它，对 PAW 数据集减小得慢，对模守恒文件减小得快。对 GBRV 的文件没有效果，不过它的残差本来就很小。如果这个残差对你很重要，先试更高的 `ecutrho`，再试模守恒赝势。

**投影后还剩下什么。** 投影只去掉所有原子的整体平移。原子之间相对移动时，网格仍会改变能量的曲率。力和 `hessian` 含有同样的误差，所以彼此一致，但两者都与更密网格的结果不同。下表用两个偏离格点的原子和 pslibrary 的 PAW 数据集说明这一点，列出 `hessian` 与 `ecutrho` / `encut` 为 28 时的差别，先是各元素的均方根，再是最大值：

| `ecutrho` / `encut` | 铁，`encut` 544 eV (eV/Å²) | NiAl，`encut` 680 eV (eV/Å²) |
|---|---|---|
| 8 | 0.12, 0.27 | 0.19, 0.35 |
| 12 | 0.06, 0.12 | 0.08, 0.17 |
| 16 | 0.04, 0.12 | 0.04, 0.09 |
| 20 | 0.02, 0.05 | 0.01, 0.03 |

矩阵元素本身的均方根为 2.3 eV/Å²（铁）和 3.5 eV/Å²（NiAl）。因此，对这些数据集，默认的 `ecutrho`（`encut` 的八倍）太低，得不到精确的标签。可以按 `asr_residual` 选取 `ecutrho`：在这里，它为 0.1 到 0.2 eV/Å² 时，剩余误差为 0.01 到 0.02 eV/Å²。

## 错误 { #errors }

计算器在自洽计算开始之前抛出 `InvalidParameter`，情况如下：

- 使用了响应计算不支持的设置，错误信息会指出是哪一个：旋量（非共线的 `magmoms`、`spin_orbit`、`spin_spiral`）、r2SCAN、HSE06 和依赖电子温度的泛函、DFT+U（`hubbard`）、`constrain_moments`、`relax_moments`、`total_magnetization`、`excitation`、`charge`、`dipole_correction`，以及含多个进程的 `comm`；
- 设置了 `magmoms` 却没有给出 `moment_radius`，或者球相互接触或重叠。

`hessian(supercell)` 在以下情况抛出 `InvalidParameter`：

- 使用了上述设置，或者球有上述问题；
- `supercell` 不是正整数，或者 k 点网格不是它的整数倍；
- 盒子不是在每个方向上都是周期性的。

自洽迭代或响应不收敛时，两者都抛出 `CalculationFailed`。设置 [`rescue=True`](scf.md#rescuing-a-field) 后，计算器会先尝试其他设置，但不使用补救方法 `"moments"`：固定磁矩的计算不会严格停在基态，而二阶导数需要基态。

<!-- translated from 657914816a73 -->

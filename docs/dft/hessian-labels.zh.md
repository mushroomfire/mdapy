# Hessian 标签 { #hessian-labels }

<p class="runs-on" markdown>**运行环境** [GPU](../getting-started/installation.md#on-a-gpu) · [验证方法](verification.md#hessian-labels)</p>

训练集的一个构型给出一个能量和每个原子的三个力分量。`DFT(hessian=True)` 再加上能量对原子位置的二阶导数，即所有力的斜率，N 个原子共 9N² 个数，由同一自洽场经[微扰理论](dfpt.md)的响应得到。在共线自旋的磁体中，它还给出原子移动时每个原子磁矩如何变化。用它们训练的势函数能学到声子和弹性常数所来自的曲率。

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

构型无需处于平衡：导数是在它现有位置处的值。每个原子都沿 x、y、z 位移，因此开销随 3N 次响应计算增长，每次都遍历自洽场的能带和波矢；这类标签适用于十个原子左右的晶胞。在一块 Tesla V100 上，例子（两个原子、9 × 9 × 9 个波矢）耗时十分钟；435 eV、2 × 2 × 2 的硅，8 个原子耗时 14 s，16 个原子 131 s，而单独的自洽场只需 1 到 2 s。主机也需要内存：16 个原子为 2.7 GB，32 个原子为 5.8 GB。

当 `electron_temperature` 从 k<sub>B</sub>T = 3 eV 起时，能量包含[能带之上的电子](hot-electrons.md#electrons-above-the-bands)的自由气体，而力和 `hessian` 不包含。很热构型的标签只能与其能带一样精确：对照移动后构型的力，40 000 K 下两个铝原子的标签，取默认 `bands` 时偏差 0.004 %，取 60 时小于 0.001 %。

## 参数 { #parameters }

| 名称 | `hessian=True` 时的含义 |
|---|---|
| `tolerance` | 不用于密度：自洽场继续迭代，直到密度变化小于 1e-12 eV，因为密度误差以一阶进入二阶导数 |
| `moment_radius` | 有 `magmoms` 时必须给出：磁矩球的外半径，单位 Å。球的边缘是平滑的，从半径的 1/1.2 处起，与 [`constrain_moments`](constraints.md) 相同。球之间不能相交。整个训练集应使用同一个半径 |

其他参数与[计算器](dft.md#parameters)的相同。

## 结果 { #results }

`last` 和结果的 `info` 保存这些标签，扩展 XYZ 和 MDAPY 文件把它们保留到最后一位：

| `info` 条目 | 类型 | 单位 | 含义 |
|---|---|---|---|
| `hessian` | (9N²,) float64 | eV/Å² | 矩阵 ∂²E/∂u<sub>Ia</sub>∂u<sub>Jb</sub> 逐行排列，行和列的顺序为 1x, 1y, 1z, 2x, …；对称。在 `last` 中为 (3N, 3N) |
| `hessian_projected` | bool | | `True`：已扣除所有原子整体平移的部分（[见下文](#shifts-of-all-atoms)） |
| `moment_response` | (N, 3N) float64 | Bohr 磁子/Å | 有 `magmoms` 时：∂M<sub>I</sub>/∂u<sub>Jb</sub>，即原子 I 磁矩的变化 |
| `dft` → `hessian` | dict | | 标签的计算方式 |

有自旋时，`magmoms` 列给出的是这些平滑球内的磁矩，`moment_response` 即其变化，`mforces` 为零：磁矩是自由的。字典 `info["dft"]["hessian"]` 包含

| 键 | 单位 | 含义 |
|---|---|---|
| `method` | | `"perturbation theory"` |
| `unit`, `order` | | `"eV/Å²"` 和 `"1x 1y 1z 2x 2y 2z ..."`：`hessian` 的单位，以及其行和列的顺序 |
| `moments` | | 有 `magmoms` 时：`"relaxed"`，磁矩跟随原子（[见下文](#relaxed-moments)） |
| `moment_response_of` | | 有 `magmoms` 时：`"magmoms"`，即 `moment_response` 所描述变化的磁矩列；不是 `sphere_moment`，后者的球边缘是锐利的 |
| `kpoints` | | 电子波矢网格 |
| `irreducible_displacements` | | 实际求解了响应的位移数，`DFT(hessian=True)` 时为 3N |
| `asr_residual` | eV/Å² | Φ(Ia, Jb) 对全部原子 J 求和所得值的绝对值，对原子 I 和方向 a、b 取最大；其中 Φ 是响应直接给出的矩阵：投影之前、对称化之前。Ia 是求解了响应的那个位移 |
| `sym_error` | eV/Å² | Φ 与其转置之差的最大绝对值 |
| `density_crossing` | eV/Å² | 响应中有多少来自某一自旋密度过零的点；超过 0.05 时计算器发出警告（[分子与表面](dfpt.md#molecules-and-surfaces)） |
| `moment_mean_residual` | Bohr 磁子/Å | 有 `magmoms` 时：∂M<sub>I</sub>/∂u<sub>Jb</sub> 对 J 的平均值的绝对值，对 I 和 b 取最大；该平均值已被扣除 |
| `largest_moment_response` | Bohr 磁子/Å | 有 `magmoms` 时：`moment_response` 元素的最大绝对值 |
| `radius`, `inner_radius` | Å | 有 `magmoms` 时：球的外半径和内半径 |

## 弛豫的磁矩 { #relaxed-moments }

磁体的磁矩是自由的：原子移动时，它们随之变化到能量最低处。`moment_response` 就是这一变化 dM<sub>I</sub>/du<sub>Jb</sub>（Bohr 磁子/Å），`hessian` 给出磁矩弛豫时（而非磁矩固定时）的二阶导数。只以位置为变量的势函数可直接与之比较。以磁矩为变量的势函数必须先消去磁矩才能比较：对能量 E(u, M)，利用条件 ∂E/∂M = 0，有

$$
\Phi = E_{uu} - E_{uM}\,E_{MM}^{-1}\,E_{Mu}, \qquad
\frac{\mathrm dM}{\mathrm du} = -E_{MM}^{-1}\,E_{Mu}.
$$

不求逆矩阵也可由它在 $(u \pm h v,\ M \pm h M' v)$ 处的力得到同样结果，其中 $M' = \mathrm dM/\mathrm du$ 取自标签：两处力的中心差分为 $-\Phi v$。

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

| 构型 | 使用 |
|---|---|
| 晶体重复而成：完美的、有应变的，或晶胞内原子偏离格点的 | `hessian(supercell)` |
| 其他任何构型：各原子各自位移的、缺陷、液体、分子 | `DFT(hessian=True)` |

`supercell` 为一个或三个重复数。自洽场的网格 `kpoints` 沿每个矢量都必须是 `supercell` 的整数倍：晶胞用 16 × 16 × 16 的网格，相当于它的 2 × 2 × 2 超胞用 8 × 8 × 8 的网格。`info["dft"]["arguments"]` 中的设置是该构型的设置：超胞的这一网格、其全部晶胞的 `bands`，以及 `magmoms`（若是逐个原子给出的，则按超胞的原子重复）。`info["dft"]["hessian"]` 说明标签是怎样得到的：其 `method` 以 "unfolded from the wave vectors of the cell" 结尾，`cell` 记录实际计算的对象，含 `atoms`、`repeats`、`kpoints`、`bands` 和 `magmoms`，`irreducible_displacements` 是所有波矢处求解的位移总数。

该标签严格具有晶体的对称性。密度网格会略微破坏对称性，正如[下文](#shifts-of-all-atoms)所述的整体平移那样；对同一超胞，`DFT(hessian=True)` 不使用对称性，会保留这一部分：对两个有应变的铁晶胞、用 pslibrary 的 PAW 数据集，`encut` 为 544 eV、`ecutrho` 为其八倍时，两个标签最多相差 0.2 eV/Å²；把 `DFT(hessian=True)` 的标签对晶体的反演取平均后，最多只差 2 × 10⁻⁵ eV/Å²。

## 所有原子的整体平移 { #shifts-of-all-atoms }

晶体整体移动时能量不变，力场里也只能如此。然而 DFT 的密度处在网格上，原子相对格点移动时能量会略有变化。因此计算器从力中扣除其对原子的平均值，`hessian` 是这些力对保持平均位置不变的移动的导数：

$$
\Phi' = P\,\Phi\,P, \qquad P_{Ia,Jb} = \delta_{ab}\left(\delta_{IJ} - \frac{1}{N}\right),
$$

并使之对称。其行和列在舍入误差内求和为零，`moment_response` 的行也一样。对两个偏离格点的铁原子，在保持平均位置、均方根为 1 Å 的移动下，移动后构型的力的预测均方根误差为

| 铁的赝势 | Φ (eV/Å²) | Φ' (eV/Å²) | 导数本身 (eV/Å²) |
|---|---|---|---|
| pslibrary 1.0.0，PAW | 0.38 到 0.46 | 0.004 到 0.005 | 9 到 12 |
| PseudoDojo，模守恒 | 0.11 到 0.13 | 0.001 | 9 到 11 |
| GBRV 1.5，超软 | 0.006 | 0.0002 | 12 到 15 |

`asr_residual` 说明来自网格的部分有多大。它取决于赝势及其网格，这里是同样两个原子用 PBE 的结果：

| 铁的赝势 | `encut` (eV) | `ecutrho` / `encut` | `asr_residual` (eV/Å²) |
|---|---|---|---|
| pslibrary 1.0.0，PAW | 544 | 8, 12, 20 | 1.01, 0.52, 0.19 |
| PseudoDojo，模守恒 | 544 | 4, 6, 8 | 0.19, 0.03, 0.004 |
| GBRV 1.5，超软 | 680 | 8, 12, 16 | 0.03, 0.05, 0.04 |

其原因是密度对网格过硬，主要在交换关联的梯度修正中：用 GBRV 的铁时，它在 LDA 下至多为 PBE 下的 1/13。超过 0.5 eV/Å² 时计算器发出警告。提高 `ecutrho` 能使 PAW 数据集（下降缓慢）和模守恒文件的该值降低，但对 GBRV 的则不然，它本来就小；如果这很重要，先尝试提高 `ecutrho`，其次换用模守恒赝势。

投影只去掉整体平移。原子之间的相对移动仍保留网格赋予它们的曲率，力和 `hessian` 中都是如此：两者彼此一致，且都与密网格的结果有偏差。对 pslibrary 的 PAW 数据集、两个偏离格点的原子，`hessian` 减去 `ecutrho` / `encut` = 28 时的值，对各矩阵元取均方根和最大值：

| `ecutrho` / `encut` | 铁，`encut` 544 eV (eV/Å²) | NiAl，`encut` 680 eV (eV/Å²) |
|---|---|---|
| 8 | 0.12, 0.27 | 0.19, 0.35 |
| 12 | 0.06, 0.12 | 0.08, 0.17 |
| 16 | 0.04, 0.12 | 0.04, 0.09 |
| 20 | 0.02, 0.05 | 0.01, 0.03 |

矩阵元本身的均方根为 2.3 和 3.5 eV/Å²。因此，对这些数据集，默认的 `ecutrho`（`encut` 的八倍）对精确标签来说太低。应按 `asr_residual` 选取：这里当它为 0.1 到 0.2 eV/Å² 时，剩余误差为 0.01 到 0.02。

## 错误 { #errors }

- 对响应计算不支持的情况，在自洽场之前指名抛出 `InvalidParameter`：旋量（非共线的 `magmoms`、`spin_orbit`、`spin_spiral`）、r2SCAN、HSE06 和电子温度泛函、DFT+U（`hubbard`）、`constrain_moments`、`relax_moments`、`total_magnetization`、`excitation`、`charge`、`dipole_correction`，以及多进程的 `comm`。
- 有 `magmoms` 而没有 `moment_radius`，或球相交时，抛出 `InvalidParameter`。
- `hessian(supercell)` 对同样的设置、对不是正整数的超胞、以及对不是超胞倍数的网格，抛出 `InvalidParameter`。
- 自洽场或响应不收敛时抛出 `CalculationFailed`。给了 [`rescue=True`](scf.md#rescuing-a-field) 时会先用其他设置尝试自洽场，但它的磁矩不会被弛豫：固定磁矩的场不是基态。

<!-- translated from 14dd2e56051d -->

# 力常数

`mdapy.properties.phonons.force_constants(cell, frames, *, cutoff=None, cutoff_third=None, symmetry=None)` 用超胞中原子位移后受到的力拟合晶体的二阶力常数以及三阶力常数，力可来自任何计算器或 DFT 计算；`displaced_supercells` 构造超胞；`ForceConstants` 给出[声子](phonons.md)，并可按 [phonopy](https://phonopy.github.io/phonopy/) 的 `FORCE_CONSTANTS` 文件与它互通。

```python
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.phonons import (
    displaced_supercells,
    force_constants,
    primitive_cell,
)
from mdapy.simulation import minimize

potential = EAM.zhou(["Cu"])
crystal = minimize(
    build_crystal("fcc", 3.615, elements="Cu"), potential, cell="full", max_stress=1e-4
).system
cell = primitive_cell(crystal)

moved = displaced_supercells(cell, supercell=4)  # fcc 只需一个超胞
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames)
constants.parameters, constants.error  # 17 个自由力常数，及其误差
constants.phonons().frequencies([0.5, 0.5, 0.5])  # X 处的 THz
```

给每个原子施加随机位移、每种图样取正负两次，是力带有噪声的 DFT 的常用做法：

```python
moved = displaced_supercells(
    cell, supercell=4, method="random", displacement=0.03, count=2, seed=1
)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames)
```

使用 VASP 时，超胞以 POSCAR 文件输出，力从 OUTCAR 文件读回，VASP 按 POSCAR 中的顺序（按元素分组）保存原子：

<!-- skip-test -->
```python
import mdapy as mp

moved = displaced_supercells(cell, supercell=4, method="random", count=2, seed=1)
for k, supercell in enumerate(moved):
    mp.io.write(f"POSCAR-{k:03d}", supercell)
# ... VASP 在各自的文件夹中计算每一个 ...
frames = [mp.io.read(f"{k:03d}/OUTCAR", frame=-1) for k in range(len(moved))]
dft = force_constants(cell, frames)
dft.phonons().band_structure("auto")
dft.write("FORCE_CONSTANTS")  # 供 phonopy 使用
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cell` | `System` | | | 晶体的晶胞（每个方向都周期）或[二维薄片](sheets.md)的晶胞，原子静止（先弛豫） |
| `frames` | `System` 的序列 | | | 原子发生位移的晶胞超胞，各带以 eV/Å 为单位的 `forces` 列，原子顺序任意 |
| `cutoff` | float64 或 `None` | `None` | Å | 只拟合相距不超过该值的原子对的力常数，最大为超胞最短矢量的一半减 1e-3 Å；默认为超胞中所有原子对 |
| `cutoff_third` | float64 或 `None` | `None` | Å | 同时拟合三阶力常数，三个原子两两相距不超过该值，上限相同；默认只到二阶 |
| `symmetry` | bool 或 `None` | `None` | | 利用晶体的对称操作（由 [spglib](../analysis/space-group.md) 找到）进行拟合：`True` 或 `False`；默认的 `None` 表示 `True` |

`displaced_supercells(cell, *, supercell, method="finite", displacement=0.01, count=1, seed=None, symmetry=None)` 构造超胞：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cell` | `System` | | | 晶体的晶胞，同 `force_constants` |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 晶胞沿其各矢量的重复数，或整数矩阵，其各行乘以晶胞矢量即超胞矢量，同 [`phonons`](phonons.md) |
| `method` | str | `"finite"` | | `"finite"`：每个超胞中移动一个原子，即 `phonons` 的位移；`"random"`：每个原子沿随机方向移动，每种图样取正负两次 |
| `displacement` | float64 | 0.01 | Å | 每个移动原子的位移距离 |
| `count` | int32 | 1 | | 随机图样数，每个给出两个超胞 |
| `seed` | int64 或 `None` | `None` | | 随机方向的种子；`None` 时每次不同 |
| `symmetry` | bool 或 `None` | `None` | | 对 `"finite"`，只移动不能由对称性彼此联系的原子，并只沿不能由对称性彼此联系的轴移动，同 `phonons` |

超胞带有晶胞的各列，超胞中每个晶胞内按晶胞原子的顺序排列。有限位移就是 `phonons` 的位移：利用晶体对称性时，fcc 和 bcc 需一个超胞，hcp 需 2 个，L1<sub>2</sub> 需 3 个；不利用对称性时晶胞中每个原子需 6 个。晶胞带有 `magmoms` 列时，对称性会考虑计算中的磁矩，同 [`phonons`](phonons.md)。随机图样让每个原子沿各自的方向移动 `displacement`，其后紧跟位移为负图样的超胞。

`force_constants` 按位置把每个构型的原子与超胞的原子对应起来，因此从文件读回的构型（原子顺序可能不同、并已卷回盒内）给出相同的力常数；每个构型的盒子即超胞的盒子，超胞矩阵由盒子得出。这些构型必须能确定每一个自由力常数：利用 fcc 的对称性时，一个有限位移或一个随机图样即可；没有对称性时，含 n 个原子的晶胞至少需要 3n 个随机图样。少于此数会抛出 `InvalidParameter`，并说明这些构型能确定多少个自由力常数。

分子动力学的构型也可用，同 [`phonons_from_frames`](thermal-phonons.md#from-frames-of-any-dynamics)：在晶胞取这些构型体积的条件下，拟合出在构型温度下最能给出力的力常数。

**在截断半径以内。** 默认的力常数是带周期边界的超胞的力常数：晶胞原子与超胞原子的每一对，遵从把超胞映射到自身的晶体操作。给 `cutoff` 时，只保留晶体中相距不超过 `cutoff` 的原子对，以外为零，并遵从晶体的所有对称操作，即使超胞的对称性较低（如 fcc 的 4 × 4 × 3 个晶胞）。此时每一对都是它在超胞中的最短镜像，这就是截断半径至多为超胞最短矢量一半的原因，声子就是这些原子对的声子。键入的截断半径即使恰为某近邻壳层的距离，也包含整个壳层。

```python
near = force_constants(cell, frames, cutoff=5.0)
near.cutoff, near.parameters  # 5.0 Å，9 个自由力常数
```

截断会丢掉其外原子对的力常数，而 EAM 或 NEP 等多体势函数通过中间原子耦合这些原子对，范围可达其自身截断半径的两倍。对用 `EAM.zhou` 的铜，在 6 × 6 × 6 个原胞的超胞中，截断半径为 2.6 Å 时频率与超胞结果相差最多 0.3 THz，4.6 Å 时 0.11 THz，5.8 Å 时 0.04 THz，7.0 Å 时 0.005 THz。`error` 随截断半径增大而下降，直到非谐力占主导为止，这里从 4.6 Å 起如此，因此应比较两个截断半径下的频率来选择。

**三阶。** 给 `cutoff_third` 时，拟合同时包含三个原子两两相距不超过它的三阶力常数，遵从晶体的所有对称操作和三个原子的任意顺序，与二阶一起一次拟合：

```python
both = force_constants(cell, frames, cutoff_third=3.0)  # 上面的随机图样
both.third.shape  # (1, 64, 64, 3, 3, 3)
both.parameters, both.parameters_third  # 17 和 10
```

三阶需要所有原子的随机图样：单个原子的有限位移只能给出该原子与自身的力常数，`force_constants` 会拒绝。图样与其相反图样把两个阶次分开：二阶项的力是位移的奇函数，三阶项是偶函数，因此二阶就是单独拟合它的结果。两阶的误差随位移平方下降；0.01 Å 适合无噪声的计算器，约 0.03 Å 适合 DFT 的力。对用上述图样的铜，`error` 从仅二阶的 4 % 降到含最近邻三阶的 0.7 %、5 Å 以内的 0.2 %。三阶力常数的作用范围超过最近邻，因此 `cutoff_third` 应像 `cutoff` 一样做收敛测试。

## 结果 { #results }

`force_constants` 返回一个 `ForceConstants`。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `cell` | `System` | 晶体的晶胞 |
| `supercell` | (3, 3) int64 | 超胞矩阵；只读 |
| `second` | (n, nS, 3, 3) float64 | 晶胞各原子与超胞各原子之间的力常数 $\Phi$（eV/Å²），超胞含 S 个晶胞，各按晶胞原子顺序排列，晶胞本身在最前，同 `Phonons` 的 `force_constants`；只读 |
| `cutoff` | float64 或 `None` | 拟合的截断半径（Å），其外力常数为零；`None` 表示超胞中所有原子对，或并非拟合结果 |
| `parameters` | int64 或 `None` | 拟合中对称性和求和规则留下的自由力常数个数；否则为 `None` |
| `third` | (n, nS, nS, 3, 3, 3) float64 或 `None` | 晶胞各原子与超胞两个原子之间的三阶力常数（eV/Å³），原子排列同 `second`；没有时为 `None`；只读 |
| `cutoff_third` | float64 或 `None` | 拟合三阶的截断半径（Å）；否则为 `None` |
| `parameters_third` | int64 或 `None` | 拟合的自由三阶力常数个数；否则为 `None` |
| `error` | float64 或 `None` | 拟合的力的相对误差；否则为 `None` |
| `phonons()` | `Phonons` | 这些力常数的[声子](phonons.md#results)，与 `phonons` 给出的相同 |
| `write(path, *, full=False)` | | 把二阶力常数写成 phonopy 的 `FORCE_CONSTANTS` 文件 |

`error` 是力常数未能包含的那部分力的大小除以力的大小：即非谐项和计算器噪声的部分。用 0.01 Å 的有限位移时它很小。用 0.03 Å 的随机图样时，铜为百分之几。其中大部分是三次项，图样与其相反图样共有它，因此它从力常数中抵消掉，但仍计入误差。

用有限位移和计算器的力时，当晶体的对称操作把坐标轴变为坐标轴（如 fcc 和 bcc），`force_constants` 给出与 `phonons` 相同的力常数。否则两者之差即差分误差，量级为位移的平方：0.01 Å 时 hcp 和 L1<sub>2</sub> 为 1e-4 THz。

`ForceConstants(cell, supercell, second, third=None)` 由数组（如 `Phonons` 的 `force_constants`）构造力常数，并按晶胞和超胞检查其形状。含 N 个原子的超胞的三阶需要 n N² 27 个数，晶胞含 4 个原子、超胞含 256 个原子时为 57 MB；超过 2 GB 会被拒绝。

## phonopy 的 FORCE_CONSTANTS { #phonopys-force_constants }

`write` 把力常数写成 phonopy 的 `FORCE_CONSTANTS`，`read_force_constants(path, cell, supercell)` 读取此类文件：

```python
from mdapy.properties.phonons import read_force_constants

constants.write("FORCE_CONSTANTS")  # phonopy 读取它
back = read_force_constants("FORCE_CONSTANTS", cell, 4)
back.phonons().frequencies([0.5, 0.5, 0.5])
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `path` | str 或 path-like | | | 文件，单位 eV/Å² |
| `cell` | `System` | | | phonopy 计算的单胞，原子按 phonopy 中的顺序 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 超胞：phonopy 超胞矩阵的转置（其各列为超胞矢量）；沿各矢量重复时相同，如 `--dim 4 4 4` |
| `full` | bool | `False` | | 用于 `write`：写超胞中每个原子的行，而非晶胞原子的行 |

文件第一行是行数和列数。其后是若干四行一组的块，每块对应一对原子（某行的原子和超胞中的原子，行在前）。每块先有一行，以该行原子的编号开头（从 1 计），随后是该对的 3 × 3 力常数（eV/Å²），按行排列。原子顺序为 phonopy 的顺序，MDAPY 对任意超胞矩阵都遵循它：按晶胞中的原子逐个排列，每个原子内按超胞中的晶胞排列，晶胞第一个矢量变化最快。

`write` 写晶胞原子的行，即紧凑形式，当 phonopy 的原胞就是该晶胞（如 `--pa P`）时它能读取。用 `full=True` 时写超胞每个原子的行，phonopy 无论原胞为何都能读取。

`read_force_constants` 读取两种形式。它还能读取 phonopy 原胞小于晶胞时的紧凑文件，例如 fcc 立方胞：文件为晶胞原子省略的行，就是文件中某个原子的行，晶体的某个平移把该原子变到它。与 phonopy 一样，只含一个数的文件头同时作为行数和列数，每块第一行只读第一个数。力常数单位为 eV/Å²，即 phonopy 由 VASP 写出的单位。phonopy 用其他计算器给出的力常数（如 Quantum ESPRESSO 的 Ry/bohr²）须先换算。

## 错误 { #errors }

`force_constants` 在下列情况抛出 `InvalidParameter`：

- 盒子既非每个方向都周期也不是二维薄片的盒子；
- 晶胞没有原子，或没有构型；
- 某构型的盒子不是晶胞超胞的盒子、没有力、原子与超胞原子并非一一对应，或某原子的元素或类型与超胞中对应原子不同；
- 构型不能确定每一个自由力常数，例如三阶时只有单原子的有限位移；
- 截断半径或 `cutoff_third` 不为正，或超过超胞最短矢量一半减 1e-3 Å 这一上限（消息中给出该值）；
- 超过 2 GB 的三阶力常数；
- 拟合所需内存超过 2 GB，如晶胞中原子很多、对称性很低的晶体在大超胞中：此时用 [`phonons`](phonons.md) 由有限差分求力常数。

超胞不是正整数或行列式为正的整数矩阵、方法未知、位移不为正、图样数不是正整数时，`displaced_supercells` 抛出 `InvalidParameter`。

`ForceConstants` 在下列情况抛出 `InvalidParameter`：

- 盒子既非每个方向都周期也不是二维薄片的盒子；
- 晶胞没有原子；
- 超胞不是正整数或行列式为正的整数矩阵；
- 力常数形状与晶胞和超胞不符，或含非有限值；
- 超过 2 GB 的三阶力常数。

其 `phonons()` 对既无元素也无质量的原子抛出 `InvalidParameter`。

文件不符合格式，或提及超胞中没有的原子时，`read_force_constants` 抛出 `FileFormatError`。文件的原子数与超胞不同，或某晶胞原子的力常数既不在文件中、也不能由某个平移变到它的原子得到时，抛出 `InvalidParameter`。

## 定义 { #definition }

超胞中原子 $i$ 在各原子偏离其格点 $\mathbf u_j$ 时所受的力，是能量展开到二阶（给 `cutoff_third` 时到三阶）所给的力：

$$
F_{i\alpha} = -\sum_{j\beta} \Phi_{i\alpha, j\beta}\, u_{j\beta}
- \frac12 \sum_{j\beta, k\gamma} \Psi_{i\alpha, j\beta, k\gamma}\, u_{j\beta} u_{k\gamma} ,
$$

其中 $i$、$j$、$k$ 为超胞中的原子，$\alpha$、$\beta$、$\gamma$ 为笛卡尔方向 x、y、z，$F_{i\alpha}$ 和 $u_{j\beta}$ 为力和位移的分量，$\Phi$ 为二阶力常数，即能量对位移的二阶导数（`second`），$\Psi$ 为三阶力常数，即三阶导数（`third`）；$\frac12$ 来自能量展开，其中每一对 $j\beta, k\gamma$ 出现两次。

力常数是带周期边界的超胞的力常数，给截断半径时是晶体中相距不超过它的原子对的力常数。它们满足所有严格成立的关系：

- 晶体操作 $g = (R, \mathbf t)$（旋转 $R$ 后平移 $\mathbf t$），没有截断时取把超胞映射到自身的操作，有截断时取全部操作：$\Phi(g i, g j) = R\, \Phi(i, j)\, R^{\mathsf T}$，其中 $g i$ 是 $g$ 把原子 $i$ 变到的原子，$\Phi(i, j)$ 是原子 $i$ 和 $j$ 的 $3 \times 3$ 块；
- 交换两个原子：$\Phi_{i\alpha, j\beta} = \Phi_{j\beta, i\alpha}$；
- 求和规则，使整体移动晶体不耗能：$\sum_j \Phi_{i\alpha, j\beta} = 0$。

三阶力常数 $\Psi$（`third`）是晶体中两两相距不超过 `cutoff_third` 的三个原子的力常数，遵从晶体的所有操作，$\Psi(g i, g j, g k) = R \otimes R \otimes R\, \Psi(i, j, k)$，$\otimes$ 为张量积，即 $R$ 同时旋转三个方向，对三个原子的任意顺序一致，并对第三个原子求和为零，$\sum_k \Psi_{i\alpha, j\beta,
k\gamma} = 0$。

自由力常数是这些关系留下的独立分量，个数为 `parameters` 和 `parameters_third`。拟合使各构型上 $|\mathbf F - \mathbf F_\text{fit}|^2$ 之和尽可能小，$\mathbf F$ 为构型的力，$\mathbf F_\text{fit}$ 为力常数在其位移处给出的力，`error` 为 $|\mathbf F - \mathbf F_\text{fit}| / |\mathbf F|$。各原子的位移是相对超胞中最近原子、经周期边界计算的位移。

## 另见 { #see-also }

- [固态氩的晶格动力学](../examples/argon.md)：从几个位移超胞的力到热导率，用到本页及基于它的所有工具。
- phonopy 文档中的 [`FORCE_CONSTANTS` 格式](https://phonopy.github.io/phonopy/input-files.html#format-of-force-constants)。

<!-- translated from c78184dbe0d1 -->

# 力常数

力常数说明一个原子移动时，另一个原子的受力怎样变化。[声子](phonons.md)和[热导率](thermal-conductivity.md)都由力常数得到。如果 MDAPY 可以直接调用计算器，`phonons` 会自动计算力常数。本页的函数把这项工作分成几步，这样可以用任意程序计算力：

1. `displaced_supercells` 生成原子有位移的超胞。
2. 用计算器或 DFT 程序计算其中原子的受力。
3. `force_constants` 用这些力拟合力常数。它还能拟合三阶和四阶力常数，即最低阶的非谐项。

得到的 `ForceConstants` 可以给出声子，也可以读写 [phonopy](https://phonopy.github.io/phonopy/) 的 `FORCE_CONSTANTS` 文件。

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

DFT 的力含有一些噪声，通常使所有原子都产生随机位移。每组随机位移用两次，一次向前，一次向后：

```python
moved = displaced_supercells(
    cell, supercell=4, method="random", displacement=0.03, count=2, seed=1
)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
constants = force_constants(cell, frames)
```

使用 VASP 时，把超胞写成 POSCAR 文件，再从 OUTCAR 文件读取力。VASP 按元素对原子分组，可能改变原子的顺序，但 `force_constants` 会找出各原子的对应关系：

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

## 参数 { #parameters }

`force_constants(cell, frames, *, cutoff=None, cutoff_third=None, cutoff_fourth=None, symmetry=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cell` | `System` | | | 弛豫后的晶体晶胞，各方向都周期，或[二维薄片](sheets.md)的晶胞 |
| `frames` | `System` 的序列 | | | 由该晶胞构成、原子有位移的超胞，带有 `forces` 列，单位 eV/Å。原子的顺序任意 |
| `cutoff` | float64 或 `None` | `None` | Å | 只拟合距离不超过它的原子对，见[下文](#within-a-cutoff)。默认拟合超胞中的所有原子对 |
| `cutoff_third` | float64 或 `None` | `None` | Å | 同时拟合[三阶](#third-order)力常数，只计入两两距离都不超过它的三个原子 |
| `cutoff_fourth` | float64 或 `None` | `None` | Å | 再拟合[四阶](#fourth-order)力常数，只计入两两距离都不超过它的四个原子。必须同时给出 `cutoff_third` |
| `symmetry` | bool 或 `None` | `None` | | 拟合时是否利用由 [spglib](../analysis/space-group.md) 找到的晶体对称操作。`None` 等同于 `True` |

`displaced_supercells(cell, *, supercell, method="finite", displacement=0.01, count=1, seed=None, symmetry=None)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `cell` | `System` | | | 弛豫后的晶体晶胞，与 `force_constants` 相同 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 晶胞沿各矢量重复多少次，或超胞的整数矩阵，与 [`phonons`](phonons.md#parameters) 相同 |
| `method` | str | `"finite"` | | `"finite"`：每个超胞中只有一个原子有位移，与 `phonons` 相同。`"random"`：每个原子都沿随机方向位移 |
| `displacement` | float64 | 0.01 | Å | 每个有位移的原子移动多远 |
| `count` | int32 | 1 | | 随机位移的组数。每组给出两个超胞，位移一个向前，一个向后 |
| `seed` | int64 或 `None` | `None` | | 随机方向的种子。`None` 时每次都不同 |
| `symmetry` | bool 或 `None` | `None` | | 用于 `"finite"`：是否与 `phonons` 一样利用晶体的对称性来减少超胞。`None` 等同于 `True` |

### 需要多少个超胞 { #how-many-supercells }

使用 `"finite"` 时，`displaced_supercells` 返回的超胞数刚好够用：fcc 和 bcc 一个，hcp 两个，L1<sub>2</sub> 三个；没有对称性时，晶胞中每个原子六个。如果你的计算有磁矩，请把它们作为 `magmoms` 列加到晶胞上，因为磁矩会降低对称性，与 [`phonons`](phonons.md) 相同。

使用 `"random"` 时，由 `count` 决定。fcc 一组就够了。没有对称性时，n 个原子的晶胞至少需要 3n 组。如果构型太少，不能确定全部力常数，`force_constants` 抛出 `InvalidParameter`，并说明能确定多少个。

也可以使用定容分子动力学的帧。这样得到的力常数最好地描述这些帧所处温度下的力，与 [`phonons_from_frames`](thermal-phonons.md#from-frames-of-any-dynamics) 相同。请传入与这些帧体积相同的晶胞。

### 截断半径以内的拟合 { #within-a-cutoff }

不给 `cutoff` 时，拟合包含周期边界条件下超胞中的每一对原子，利用把超胞变换到自身的对称操作。给出 `cutoff` 时，只包含距离不超过它的原子对，其他原子对的力常数设为零。这时可以利用晶体的全部对称操作，即使超胞的对称操作较少，例如 fcc 的 4 × 4 × 3 个晶胞。这样自由力常数更少：

```python
near = force_constants(cell, frames, cutoff=5.0)
near.cutoff, near.parameters  # 5.0 Å，9 个自由力常数
```

截断半径最大为超胞最短矢量的一半减去 0.001 Å。如果给出的正好是某个近邻壳层的距离，则包含整个壳层。

**怎样选择。** 在 EAM 或 NEP 等多体势中，原子通过它们之间的原子相互作用，范围可达势函数截断半径的两倍，较短的 `cutoff` 会丢掉这一部分。以使用 `EAM.zhou` 的铜为例，超胞为 6 × 6 × 6 个原胞。与没有截断的拟合相比，截断半径为 2.6 Å 时频率最多改变 0.3 THz，4.6 Å 时为 0.11 THz，5.8 Å 时为 0.04 THz，7.0 Å 时为 0.005 THz。拟合的 `error` 反映不出这一点，因为截断半径超过某个值（这里是 4.6 Å）后，它主要来自非谐力。应比较两个截断半径下的频率。

### 三阶力常数 { #third-order }

给出 `cutoff_third` 时，三阶力常数与二阶力常数一起拟合：

```python
both = force_constants(cell, frames, cutoff_third=3.0)  # 上面的随机图样
both.third.shape  # (1, 64, 64, 3, 3, 3)
both.parameters, both.parameters_third  # 17 和 10
```

拟合三阶力常数需要所有原子都有随机位移的超胞。如果只有一个原子移动，力中只包含对这个原子的三阶导数，`force_constants` 会拒绝这样的构型。请使用 `displaced_supercells` 生成的向前和向后成对的位移。在这两个构型之间，力的二阶部分变号，三阶部分不变号，因此两者互不干扰。

**位移。** 两阶力常数的误差都与位移的平方成正比。计算器没有噪声时用 0.01 Å，DFT 的力用约 0.03 Å。

**截断半径。** 对使用上述随机位移的铜，只有二阶时 `error` 为 4 %，加上最近邻的三阶力常数后降到 0.7 %，加上 5 Å 以内的全部三阶力常数后降到 0.2 %。可见最近邻以外的相互作用也有影响，因此请增大 `cutoff_third`，直到结果不再变化。

### 四阶力常数 { #fourth-order }

四阶力常数描述[四声子散射](heat-transport.md#four-phonons)。这种散射会降低某些晶体的热导率，在高温下对许多晶体都有影响。要把四阶与二阶、三阶一起拟合，再给出 `cutoff_fourth`：

```python
moved = displaced_supercells(
    cell, supercell=4, method="random", displacement=0.05, count=4, seed=2
)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
quartic = force_constants(cell, frames, cutoff_third=5.0, cutoff_fourth=3.7)
quartic.parameters_fourth  # 两个近邻壳层，88 个
quartic.fourth.atoms.shape  # (1255, 4)，各组的四个原子
quartic.fourth.values.shape  # (1255, 3, 3, 3, 3)，eV/Å⁴
```

结果保存在 `fourth` 中，类型是 [`FourthOrder`](#fourthorder)。它只包含截断半径以内的四原子组，因为覆盖超胞中所有原子的数组会大得多，内存放不下。

**截断半径。** 先从最近邻开始。组数随截断半径增长很快：铜在一个近邻壳层内有 421 组，两个壳层 1255 组，三个壳层（4.5 Å）12 751 组，自由力常数分别为 27、88 和 841 个。在上面的例子中，没有四阶时 `error` 为 0.52 %，加上一个壳层的四阶后为 0.10 %，两个壳层为 0.08 %。

**位移。** 力的四阶部分与位移的三次方成正比，所以很小。计算器没有噪声时，用约 0.05 Å。如果某个近邻壳层正好在势函数的截断处，位移更小时会出错，因为原子越过截断时力有微小的跳变。用 `EAM.zhou` 计算铜时就是这样，它的截断在第五近邻壳层：位移为 0.01 Å 时误差是 10 %，而晶格常数为 3.70 Å 时只有 0.4 %。对 DFT 的力，用 0.08 到 0.1 Å。我们做过一个测试：fcc 中最近邻原子之间用弹簧相连，取四组随机位移，在力上加 1 meV/Å 的噪声。位移为 0.04 Å 时，四阶力常数的误差是 50 %，0.08 Å 时是 5 %。没有噪声时，误差分别为 0.2 % 和 0.9 %。

**构型数。** 构型必须足够多，才能确定所有自由力常数；力有噪声时，还需要多出几倍。如果太少，`force_constants` 抛出 `InvalidParameter`，并说明这些构型能确定多少个力常数。

### 用更大超胞的二阶力常数 { #second-order-from-a-larger-supercell }

二阶力常数的作用范围往往比三阶和四阶更远。可以在较大的超胞中计算二阶，那里只需一个或几个构型；三阶和四阶需要很多随机构型，仍用较小的超胞。然后用 `with_second` 把两次拟合合在一起：

```python
moved = displaced_supercells(cell, supercell=6)
frames = [
    s.with_columns(forces=potential.compute(s, ("forces",)).forces) for s in moved
]
larger = force_constants(cell, frames)
combined = quartic.with_second(larger)
combined.supercell_second  # 6 x 6 x 6 个晶胞，combined.supercell 仍是 4 x 4 x 4
combined.phonons().frequencies([0.5, 0.5, 0.5])
```

`combined` 的二阶来自 `larger`，三阶和四阶来自 `quartic`。它的 `phonons()` 使用较大的超胞，由它计算的[热导率](thermal-conductivity.md)也是如此。`with_second` 也接受 [`phonons`](phonons.md) 返回的 `Phonons`，例如超胞由 MDAPY 选定的结果。

## 结果 { #results }

`displaced_supercells` 返回 `System` 的列表，各列与晶胞相同。超胞由晶胞依次排列而成，每个晶胞中原子的顺序与 `cell` 相同。

`force_constants` 返回 `ForceConstants`：

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `cell` | `System` | 晶体的晶胞 |
| `supercell` | (3, 3) int64 | 超胞的矩阵，只读 |
| `supercell_second` | (3, 3) int64 | `second` 所用超胞的矩阵，只读。除非二阶来自[另一个超胞](#second-order-from-a-larger-supercell)，否则与 `supercell` 相同 |
| `second` | (n, nS, 3, 3) float64 | 晶胞中每个原子与超胞中每个原子之间的二阶力常数 $\Phi$，单位 eV/Å²，只读。超胞含 S 个晶胞，每个晶胞中原子的顺序与 `cell` 相同，第一个就是晶胞本身，与 `Phonons` 的 `force_constants` 相同 |
| `cutoff` | float64 或 `None` | 拟合所用的 `cutoff`，单位 Å。拟合了所有原子对，或力常数不是来自拟合时，为 `None` |
| `parameters` | int64 或 `None` | 考虑对称性和求和规则之后，拟合有多少个自由力常数。不是来自拟合时为 `None` |
| `third` | (n, nS, nS, 3, 3, 3) float64 或 `None` | 晶胞中每个原子与超胞中两个原子之间的三阶力常数 $\Psi$，单位 eV/Å³，顺序与 `second` 相同，只读。没有时为 `None` |
| `cutoff_third` | float64 或 `None` | 拟合所用的 `cutoff_third`，单位 Å，或 `None` |
| `parameters_third` | int64 或 `None` | 拟合有多少个自由的三阶力常数，或 `None` |
| `fourth` | [`FourthOrder`](#fourthorder) 或 `None` | 四阶力常数。没有时为 `None` |
| `cutoff_fourth` | float64 或 `None` | 拟合所用的 `cutoff_fourth`，单位 Å，或 `None` |
| `parameters_fourth` | int64 或 `None` | 拟合有多少个自由的四阶力常数，或 `None` |
| `error` | float64 或 `None` | 拟合中力的相对误差。不是来自拟合时为 `None` |
| `phonons()` | `Phonons` | 由二阶力常数得到的[声子](phonons.md#results) |
| `with_second(other)` | `ForceConstants` | 三阶和四阶不变，二阶换成 `other` 的，后者是同一晶胞的 `ForceConstants` 或 `Phonons` |
| `write(path, *, full=False)` | | 把二阶力常数写成 phonopy 的 `FORCE_CONSTANTS` 文件 |
| `write_third(path)` | | 把三阶力常数写成 ShengBTE 的 [`FORCE_CONSTANTS_3RD`](#force_constants_3rd) 文件 |

**怎样理解 `error`。** 它是力常数不能解释的那部分力的大小，除以全部力的大小。不能解释的部分包括非谐力和计算器的噪声。在上面的示例中，一个原子移动 0.01 Å 时它小于 1 %，随机位移为 0.03 Å 时为 4 %。误差为百分之几的二阶拟合仍然可以给出很好的力常数，因为力的三次项在向前和向后的位移中相同，在拟合中抵消，但在误差中不抵消。

**与 `phonons` 比较。** 使用 `"finite"` 的超胞时，在 fcc 和 bcc 等由对称性把 x、y、z 轴互相变换的晶体中，得到的力常数与 `phonons` 相同。在其他晶体中，两者相差有限差分的误差。对 hcp 和 L1<sub>2</sub>，位移为 0.01 Å 时，差别约为 1e-4 THz。

**由数组得到力常数。** `ForceConstants(cell, supercell, second, third=None, *, fourth=None, supercell_second=None)` 用已有的数组创建对象，例如 `Phonons` 的 `force_constants`。如果 `second` 与 `third` 的超胞不同，请给出 `supercell_second`。三阶力常数占用很多内存，例如晶胞有四个原子、超胞有 256 个原子时为 57 MB。MDAPY 拒绝超过 2 GB 的数组。

### FourthOrder { #fourthorder }

`FourthOrder(cell, atoms, cells, values)` 保存 Q 个四原子组的四阶力常数。同样四个原子的每一种排列顺序都单独算一组。第一个原子总在晶胞本身之中。

| 属性或方法 | 类型 | 含义 |
|---|---|---|
| `cell` | `System` | 晶体的晶胞 |
| `atoms` | (Q, 4) int64 | 每组的四个原子，用在 `cell` 中的索引表示，只读 |
| `cells` | (Q, 3, 3) int64 | 第二、第三和第四个原子在晶体的哪个晶胞中：从第一个原子的晶胞到它们所在晶胞的晶格矢量，以 `cell` 的矢量为单位，只读 |
| `values` | (Q, 3, 3, 3, 3) float64 | 每组的力常数 $\mathrm X$，单位 eV/Å⁴，只读 |
| `write(path)` | | 写出 [`FORCE_CONSTANTS_4TH`](#force_constants_4th) 文件 |

## phonopy 的 FORCE_CONSTANTS 文件 { #phonopys-force_constants }

`write` 把二阶力常数写成 phonopy 可以读取的文件，`read_force_constants(path, cell, supercell)` 读取这样的文件：

```python
from mdapy.properties.phonons import read_force_constants

constants.write("FORCE_CONSTANTS")  # phonopy 读取它
back = read_force_constants("FORCE_CONSTANTS", cell, 4)
back.phonons().frequencies([0.5, 0.5, 0.5])
```

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `path` | str 或类路径对象 | | | 文件，力常数的单位为 eV/Å² |
| `cell` | `System` | | | phonopy 计算所用的晶胞，原子的顺序相同 |
| `supercell` | int32、(3,) int32 或 (3, 3) int32 | | | 超胞。如果沿晶胞矢量重复晶胞，例如 `--dim 4 4 4`，就给出同样的数。完整的矩阵必须是 phonopy 矩阵的转置，因为 phonopy 的矩阵以列作为超胞的矢量 |
| `full` | bool | `False` | | 用于 `write`：是否写出超胞中所有原子的行，而不只是晶胞中原子的行 |

**写文件。** 默认情况下，`write` 只写出晶胞中原子的行。当 phonopy 的原胞就是所给的晶胞时，例如使用 `--pa P`，phonopy 可以读取这种紧凑格式。使用 `full=True` 时，无论 phonopy 的原胞是什么，都可以读取。

**读文件。** `read_force_constants` 可以读取这两种格式。如果紧凑格式的文件所用的原胞比给出的晶胞小，例如 fcc 立方晶胞的原胞，它也能读取，并由晶体的平移得到缺少的行。力常数的单位必须是 eV/Å²，phonopy 由 VASP 得到的文件就是如此。如果文件来自其他程序，例如单位为 Ry/bohr² 的 Quantum ESPRESSO，请先换算。

**格式。** 第一行是行数和列数；两者相等时只有一个数。之后每四行为一块，对应一对原子。每块的第一行给出两个原子的编号，从 1 开始；另外三行是 3 × 3 的力常数。读取时，MDAPY 与 phonopy 一样只使用第一个原子的编号，因为第二个原子可由块的顺序得到。原子按 phonopy 的顺序排列：先是晶胞中第一个原子的所有副本，然后是第二个原子的所有副本，依此类推。在各副本之间，晶胞沿第一个矢量变化最快。

## FORCE_CONSTANTS_3RD 文件 { #force_constants_3rd }

[ShengBTE](https://bitbucket.org/sousaw/shengbte) 由三声子散射计算热导率，与 [`thermal_conductivity`](thermal-conductivity.md) 相同。它从 `FORCE_CONSTANTS_3RD` 文件读取三阶力常数。`write_third` 写这种文件，`read_third_order(path, cell, supercell)` 读取它，其他程序写出的文件也可以读：

```python
from mdapy.properties.phonons import ForceConstants, read_third_order

both.write_third("FORCE_CONSTANTS_3RD")
third = read_third_order("FORCE_CONSTANTS_3RD", cell, both.supercell)
again = ForceConstants(cell, both.supercell, both.second, third)
```

`cell` 必须是该计算所用的晶胞，原子的顺序也要相同。超胞由你选择，但要足够大：每组中的原子到第一个原子的距离，必须小于它的周期副本到第一个原子的距离。ShengBTE 所用的二阶力常数文件 `FORCE_CONSTANTS_2ND` 就是 [phonopy 的格式](#phonopys-force_constants)。

**格式。** 第一行是三原子组的组数。每组为一块，以一个空行开头，接着是从 1 开始的编号。随后两行是第二和第三个原子所在晶胞的笛卡尔坐标，以第一个原子的晶胞为原点，单位 Å。再下一行是三个原子的编号，从 1 开始。最后是 27 行，每行有三个笛卡尔轴（1 到 3）和单位为 eV/Å³ 的力常数，最后一个轴变化最快。

## FORCE_CONSTANTS_4TH 文件 { #force_constants_4th }

[FourPhonon](https://github.com/FourPhonon/FourPhonon) 是 ShengBTE 的扩展，用来计算四声子散射（[Han 等 2022](../reference/references.md#han2022)）。它从 `FORCE_CONSTANTS_4TH` 文件读取四阶力常数。`FourthOrder.write` 写这种文件，`read_fourth_order(path, cell)` 读取它：

```python
from mdapy.properties.phonons import read_fourth_order

quartic.fourth.write("FORCE_CONSTANTS_4TH")
back = read_fourth_order("FORCE_CONSTANTS_4TH", cell)  # 一个 FourthOrder
```

`cell` 必须是该计算所用的晶胞，原子的顺序也要相同。

**格式。** 第一行是组数。每组为一块，以一个空行开头，接着是从 1 开始的编号。随后三行是第二、第三和第四个原子所在晶胞的笛卡尔坐标，单位 Å。再下一行是四个原子的编号，从 1 开始。最后是 81 行，每行有四个笛卡尔轴（1 到 3）和单位为 eV/Å⁴ 的力常数，最后一个轴变化最快。

## 错误 { #errors }

以下情况 `force_constants` 抛出 `InvalidParameter`：

- 盒子既不是各方向都周期，也不是二维薄片的盒子；
- 晶胞没有原子，或没有给出构型；
- 某个构型的盒子不是超胞，或没有力，或其中原子的位置、元素和类型与超胞的原子不匹配；
- 给出的构型不能确定所有自由力常数；
- 某个截断半径不为正，或超过[上文](#within-a-cutoff)给出的上限。错误信息会说明最大可以是多少；
- 给出了 `cutoff_fourth`，却没有给出 `cutoff_third`；
- 拟合或某一阶的力常数需要超过 2 GB 的内存。晶胞的原子很多、对称性很低而超胞很大时会出现这种情况。这时可以使用 [`phonons`](phonons.md)，它不需要拟合。

以下情况 `displaced_supercells` 抛出 `InvalidParameter`：盒子不属于上述类型或没有原子，`supercell` 无效，`method` 未知，`displacement` 不为正，或 `count` 不是正整数。

以下情况 `ForceConstants` 抛出 `InvalidParameter`：盒子或某个超胞无效；数组的形状不对、含有非有限值，或三阶数组超过 2 GB；`fourth` 不是同一晶胞的 `FourthOrder`。如果某个原子既没有元素也没有质量，它的 `phonons()` 抛出该异常；如果另一组力常数不属于同一晶胞，`with_second` 抛出该异常。

以下情况 `FourthOrder` 抛出 `InvalidParameter`：数组的形状不对，`atoms` 或 `cells` 不是整数，某个原子不在晶胞中，某一组出现两次，或含有非有限值。

如果文件的格式不对，或其中有超胞所没有的原子，`read_force_constants` 抛出 `FileFormatError`。如果文件的原子数不同，或晶胞中某个原子的力常数缺失，又不能由晶体的平移得到，它抛出 `InvalidParameter`。

没有三阶力常数时，`write_third` 抛出 `InvalidParameter`。如果文件的格式不对，`read_third_order` 抛出 `FileFormatError`。以下情况它抛出 `InvalidParameter`：文件中有晶胞所没有的原子，其中的晶胞位置与 `cell` 的晶格不符，超胞对文件中的原子组来说太小，或数组会超过 2 GB。

如果文件的格式不对，`read_fourth_order` 抛出 `FileFormatError`。如果文件中有晶胞所没有的原子，或其中的晶胞位置与 `cell` 的晶格不符，它抛出 `InvalidParameter`。

## 定义 { #definition }

设超胞中的原子偏离各自位置的位移为 $\mathbf u_j$。准确到位移的三阶项，原子 $i$ 的受力为

$$
F_{i\alpha} = -\sum_{j\beta} \Phi_{i\alpha, j\beta}\, u_{j\beta}
- \frac12 \sum_{j\beta, k\gamma} \Psi_{i\alpha, j\beta, k\gamma}\, u_{j\beta} u_{k\gamma}
- \frac16 \sum_{j\beta, k\gamma, l\delta} \mathrm X_{i\alpha, j\beta, k\gamma, l\delta}\,
u_{j\beta} u_{k\gamma} u_{l\delta} ,
$$

其中 $i$、$j$、$k$ 和 $l$ 是超胞中的原子，$\alpha$、$\beta$、$\gamma$ 和 $\delta$ 是笛卡尔方向 x、y 和 z。$\Phi$ 是能量对位移的二阶导数（`second`），$\Psi$ 是三阶导数（`third`），$\mathrm X$ 是四阶导数（`fourth`）。只有给出 `cutoff_third` 时才有第二项，只有给出 `cutoff_fourth` 时才有第三项。

二阶力常数严格满足以下关系：

- **对称性。** 晶体的一个对称操作 $g = (R, \mathbf t)$，即先转动 $R$ 再平移 $\mathbf t$，把原子 $i$ 变换到原子 $g i$。对两个原子的 $3 \times 3$ 块 $\Phi(i, j)$，有 $\Phi(g i, g j) = R\, \Phi(i, j)\, R^{\mathsf T}$。没有截断半径时，利用的是把超胞变换到自身的操作；有截断半径时，利用的是晶体的所有操作。
- **交换两个原子。** $\Phi_{i\alpha, j\beta} = \Phi_{j\beta, i\alpha}$。
- **求和规则。** $\sum_j \Phi_{i\alpha, j\beta} = 0$，这样平移整个晶体不改变能量。

三阶力常数满足同样的关系，$\Psi(g i, g j, g k) = R \otimes R \otimes R\, \Psi(i, j, k)$，其中 $\otimes$ 是张量积，$R$ 转动三个方向中的每一个。它们与三个原子的顺序无关，并且 $\sum_k \Psi_{i\alpha, j\beta, k\gamma} = 0$。四阶力常数也满足这些关系，只是有四个因子 $R$，求和规则为 $\sum_l \mathrm X_{i\alpha, j\beta, k\gamma, l\delta} = 0$。

这些关系没有确定的分量就是拟合参数，各阶的数目为 `parameters`、`parameters_third` 和 `parameters_fourth`。拟合使 $|\mathbf F - \mathbf F_\text{fit}|^2$ 对所有构型之和最小，其中 $\mathbf F$ 是构型中的力，$\mathbf F_\text{fit}$ 是力常数给出的力。`error` 等于 $|\mathbf F - \mathbf F_\text{fit}| / |\mathbf F|$。原子的位移从超胞中离它最近的原子算起，考虑周期边界。

## 另见 { #see-also }

- [固态氩的晶格动力学](../examples/argon.md)用本页的工具，从几个有位移的超胞中的力一直算到热导率。
- [Han 等 (2022)](../reference/references.md#han2022) 介绍 FourPhonon 和四声子散射。
- phonopy 文档中的 [`FORCE_CONSTANTS` 格式](https://phonopy.github.io/phonopy/input-files.html#format-of-force-constants)。

<!-- translated from b2493ec5aead -->

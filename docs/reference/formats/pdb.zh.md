# PDB

MDAPY 读写蛋白质数据库（Protein Data Bank）的文件。从中得到每个模型的原子及其名称和残基、晶胞，以及 `CONECT` 记录中的键。扩展名为 `.pdb` 或 `.ent` 时，`read` 和 `write` 会自动把文件识别为 `pdb` 格式。

```python
from mdapy.io import read
from mdapy.visualization import render

text = """\
HETATM    1  C1  ETH A   1       1.168  -0.400   0.000  1.00  0.00           C
HETATM    2  C2  ETH A   1       0.000   0.559   0.000  1.00  0.00           C
HETATM    3  O1  ETH A   1      -1.190  -0.228   0.000  1.00  0.00           O
HETATM    4  H1  ETH A   1      -1.947   0.382   0.000  1.00  0.00           H
HETATM    5  H2  ETH A   1       0.043   1.208   0.887  1.00  0.00           H
HETATM    6  H3  ETH A   1       0.043   1.208  -0.887  1.00  0.00           H
HETATM    7  H4  ETH A   1       2.116   0.145   0.000  1.00  0.00           H
HETATM    8  H5  ETH A   1       1.129  -1.037   0.886  1.00  0.00           H
HETATM    9  H6  ETH A   1       1.129  -1.037  -0.886  1.00  0.00           H
CONECT    1    2    7    8    9
CONECT    2    1    3    5    6
CONECT    3    2    4
END
"""
with open("ethanol.pdb", "w") as f:
    f.write(text)

ethanol = read("ethanol.pdb")
ethanol["atom_name"]  # C1, C2, O1, H1, ...
ethanol.topology.bonds  # CONECT 给出的八个键
render(
    ethanol,
    "images/ethanol.png",
    representation="ball_and_stick",
    box=False,  # 分子外围的盒子
    view=(0.3, 0.5, -1.0),
    style="shiny",  # 给白色的氢原子加阴影
    samples=8,
    width=500,
    height=400,
    legend=True,
)
```

![乙醇](images/ethanol.png)

*乙醇，由上面的 PDB 文本读入。碳为灰色，氧为红色，氢为白色。*

## 读取 { #reading }

| 记录 | 列 | 在 MDAPY 中 |
|---|---|---|
| `CRYST1` | a、b、c 在 7–33，α、β、γ 在 34–54 | `box.matrix`：a 沿 x，b 在 xy 平面内；各方向周期性 |
| `ATOM`、`HETATM` | 序号 7–11 | `id`，也可以是 [hybrid-36](#large-files) 编码；序号不是数字时为原子的编号；序号有重复时，所有原子编为 1 到 N |
| | 原子名 13–16 | `atom_name` |
| | 残基名 18–20，残基号 23–26 | `residue`、`residue_number`；残基号不是数字时为 0 |
| | x、y、z 31–54 | `positions` |
| | 元素 77–78 | `element`；缺省时取原子名对应的元素：当第一列为空或数字时取第二列（` CA ` 是碳，`1HB ` 是氢）；以 H 开头的四个字符的名称为氢（`HG11`）；否则若前两个字母是元素则取它们（`CL1 ` 是氯），否则取第一个字母。`D` 和 `T` 读为氢，这时体系还有 `mass` 列，给出同位素的质量 |
| | 链 22，占有率 55–60，温度因子 61–66，电荷 79–80 | `chain`、`occupancy`、`b_factor`（Å²）、`charge`：当某个原子的值不是空白、1、0 和无电荷时，才有相应的列 |
| `ANISOU` | U 29–70，单位 10⁻⁴ Å² | `u_aniso`，张量，Å²，每个原子 9 个数，没有该记录的原子为 NaN |
| `MODEL`、`ENDMDL` | | 每个模型一帧；没有 `MODEL` 的文件为一帧 |
| `CONECT` | 序号 7–31 | `Topology` 的键，按 `id` 找到原子，每对原子只记一次 |
| `END` | | 帧的结束 |

**晶胞。** 第一个原子或模型之前的 `CRYST1` 记录适用于所有模型，除非某个模型有自己的记录。有些程序会为分子写一个 1 Å × 1 Å × 1 Å 的晶胞。遇到这样的记录，或者根本没有记录时，盒子按原子的范围确定，而且没有周期性。

**键**只取自 `CONECT`。如果想像 OVITO 那样，把距离足够近的原子也都连上键，请使用 [`covalent_bonds`](../../analysis/visualization/rendering.md#molecules)。

**交替位置。** 如果文件为同一个原子给出几个位置，第 17 列会作出标记。MDAPY 保留其中在文件里最先出现的一个。如果同一处有两种残基，就保留第一种。警告会指出舍去了哪些原子，它们的键也一并舍去。

**重复的序号。** 序号只有五列，放不下超过 99,999 的数，有些程序在更大的文件中会从 0 重新开始。这时 MDAPY 从 1 开始给原子重新编号，并发出警告。如果 `CONECT` 的键指向几个原子共有的序号，文件没有说明是哪个原子，MDAPY 就舍去这个键，并发出警告。

其他的记录和插入码，MDAPY 都会忽略。PDBx/mmCIF 文件不能读取。

## 写出 { #writing }

```python
from mdapy.io import write

write("ethanol_out.pdb", ethanol)
```

`write` 按格式的 3.3 版写出，没有参数。写出的内容如下：

- 盒子有周期性时写 `CRYST1`，空间群为 P 1。PDB 只保存长度和角度，所以原子随之旋转，使 a 沿 x、b 在 xy 平面内；左手系的晶胞交换 b 和 c。只在部分方向周期的盒子，读回后各方向都是周期性的，`write` 会发出警告。
- 传入多个体系时，每个体系写一个 `MODEL`。与第一个不同的晶胞写在它自己的模型里。
- 蛋白质和核酸的标准残基写为 `ATOM`，其余写为 `HETATM`。没有 `atom_name`、`residue`、`residue_number` 和 `chain` 列时，原子以元素命名，残基为 `MOL`，残基号取 `molecule` 或 1。序号为 1 到 N。
- `occupancy`、`b_factor`（没有时由 `u_iso` 得到）、不超过 9 的整数电荷、由 `u_aniso` 得到的 `ANISOU`，质量为同位素质量的氢写作 `D` 和 `T`。
- 拓扑中的键写为 `CONECT`。这些记录对所有模型只写一次，所以各体系的原子和键必须相同。

速度、力和其他列不写出。

## 超过 99,999 个原子 { #large-files }

对更大的体系，MDAPY 按 hybrid-36 约定写序号：99999 之后是 36 进制的 `A0000` 到 `ZZZZZ`，再往后从 `a0000` 开始。这样序号始终唯一，`CONECT` 记录才能使用；从 0 重新开始编号的做法做不到这一点。ChimeraX、Phenix（cctbx）和 gemmi 库的文档说明支持这一约定。

残基号超过 9999 后从 0 重新开始，因为许多程序（如 ASE）在这里只接受数字。这时会有两个残基共用一个编号。要区分这种文件中的分子，请使用文件中的键。`read` 也能读取其他程序以 hybrid-36 写出的残基号。

## 错误 { #errors }

文件无法读取时，`read` 会抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)，并指出是哪一行。具体有下面几种情况：

- 文件中没有 `ATOM` 或 `HETATM` 记录；
- 晶胞参数或坐标不是数字，或者原子记录还没到坐标就结束了；
- 占有率、温度因子或 `ANISOU` 的某个值不是数字；
- 无法确定某个原子的元素；
- `CONECT` 记录中有不是序号的内容，或者指向模型中不存在的原子。

没有元素符号时，`write` 抛出 [`MissingProperty`](../api/utilities.md#mdapy.errors.MissingProperty)。体系没有原子、名称或数值放不进相应的列（坐标范围是 -999.999 到 9999.999 Å），以及各体系的键不同时，抛出 [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- [读写文件](../../structures/io.md)
- wwPDB 的 [PDB 格式](https://www.wwpdb.org/documentation/file-format)。

<!-- translated from 2f294d40fc4a -->

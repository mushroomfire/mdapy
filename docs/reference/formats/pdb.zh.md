# PDB

MDAPY 读取蛋白质数据库（Protein Data Bank）的文件，但不写出。从中得到每个模型的原子及其名称和残基、晶胞，以及 `CONECT` 记录中的键。扩展名为 `.pdb` 或 `.ent` 时，`read` 会自动把文件识别为 `pdb` 格式。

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
| `ATOM`、`HETATM` | 序号 7–11 | `id`；序号不是数字时为原子的编号；序号有重复时，所有原子编为 1 到 N |
| | 原子名 13–16 | `atom_name` |
| | 残基名 18–20，残基号 23–26 | `residue`、`residue_number`；残基号不是数字时为 0 |
| | x、y、z 31–54 | `positions` |
| | 元素 77–78 | `element`；缺省时取原子名对应的元素：当第一列为空或数字时取第二列（` CA ` 是碳，`1HB ` 是氢）；以 H 开头的四个字符的名称为氢（`HG11`）；否则若前两个字母是元素则取它们（`CL1 ` 是氯），否则取第一个字母。`D` 和 `T` 读为氢，这时体系还有 `mass` 列，给出同位素的质量 |
| `MODEL`、`ENDMDL` | | 每个模型一帧；没有 `MODEL` 的文件为一帧 |
| `CONECT` | 序号 7–31 | `Topology` 的键，按 `id` 找到原子，每对原子只记一次 |
| `END` | | 帧的结束 |

**晶胞。** 第一个原子或模型之前的 `CRYST1` 记录适用于所有模型，除非某个模型有自己的记录。有些程序会为分子写一个 1 Å × 1 Å × 1 Å 的晶胞。遇到这样的记录，或者根本没有记录时，盒子按原子的范围确定，而且没有周期性。

**键**只取自 `CONECT`。如果想像 OVITO 那样，把距离足够近的原子也都连上键，请使用 [`covalent_bonds`](../../analysis/visualization/rendering.md#molecules)。

**交替位置。** 如果文件为同一个原子给出几个位置，第 17 列会作出标记。MDAPY 保留其中在文件里最先出现的一个。如果同一处有两种残基，就保留第一种。警告会指出舍去了哪些原子，它们的键也一并舍去。

**重复的序号。** 序号只有五列，放不下超过 99,999 的数，所以更大的文件中序号会重复。这时 MDAPY 从 1 开始给原子重新编号，并发出警告。如果 `CONECT` 的键指向几个原子共有的序号，文件没有说明是哪个原子，MDAPY 就舍去这个键，并发出警告。

其他的记录，以及原子的链、占有率和温度因子，MDAPY 都会忽略。

## 错误 { #errors }

文件无法读取时，`read` 会抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)，并指出是哪一行。具体有下面几种情况：

- 文件中没有 `ATOM` 或 `HETATM` 记录；
- 晶胞参数或坐标不是数字，或者原子记录还没到坐标就结束了；
- 无法确定某个原子的元素；
- `CONECT` 记录中有不是序号的内容，或者指向模型中不存在的原子。

## 另见 { #see-also }

- [读写文件](../../structures/io.md)
- wwPDB 的 [PDB 格式](https://www.wwpdb.org/documentation/file-format)。

<!-- translated from f88861c0a0f8 -->

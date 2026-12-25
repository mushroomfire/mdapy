# PDB

`pdb` 格式读取蛋白质数据库（Protein Data Bank）的文件：每个模型的原子、它们的名称和残基、晶胞，以及 `CONECT` 记录中的键。扩展名为 `.pdb` 或 `.ent` 的文件会被识别。MDAPY 读取 PDB 文件但不写出。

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

*由上面的 PDB 文本读入的乙醇：碳（灰色）、氧（红色）和氢（白色）。*

## 读取 { #reading }

| 记录 | 列 | MDAPY 中 |
|---|---|---|
| `CRYST1` | a、b、c 在 7–33，α、β、γ 在 34–54 | `box.matrix`：a 沿 x，b 在 xy 平面内；各方向周期性 |
| `ATOM`, `HETATM` | 序号 7–11 | `id`；序号不是数字时为原子的编号；序号有重复时为 1 到 N，并发出警告 |
| | 原子名 13–16 | `atom_name` |
| | 残基名 18–20，残基号 23–26 | `residue`, `residue_number` |
| | x、y、z 31–54 | `positions` |
| | 元素 77–78 | `element`；缺省时取原子名对应的元素：当第一列为空或数字时取第二列（` CA ` 是碳，`1HB ` 是氢）；以 H 开头的四字符名称为氢（`HG11`）；否则若前两个字母是元素则取它们（`CL1 ` 是氯），否则取第一个字母。`D` 和 `T` 读为氢，此时另有 `mass` 列给出同位素的质量 |
| `MODEL`, `ENDMDL` | | 每个模型一帧；没有 `MODEL` 的文件为一帧 |
| `CONECT` | 序号 7–31 | `Topology` 的键，每对一次，按 `id` |
| `END` | | 帧的结束 |

第一个原子或模型之前的 `CRYST1` 记录给出每个模型的晶胞，除非某模型有自己的记录。没有 `CRYST1` 记录，或其边长为 1 Å（某些程序对分子如此书写）时，盒子包围原子且不具周期性。其他记录以及原子的链、占有率和温度因子均舍去。

原子有交替位置（第 17 列）时，保留文件中的第一个；同一处有两种残基时，保留第一种。警告会指明舍去的原子，它们的键也一并舍去。超过 99,999 个原子的文件中序号会重复，因为五列放不下：若一个序号属于多个原子，指向它的键被舍去，并发出警告。

键只取自 `CONECT`；OVITO 还会把足够近的原子连键，[`covalent_bonds`](../../analysis/visualization/rendering.md#molecules) 就是这样做的。

## 错误 { #errors }

以下情况在出错行引发 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)：晶胞参数或坐标不是数字、原子记录在坐标之前结束、无法判定元素的原子、`CONECT` 记录中出现不是序号的单词，以及指向模型中不存在的原子的键。

## 另见 { #see-also }

- [读写文件](../../structures/io.md)
- wwPDB 的 [PDB 格式](https://www.wwpdb.org/documentation/file-format)。

<!-- translated from 0e63138b3c01 -->

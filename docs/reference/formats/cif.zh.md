# CIF

`cif` 格式读取晶体学信息文件（Crystallographic Information File），即每个数据块的晶体：不对称单元中的原子位点经对称操作扩展到整个晶胞。扩展名为 `.cif` 的文件会被识别。MDAPY 读取 CIF 文件但不写出。

```python
from mdapy.io import read
from mdapy.transform import replicate
from mdapy.visualization import render

# 金红石 TiO2：两个位点和 P4_2/mnm 的十六个操作
text = """data_rutile
_cell_length_a 4.5937(2)
_cell_length_b 4.5937(2)
_cell_length_c 2.9587(1)
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 42/m n m'
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z' '-x, -y, z' '-y+1/2, x+1/2, z+1/2' 'y+1/2, -x+1/2, z+1/2'
'-x+1/2, y+1/2, -z+1/2' 'x+1/2, -y+1/2, -z+1/2' 'y, x, -z' '-y, -x, -z'
'-x, -y, -z' 'x, y, -z' 'y+1/2, -x+1/2, -z+1/2' '-y+1/2, x+1/2, -z+1/2'
'x+1/2, -y+1/2, z+1/2' '-x+1/2, y+1/2, z+1/2' '-y, -x, z' 'y, x, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ti1 Ti4+ 0 0 0
O1 O2- 0.30478 0.30478 0
"""
with open("rutile.cif", "w") as f:
    f.write(text)

rutile = read("rutile.cif")  # 2 个 Ti 和 4 个 O
render(
    replicate(rutile, (3, 3, 4)),
    "images/rutile.png",
    representation="ball_and_stick",
    bonds=2.1,
    view=(-0.2, -1.0, -0.35),
    width=600,
    height=600,
    legend=True,
)
```

![金红石](images/rutile.png)

*由上面的 CIF 读入并重复 3 × 3 × 4 次的金红石：钛（蓝灰色）位于氧（红色）八面体中。*

## 读取 { #reading }

| 条目 | 在 MDAPY 中 |
|---|---|
| `data_name` | 每个数据块一帧；`info["name"]` |
| `_cell_length_a`, `_b`, `_c`, `_cell_angle_alpha`, `_beta`, `_gamma` | `box.matrix`：a 沿 x，b 在 xy 平面内；各方向周期性；缺省角度为 90° |
| `_atom_site_fract_x`, `_y`, `_z`，或 `_atom_site_Cartn_x`, `_y`, `_z` | 位点的 `positions` |
| `_atom_site_type_symbol`，否则 `_atom_site_label` | `element`：电荷和数字之前的字母，如 `Fe2+` 的 `Fe` 或 `OW1` 的 `O`；`D` 以及作为类型符号的 `T` 读为氢，此时另有 `mass` 列给出同位素的质量 |
| `_space_group_symop_operation_xyz` 或 `_symmetry_equiv_pos_as_xyz` | 对称操作，如 `-x+1/2,y,z+1/2` |

每个位点经每个操作映射到晶胞内，分数坐标在 [0, 1)；特殊位置上的位点，其重合的像合为一个原子，取它们的平均位置：相距小于 0.01 Å 的像，以及相距不超过 0.5 Å 且差别不超出坐标末位数字所允许范围的像，例如 0.333, 0.667 绕位于 1/3, 2/3 的三次轴得到的三个像。若仍有原子相距小于 0.5 Å，则发出警告指明其位点：可能是坐标的位数太少，也可能是文件在对称操作之外又列出了整个晶胞的原子。原子按位点的顺序排列，同一位点的原子按操作的顺序排列。没有对称操作时按原样采用位点，除非文件指明了 P1 以外的空间群。

数字可带标准不确定度，如 `4.5937(2)`。标签名比较时不区分大小写，带点的 CIF 2 名称（如 `_cell.length_a`）按带 `_` 的名称读取。值可用 `'` 或 `"` 引起，或在以 `;` 开头的两行之间跨行；`#` 开始注释。其他条目读入后丢弃。占有率不保留：由不同原子部分占据的位点给出重叠的原子，读取时会发出警告。

没有类型符号时，像 `CA1` 这样的大写标签可能是钙，也可能是名为 A1 的碳原子。它按两个字母的元素（钙）读取，并发出警告指明这些标签。

## 错误 { #errors }

以下情况在出错行引发 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)：引号或文本字段未闭合、循环的值填不满其行、标签没有值、单词位置错误、文件没有数据块、数据块没有晶胞长度、晶胞体积为零、无法读取的数字、没有原子位点或元素、未知元素、只给出空间群名称（包括只有 Hall 符号）而没有其操作，以及不是 x、y、z 三个表达式的对称操作。

## 另见 { #see-also }

- [读写文件](../../structures/io.md)
- IUCr 的 [CIF 字典](https://www.iucr.org/resources/cif)。

<!-- translated from c7f618f56022 -->

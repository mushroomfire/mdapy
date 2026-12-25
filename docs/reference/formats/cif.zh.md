# CIF

MDAPY 读取晶体学信息文件（Crystallographic Information File，CIF），但不写出。CIF 只列出不对称单元中的原子位点和对称操作，MDAPY 用这些操作得到晶胞中的所有原子。扩展名为 `.cif` 时，`read` 会自动把文件识别为 `cif` 格式。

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

*金红石，由上面的 CIF 读入，并重复 3 × 3 × 4 次。钛（蓝灰色）位于氧（红色）八面体的中心。*

## 读取 { #reading }

| 条目 | 在 MDAPY 中 |
|---|---|
| `data_name` | 每个数据块一帧；`info["name"]` |
| `_cell_length_a`、`_b`、`_c`、`_cell_angle_alpha`、`_beta`、`_gamma` | `box.matrix`：a 沿 x，b 在 xy 平面内；各方向周期性；缺省角度为 90° |
| `_atom_site_fract_x`、`_y`、`_z`，或 `_atom_site_Cartn_x`、`_y`、`_z` | 位点的 `positions` |
| `_atom_site_type_symbol`，否则 `_atom_site_label` | `element`：电荷和数字之前的字母，如 `Fe2+` 的 `Fe` 或 `OW1` 的 `O`。`D` 以及作为类型符号的 `T` 读为氢 |
| `_space_group_symop_operation_xyz` 或 `_symmetry_equiv_pos_as_xyz` | 对称操作，如 `-x+1/2,y,z+1/2` |

**原子。** MDAPY 对每个位点施加每个对称操作，再把得到的像移入晶胞，使分数坐标落在 [0, 1) 内。原子按位点的顺序排列，同一位点的原子按操作的顺序排列。文件中没有对称操作时，直接采用列出的位点，但前提是文件没有用符号、编号或 Hall 符号指明空间群，或者空间群是 P1。

**特殊位置。** 位点处于特殊位置时，几个对称操作会把它移到同一处。MDAPY 把这些像合为一个原子，放在它们的平均位置。距离小于 0.01 Å 的像总是视为同一个原子。如果文件中坐标的位数很少，这些像可能离得更远，例如坐标为 0.333、0.667 的位点绕 1/3、2/3 处的三次轴得到的三个像。因此，相距不超过 0.5 Å 的像，只要差别没有超出坐标末位数字允许的范围，也会合并。如果合并后仍有原子相距小于 0.5 Å，`read` 会发出警告，并指出是哪些位点。这时可能是坐标的位数太少，也可能是文件除了对称操作，还列出了整个晶胞的原子。

**氘和氚。** 如果文件中有 `D` 或 `T`，体系还会有 `mass` 列，其中这些原子的质量是同位素的质量。

**没有类型符号的标签。** 如果文件没有类型符号，`CA1` 这样的大写标签可能指钙，也可能指名为 A1 的碳原子。MDAPY 把它读为两个字母的元素，这里是钙，并在警告中列出这类标签。

**占有率。** MDAPY 不保留占有率。如果不同的原子部分占据同一个位点，它们在体系中就会重叠，`read` 会对此发出警告。

**语法。** 数字可以带有标准不确定度，如 `4.5937(2)`。标签名不区分大小写，CIF 2 中带点的名称（如 `_cell.length_a`）与带 `_` 的名称相同。值可以用 `'` 或 `"` 括起来，也可以写成多行，放在两个以 `;` 开头的行之间。`#` 之后是注释。上表没有列出的条目，MDAPY 都会忽略。

## 错误 { #errors }

文件无法读取时，`read` 会抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)，并指出是哪一行。具体有下面几种情况：

- **语法：** 引号或文本字段没有结束，循环中的值填不满各行，标签没有值，或者某个词出现在不该出现的地方。
- **晶胞：** 文件没有数据块，数据块没有晶胞长度，晶胞体积为零，或者数字无法读取。
- **位点：** 没有原子位点或元素，两者的数目不同，或者元素未知。
- **对称性：** 文件指明了 P1 以外的空间群，却没有列出对称操作，或者某个操作不是由 x、y、z 的三个表达式组成。

## 另见 { #see-also }

- [读写文件](../../structures/io.md)
- IUCr 的 [CIF 字典](https://www.iucr.org/resources/cif)。

<!-- translated from 620004113319 -->

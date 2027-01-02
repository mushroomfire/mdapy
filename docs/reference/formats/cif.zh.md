# CIF

MDAPY 读写晶体学信息文件（Crystallographic Information File，CIF），包括磁性 CIF。CIF 通常只列出不对称单元中的原子位点和对称操作，MDAPY 用这些操作得到晶胞中的所有原子。扩展名为 `.cif` 或 `.mcif` 时，`read` 和 `write` 会自动把文件识别为 `cif` 格式。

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
| `_atom_site_label` | `site_label` 列 |
| `_atom_type_oxidation_number`，否则取类型符号的正负号，如 `Fe3+` | `charge` 列，即形式电荷 |
| `_atom_site_occupancy`，当有位点部分占据时 | `occupancy` 列 |
| `_atom_site_U_iso_or_equiv` 或 `_atom_site_B_iso_or_equiv` | `u_iso` 列，Å² |
| `_atom_site_aniso_U_11` ... `U_23`，或相应的 `B` 值 | `u_aniso` 列，笛卡尔张量，Å²，每个原子 9 个数；文件没有给出 `u_iso` 时，取张量迹的三分之一 |
| `_atom_site_disorder_group` | `disorder_group` 列，文本 |
| `_atom_site_moment.crystalaxis_x`、`_y`、`_z`，或 `.Cartn_x`、`_y`、`_z` | `magmoms` 列，笛卡尔分量，μB |

文件给出了相应条目时，才会有对应的列。写作 `.` 或 `?` 的未知值在 `u_iso` 和 `u_aniso` 中是 NaN。像的位移参数张量和磁矩会随对称操作一起旋转。`_atom_site_calc_flag` 为 `dum` 的位点是虚拟位点，读取时舍去并发出警告。

**原子。** MDAPY 对每个位点施加每个对称操作，再把得到的像移入晶胞，使分数坐标落在 [0, 1) 内。原子按位点的顺序排列，同一位点的原子按操作的顺序排列。

**用符号指明的空间群。** 有些文件指明了空间群，却没有列出对称操作。这时 MDAPY 从 [spglib](https://spglib.readthedocs.io) 的数据库中取对称操作，先按 Hall 符号查找，否则按 Hermann-Mauguin 符号查找。单斜群的简写符号（如 `P 21/c`）指 b 轴为唯一轴的设置。像 `F d -3 m` 这样有两种原点选择的符号，需要加上 `:1` 或 `:2`，MDAPY 不做猜测。对于 `R -3 c` 这样的菱方群，由晶胞判断是六方轴还是菱方轴，也可以用 `:H` 或 `:R` 指明。只有空间群编号时，无法知道坐标采用哪种设置，MDAPY 会拒绝这样的文件。没有指明空间群，或者空间群是 P1 的文件，按列出的内容读入。

**特殊位置。** 位点处于特殊位置时，几个对称操作会把它移到同一处。MDAPY 把这些像合为一个原子，放在它们的平均位置。距离小于 0.01 Å 的像总是视为同一个原子。如果文件中坐标的位数很少，这些像可能离得更远，例如坐标为 0.333、0.667 的位点绕 1/3、2/3 处的三次轴得到的三个像。因此，相距不超过 0.5 Å 的像，只要差别没有超出坐标末位数字允许的范围，也会合并。如果合并后仍有原子相距小于 0.5 Å，`read` 会发出警告，并指出是哪些位点。这时可能是坐标的位数太少，也可能是文件除了对称操作，还列出了整个晶胞的原子。

**氘和氚。** 如果文件中有 `D` 或 `T`，体系还会有 `mass` 列，其中这些原子的质量是同位素的质量。

**没有类型符号的标签。** 如果文件没有类型符号，`CA1` 这样的大写标签可能指钙，也可能指名为 A1 的碳原子。MDAPY 把它读为两个字母的元素，这里是钙，并在警告中列出这类标签。

**占有率和无序。** 如果不同的原子部分占据同一个位点，它们在体系中就会重叠，`read` 会对此发出警告。可以用 `occupancy` 和 `disorder_group` 列从中挑选，例如 `system.filter("occupancy > 0.5")`。

**语法。** 数字可以带有标准不确定度，如 `4.5937(2)`。标签名不区分大小写，CIF 2 中带点的名称（如 `_cell.length_a`）与带 `_` 的名称相同。值可以用 `'` 或 `"` 括起来，也可以写成多行，放在两个以 `;` 开头的行之间。`#` 之后是注释。上表没有列出的条目，MDAPY 都会忽略。每个含有原子位点的数据块是一帧，因此 `data_global` 这类只记录论文信息的数据块会跳过。

## 磁性 CIF { #magnetic }

磁性 CIF 在 `_space_group_symop_magn_operation.xyz` 中列出对称操作，每个操作以表示时间反演的 `+1` 或 `-1` 结尾，并在 `_space_group_symop_magn_centering.xyz` 中给出附加的平移。MDAPY 把这些操作施加到原子位置和磁矩上，磁矩是轴矢量。`crystalaxis` 分量沿晶格的单位矢量，`Cartn` 分量是笛卡尔分量。当同一个原子的各个像得到不同的磁矩时，MDAPY 取平均值并发出警告。球坐标形式的磁矩不能读取。只用符号给出磁空间群也不够，文件必须列出对称操作。

## 写出 { #writing }

`write` 把每个体系写成一个单独的数据块，数据块名取自 `info["name"]`。默认情况下，数据块的空间群是 P1，列出所有原子。使用 `symmetry=True` 时，由 spglib 找出空间群，数据块只列出不能由对称操作互相得到的原子，并写出对称操作。

```python
from mdapy.io import write

write("rutile_p1.cif", rutile)  # 全部六个原子
write("rutile_symmetry.cif", rutile, symmetry=True)  # 1 个 Ti 和 1 个 O
```

| 名称 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `symmetry` | bool | `False` | 写出空间群和不等价原子。 |
| `tolerance` | float64 | `1e-5` | spglib 判断两个原子互为对称像的距离，Å。 |

体系中有 `site_label`、`charge`、`occupancy`、`u_iso`、`u_aniso`、`disorder_group` 和 `magmoms` 列时，会写出这些列；质量为同位素质量的氢写作 `D` 或 `T`。重复的标签加上 `_2`、`_3` 等后缀，没有标签的原子按元素编号。磁矩写成沿晶格矢量的分量；数值形式的 `magmoms` 列按沿 z 方向的磁矩写出。电荷写成氧化数。

CIF 用晶胞的长度和角度描述周期性晶体，所以 MDAPY 会旋转盒子，使 a 沿 x、b 在 xy 平面内，矢量和张量随之旋转。左手系的晶胞会交换 b 和 c。盒子的原点不保留。

使用 `symmetry=True` 时，盒子必须是周期性的，晶胞最多含 2000 个原子，所有磁矩必须为零，并且 `u_aniso` 要符合对称性。只有当晶胞处于标准设置时才写出空间群符号；对称操作和编号总是写出。

## 错误 { #errors }

文件无法读取时，`read` 会抛出 [`FileFormatError`](../api/utilities.md#mdapy.errors.FileFormatError)，并指出是哪一行。具体有下面几种情况：

- **语法：** 引号或文本字段没有结束，循环中的值填不满各行，标签没有值，或者某个词出现在不该出现的地方。
- **晶胞：** 文件没有数据块，数据块没有晶胞长度，晶胞体积为零，或者数字无法读取。
- **位点：** 没有原子位点或元素，两者的数目不同，或者元素未知。
- **对称性：** 文件指明了 P1 以外的空间群，却没有列出对称操作，而且符号不足以确定这些操作；或者某个操作不是由 x、y、z 的三个表达式组成（磁性 CIF 还要有 `+1` 或 `-1`）。
- **其他循环：** 位移参数或磁矩指向不存在的位点、缺少某个分量，或者文件有磁矩和对称操作，却没有磁性对称操作。

没有元素符号时，`write` 抛出 [`MissingProperty`](../api/utilities.md#mdapy.errors.MissingProperty)。体系没有原子、某列有缺失值、标签含空格或引号，以及 `symmetry=True` 无法写出的情况，抛出 [`InvalidParameter`](../api/utilities.md#mdapy.errors.InvalidParameter)。

## 另见 { #see-also }

- [读写文件](../../structures/io.md)
- IUCr 的 [CIF 字典](https://www.iucr.org/resources/cif)。

<!-- translated from 214ac42b2f5e -->

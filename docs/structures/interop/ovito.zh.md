<!-- needs: ovito -->
# OVITO

`to_ovito` 把 `System` 转换成 OVITO 的数据集合（data collection），`from_ovito` 把数据集合转换成 `System`。两者都在 `mdapy.interop` 中。有了它们，就可以让体系经过 OVITO 流水线（pipeline）的各个修改器，再把结果作为列取回来。

```python
from ovito.modifiers import CommonNeighborAnalysisModifier
from ovito.pipeline import Pipeline, StaticSource
from mdapy.build import build_crystal
from mdapy.interop import from_ovito, to_ovito

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(5, 5, 5))
pipeline = Pipeline(source=StaticSource(data=to_ovito(crystal)))
pipeline.modifiers.append(CommonNeighborAnalysisModifier())
analyzed = from_ovito(pipeline.compute())
analyzed.table["structure"]  # 每个原子都是 1，即 fcc
analyzed.info["CommonNeighborAnalysis.counts.FCC"]  # 500
```

用同样的办法，MDAPY 可以使用 OVITO 能读取的任何文件：

<!-- skip-test -->
```python
from ovito.io import import_file

system = from_ovito(import_file("run.dump").compute(10))  # 第 10 帧
```

两个函数都需要 OVITO，可以用 `pip install ovito` 安装。

## 参数 { #parameters }

| 函数 | 参数 | 返回 |
|---|---|---|
| `to_ovito(system)` | 一个 `System` | 一个新的 `ovito.data.DataCollection` |
| `from_ovito(data)` | 一个 `ovito.data.DataCollection`，例如 `pipeline.compute()` | 一个新的 `System` |

结果是新的对象，修改它不会改变原来的对象。

## 结果 { #results }

| System | OVITO |
|---|---|
| `box` | 模拟晶胞，盒子矢量是它的各列，原点是第四列 |
| `box.pbc` | 晶胞的周期性边界条件 |
| `positions` | `Position` |
| `type`、`element`、`type_label` | `Particle Type`。类型取自 `type` 列。没有这一列时，元素按出现的先后顺序从 1 开始编号。类型的名称是元素或类型标签 |
| `velocities`、`forces`、`mass`、`charge` | `Velocity`、`Force`、`Mass`、`Charge` |
| `id`、`molecule`、`image` | `Particle Identifier`、`Molecule Identifier`、`Periodic Image` |
| `atomic_energies` | `Potential Energy` |
| 结构类型的列，例如 `cna_structure` | `Structure Type`，前提是体系只有一个这样的列。如果有好几个，它们保留各自的名称 |
| `csp`、`coordination`、`cluster` | `Centrosymmetry`、`Coordination`、`Cluster` |
| `ptm_rmsd`、`ptm_interatomic_distance`、`ptm_orientation` | `RMSD`、`Interatomic Distance`、`Orientation` |
| `shear_strain`、`volumetric_strain`、`d2min` | `Shear Strain`、`Volumetric Strain`、`Nonaffine Squared Displacement` |
| `voronoi_volume` | `Atomic Volume` |
| 其他数值列 | 同名的属性；`True` 和 `False`（例如 `movable` 中的）变成 1 和 0；张量（例如 `atomic_virials`）按行变成 9 个分量 |
| 拓扑 | 键、键角、二面角和反常二面角，带有类型和类型标签。每个键都记录第二个原子的哪个周期镜像离第一个原子最近 |
| `info` | 全局属性 |

`from_ovito` 从右往左读这张表，另外还有几点：

- **类型。** 粒子类型变成 `type` 列。如果所有类型的名称都是化学符号，还会给出 `element` 列。如果是别的名称，这些名称就变成 `type_label`。
- **结构类型。** 不论原来的列叫什么，`Structure Type` 总是变成 `structure` 列。
- **其他属性。** 它们变成列，列名用小写字母和下划线，例如 `Selection` 变成 `selection`。由字符串组成的属性会略去。
- **没有晶胞。** 没有模拟晶胞的粒子会得到一个包围它们的非周期性盒子。

OVITO 不假定任何单位，所以所有的值都保持 MDAPY 的单位。

## 错误 { #errors }

如果 `type` 列中的一个编号代表两种元素，`to_ovito` 会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)，因为 OVITO 的每个类型只有一个名称。这时可以改为转换 `system.drop("type")`，类型就按元素编号。

如果 `type` 中的一个编号代表两种元素，`to_ovito` 抛出 `InvalidParameter`，因为 OVITO 的每个类型只有一个名称。`system.drop("type")` 使类型按元素编号。

## 另见 { #see-also }

- [OVITO 的 Python 模块](https://docs.ovito.org/python/)。
- [MDAPY、OVITO 与 freud](../../performance/comparison.md)：三者共有的分析的耗时。

<!-- translated from fbab0c459e27 -->

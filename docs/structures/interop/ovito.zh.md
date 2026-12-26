<!-- needs: ovito -->
# OVITO

`mdapy.interop.to_ovito` 和 `from_ovito` 在 `System` 与 OVITO 数据集合（data collection）之间相互转换，使体系可以经过 OVITO pipeline 的修改器，并把结果作为列取回。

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

OVITO 能读的任何文件都可以这样变为 System：

<!-- skip-test -->
```python
from ovito.io import import_file

system = from_ovito(import_file("run.dump").compute(10))  # 第 10 帧
```

两者都需要 OVITO（`pip install ovito`）。

## 参数 { #parameters }

| 函数 | 参数 | 返回 |
|---|---|---|
| `to_ovito(system)` | 一个 `System` | 一个新的 `ovito.data.DataCollection` |
| `from_ovito(data)` | 一个 `ovito.data.DataCollection`，例如 `pipeline.compute()` | 一个新的 `System` |

## 结果 { #results }

| System | OVITO |
|---|---|
| `box` | 模拟晶胞，其矢量为各列，原点为第四列 |
| `box.pbc` | 晶胞的周期边界条件 |
| `positions` | `Position` |
| `type`、`element`、`type_label` | `Particle Type`：`type` 列，或按元素首次出现顺序从 1 编号的类型；元素或 type label 是类型的名称 |
| `velocities`、`forces`、`mass`、`charge` | `Velocity`、`Force`、`Mass`、`Charge` |
| `id`、`molecule`、`image` | `Particle Identifier`、`Molecule Identifier`、`Periodic Image` |
| `atomic_energies` | `Potential Energy` |
| 唯一的结构类型列，如 `cna_structure`；有多个时保留各自名称 | `Structure Type` |
| `csp`、`coordination`、`cluster` | `Centrosymmetry`、`Coordination`、`Cluster` |
| `ptm_rmsd`、`ptm_interatomic_distance`、`ptm_orientation` | `RMSD`、`Interatomic Distance`、`Orientation` |
| `shear_strain`、`volumetric_strain`、`d2min` | `Shear Strain`、`Volumetric Strain`、`Nonaffine Squared Displacement` |
| `voronoi_volume` | `Atomic Volume` |
| 其他数值列 | 同名属性；`movable` 为 0 和 1；张量（例如 `atomic_virials`）按行展开为 9 个分量 |
| 拓扑 | 键、键角、二面角和反常二面角，带各自的类型和 type label；每个键记录其第二个原子离第一个最近的周期镜像 |
| `info` | 全局属性 |

`from_ovito` 总是给出 `type` 列，当类型名是化学符号时带 `element`，是其他名称时带 `type_label`。其他属性变为以其名称命名的列（小写并以下划线连接），例如 `Selection` 变为 `selection`；字符串属性略去。两个方向上的数值都保持 MDAPY 的单位；OVITO 自身不假定任何单位。

如果 `type` 中的一个编号代表两种元素，`to_ovito` 抛出 `InvalidParameter`，因为 OVITO 的每个类型只有一个名称。`system.drop("type")` 使类型按元素编号。

## 另见 { #see-also }

- [OVITO 的 Python 模块](https://docs.ovito.org/python/)。
- [MDAPY、OVITO 与 freud](../../performance/comparison.md)：三者共有的分析的耗时。

<!-- translated from 1216a164b9b9 -->

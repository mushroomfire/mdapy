<!-- needs: freud -->
# freud

`mdapy.interop.to_freud` 给出 freud 的分析所接受的盒子和点，`from_freud` 用它们生成 `System`。

```python
import freud
from mdapy.build import build_crystal
from mdapy.interop import from_freud, to_freud

crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 6))
box, points = to_freud(crystal)
rdf = freud.density.RDF(bins=100, r_max=6.0).compute((box, points))
rdf.bin_centers[rdf.rdf.argmax()]  # 2.55 Å，最近邻
q6 = freud.order.Steinhardt(6).compute((box, points), {"num_neighbors": 12})
q6.particle_order[0]  # 0.575，fcc 的 q6
back = from_freud(box, points)
```

两者都需要 freud（`pip install freud-analysis`）。

## 参数 { #parameters }

| 函数 | 参数 | 返回 |
|---|---|---|
| `to_freud(system)` | 一个 `System`，盒子为右手系且每个方向周期 | 一个 `freud.box.Box` 和 (N, 3) float32 的点 |
| `from_freud(box, points)` | 一个三维 `freud.box.Box` 和 (N, 3) 的点 | 一个新的 `System` |

## 结果 { #results }

freud 保存的盒子第一个矢量沿 x、第二个在 xy 平面内、以原点为中心，点用单精度。`to_freud` 给出这个盒子（形状与体系的盒子相同）以及其中的原子：它们的分数坐标相同，已移入盒中。其他取向的体系，盒子和原子一起旋转，因此距离和角度不变。

`from_freud` 给出带 freud 矢量的盒子，原点位于以原点为中心的盒子的角点上，周期性取自 freud 盒子。

!!! warning "同一进程中的 freud 与 OVITO 或 LAMMPS"
    freud、OVITO 和 LAMMPS 的 VORONOI 包各自都带有 Voronoi 库 voro++。freud 3.6.1 与 OVITO 3.18.0 在同一进程中时，后导入者的 Voronoi 划分会崩溃或永不结束；freud 与 LAMMPS 在同一进程中时，LAMMPS 的 `compute voronoi/atom` 会崩溃。应在不同进程中运行它们；对 freud 和 OVITO，也可以先导入你需要其 Voronoi 划分的那一个。

## 错误 { #errors }

盒子不是每个方向都周期（因为 freud 只在这样的盒子中查找近邻），或盒子为左手系时，`to_freud` 抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)；对二维盒子，`from_freud` 抛出该异常。

## 另见 { #see-also }

- freud 的 [boxes](https://freud.readthedocs.io/en/latest/modules/box.html)。
- [MDAPY、OVITO 与 freud](../../performance/comparison.md)：三者共有的分析的耗时。

<!-- translated from 68737fe6f978 -->

<!-- needs: freud -->
# freud

`to_freud` 把 `System` 转换成 freud 的分析所用的盒子和点，`from_freud` 把 freud 的盒子和点转换成 `System`。两者都在 `mdapy.interop` 中。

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

两个函数都需要 freud，可以用 `pip install freud-analysis` 安装。

## 参数 { #parameters }

| 函数 | 参数 | 返回 |
|---|---|---|
| `to_freud(system)` | 一个 `System`，它的盒子是右手系，在每个方向上都是周期性的 | 一个 `freud.box.Box` 和 (N, 3) float32 的点 |
| `from_freud(box, points)` | 一个三维的 `freud.box.Box` 和 (N, 3) 的点 | 一个新的 `System` |

## 结果 { #results }

freud 的盒子以原点为中心，第一个盒子矢量沿 x，第二个在 xy 平面内；点以单精度存储。

`to_freud` 返回这种取向的盒子，形状与体系的盒子相同。原子会移进盒子里，分数坐标保持不变。如果体系的盒子是别的取向，盒子和原子就一起旋转，所以距离和角度不变。

`from_freud` 返回一个体系，它的盒子矢量和周期性与 freud 盒子的相同。盒子的原点取在 freud 盒子的角点，所以各点的坐标不变。这个体系只有位置，因为 freud 不知道元素和其他列。

!!! warning "在同一个进程中使用 freud 和 OVITO 或 LAMMPS"
    freud、OVITO 和 LAMMPS 的 VORONOI 包各自带有一份 Voronoi 库 voro++，在同一个进程中，这几份库会互相干扰。用 freud 3.6.1 和 OVITO 3.18.0 时，后导入的那个包做 Voronoi 剖分会崩溃，或者永远不结束。用 freud 和 LAMMPS 时，LAMMPS 的 `compute voronoi/atom` 会崩溃。请在不同的进程中运行它们。对于 freud 和 OVITO，也可以先导入需要做 Voronoi 剖分的那个包。

## 错误 { #errors }

两个函数都会抛出 [`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)：

- `to_freud`：盒子不是在每个方向上都是周期性的，因为 freud 只在周期性盒子中查找近邻；或者盒子是左手系；
- `from_freud`：盒子是二维的。

## 另见 { #see-also }

- freud 的[盒子](https://freud.readthedocs.io/en/latest/modules/box.html)。
- [MDAPY、OVITO 与 freud](../../performance/comparison.md)比较三者共有的分析的速度。

<!-- translated from f291d5d50468 -->

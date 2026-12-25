# 晶界

`build_bicrystal` 在周期性盒子里放入立方或六方晶体的两个晶粒，两者之间是选定的晶界。晶界有两种选法：

- **立方晶体。** `GrainBoundary` 描述两个晶粒有一部分格点重合的晶界。`coincidence_boundaries` 列出某个旋转轴的这类晶界。
- **六方晶体。** `TwinBoundary` 用晶面描述孪晶界。

原子按两块完美晶体的位置放置。要找能量最低的结构，见[晶界能](../../properties/grain-boundary-energy.md)。

```python
from mdapy.build import (
    GrainBoundary,
    build_bicrystal,
    build_crystal,
    coincidence_boundaries,
)

for boundary in coincidence_boundaries((0, 0, 1), max_sigma=13):
    print(boundary.sigma, round(boundary.angle, 2), boundary.plane, boundary.kind)
# 5 36.87 (3, 1, 0) symmetric tilt
# 5 53.13 (2, 1, 0) symmetric tilt
# 5 36.87 (0, 0, 1) twist
# 13 22.62 (5, 1, 0) symmetric tilt
# 13 67.38 (3, 2, 0) symmetric tilt
# 13 22.62 (0, 0, 1) twist

copper = build_crystal("fcc", 3.615, elements="Cu")
tilt = GrainBoundary((0, 0, 1), 5, (3, 1, 0))
bicrystal = build_bicrystal(copper, tilt, thickness=20, repeat=(2, 4))
bicrystal.table["grain"]  # 0 或 1，每个原子所属的晶粒
```

晶界垂直于 z。下一个例子从侧面沿旋转轴画出这个倾转晶界，再构建一个扭转晶界，画出在那里相接的两层原子面，沿 z 方向看：

```python
import numpy as np
from mdapy.visualization import render, write_png

twist = GrainBoundary((0, 0, 1), 5, (0, 0, 1))
turned = build_bicrystal(copper, twist, thickness=20, repeat=(5, 5))
grain, z = np.asarray(turned["grain"]), turned["positions"][:, 2]
middle = (z[grain == 0].max() + z[grain == 1].min()) / 2
size = {"width": 600, "height": 600, "color": "grain", "colormap": "labels"}
from_the_side = render(bicrystal, view="right", **size)
from_above = render(
    turned, atoms=np.abs(z - middle) < 1.5, view="top", radius=0.6, box=False, **size
)
write_png("images/grain-boundaries.png", np.hstack([from_the_side, from_above]))
```

![一个倾转晶界和一个扭转晶界](images/grain-boundaries.png)

*左：铜的对称倾转晶界 Σ5 (310)，刚构建好，还没有弛豫，沿 [001] 方向看。右：在扭转晶界 Σ5 (001) 处相接的两层原子面。*

## 六方晶体的孪晶 { #twins-of-hexagonal-crystals }

在镁、钛、锆这样的六方晶体中，`TwinBoundary` 只需要给出晶面 (hkil)：两个晶粒关于这个面互为镜像。

```python
from mdapy.build import TwinBoundary

magnesium = build_crystal("hcp", 3.209, c=5.211, elements="Mg")
planes = [(1, 0, -1, 2), (1, 1, -2, 1), (1, 0, -1, 1), (1, 1, -2, 2)]
size = {"width": 400, "height": 500, "color": "grain", "colormap": "labels"}
write_png(
    "images/twin-boundaries.png",
    np.hstack(
        [
            render(
                build_bicrystal(
                    magnesium, TwinBoundary(p), thickness=15, repeat=(2, 3)
                ),
                view="right",
                **size,
            )
            for p in planes
        ]
    ),
)
```

![镁的四种孪晶](images/twin-boundaries.png)

*刚构建好的镁的孪晶界 {10-12}、{11-21}、{10-11} 和 {11-22}，沿两个晶粒共有的方向看。*

`TwinBoundary` 接受晶面的四个指数。除了 (0001)、{10-10} 和 {11-20}，任何晶面都可以；晶体关于这三种面本来就是自己的镜像。不论 c/a 是多少，这个面都与两个晶粒匹配，所以两个晶粒都没有应变。如果 l = 0，晶界就是绕 [0001] 的对称倾转晶界，例如 (2, 1, -3, 0)。

晶体必须有反演中心，而纤锌矿没有。六方晶体的扭转晶界和非对称晶界不支持，晶面指数为无理数的孪晶也不支持。

## 立方晶体的哪种晶界 { #which-boundary-of-a-cubic-crystal }

`GrainBoundary` 由从一个晶粒到另一个晶粒的旋转和晶界所在的面给出：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `axis` | 3 个 int32 | | | 旋转轴 [hkl]，在两个晶粒中相同 |
| `sigma` | int32 | | | 每 `sigma` 个格点中有一个同时属于两个晶粒；是奇数，最小为 3 |
| `plane` | 3 个 int32 | | | 晶界面 (hkl)，以第一个晶粒的坐标轴为准 |
| `angle` | float64 | 见下 | 度 | 旋转的角度，精确到 0.01 |

同一个轴和同一个 `sigma` 可能对应几个角度。如果不给 `angle`，MDAPY 取使晶界对称的角度。如果这个面不可能有对称的晶界，就取最小的角度。

`GrainBoundary` 还有这些属性：

| 属性 | 类型 | 含义 |
|---|---|---|
| `other_plane` | 3 个 int32 | 以第二个晶粒的坐标轴表示的晶界面 |
| `kind` | str | 轴在晶界面内时是 `"symmetric tilt"` 或 `"asymmetric tilt"`，轴垂直于晶界面时是 `"twist"`，其余是 `"mixed"` |
| `rotation` | (3, 3) float64 | 第二个晶粒的方向 v，用第一个晶粒的坐标轴表示就是 `rotation @ v` |

`coincidence_boundaries(axis, *, max_sigma=30)` 返回一个元组，包含绕某个轴的对称倾转晶界和扭转晶界，按 `sigma` 排序。如果几个晶界因立方对称性而等价，列表中只有其中一个。非对称晶界和混合晶界不在列表中。要构建这样的晶界，就给出它的面，例如 `GrainBoundary((0, 0, 1), 5, (1, 0, 0))`。

## 参数 { #parameters }

`build_bicrystal(crystal, boundary, *, thickness=30.0, repeat=(1, 1), translation=(0, 0), removed=0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 周期性晶胞，其中可以有任意原子。对于 `GrainBoundary`，它是立方晶胞，矢量沿 x、y 和 z，例如 fcc、bcc、金刚石、岩盐结构或有序合金。对于 `TwinBoundary`，它是六方晶胞，与 `build_crystal` 构建的一样，a 沿 x，c 沿 z |
| `boundary` | `GrainBoundary` 或 `TwinBoundary` | | | 晶界 |
| `thickness` | float64 | `30.0` | Å | 每个晶粒的厚度，取整到整数个晶面 |
| `repeat` | 2 个 int32 | `(1, 1)` | | 沿前两个盒子矢量的晶界周期数 |
| `translation` | (2,) float64 | `(0, 0)` | Å | 第二个晶粒沿 x 和 y 的平移 |
| `removed` | int32 | `0` | | 每个晶界处要删除的原子数。每次把最近的两个原子换成它们中点处的一个原子 |

## 结果 { #results }

原子带有 `grain` 列。第一个晶粒从 z = 0 开始，值为 0；它上方的第二个晶粒，值为 1。

**盒子。** 前两个盒子矢量是晶界的最短周期乘以 `repeat`。第一个矢量沿 x。在倾转晶界中，如果沿旋转轴的周期是最短的两个周期之一，第一个矢量就沿旋转轴，[001] 和 [110] 就是这样。

**第二个晶界。** 盒子是周期性的，所以含有两个晶界。如果晶体有反演中心，那么不论 `translation` 是多少，两个晶界都等价；为此，第三个盒子矢量是倾斜的。如果没有反演中心，例如闪锌矿，两个晶界一般不同。有些晶界甚至是这样：一个晶界处相接的是同一种元素的原子，另一个晶界处相接的则是另一种元素的原子。

**其他列。** 双晶保留晶体的元素、质量、类型、电荷等列。这些列不同的原子算作不同种类的原子。它不保留 `id`、`molecule`、`image` 和速度，也不保留 `minimize` 留在原子上的力、能量和维里。

**弛豫。** 刚构建好的晶界处，原子常常靠得很近。在计算其他量之前，先用 `minimize(system, calculator, cell="c")` 弛豫晶界。

## 错误 { #errors }

遇到下面的情况，这些函数和类会抛出 `InvalidParameter`。

对于 `GrainBoundary`：

- `sigma` 是偶数或小于 3，或者绕这个轴没有哪个旋转具有这个 `sigma`；
- `angle` 不是这个 `sigma` 的任何一个角度；
- 轴或面不是三个整数，或者为零。

对于 `TwinBoundary`：

- 面不是四个整数，或者 h + k + i 不为零；
- 晶体关于这个面是自己的镜像。

对于 `build_bicrystal`：

- 晶体不是这种晶界所需的周期性立方或六方晶胞；
- 晶体没有反演中心，而晶界是 `TwinBoundary`；
- `thickness` 不为正，`repeat` 不是两个正整数，或者 `translation` 不是两个数；
- `removed` 为负，或者大到晶界附近一个原子也不剩；
- `removed` 用于含有几种原子的晶体、没有反演中心的晶体，或者太薄的晶粒。

## 定义 { #definition }

绕轴 $\mathbf u$ 旋转 $\theta$，轴的三个整数没有公因子。满足下式时，立方晶格有一部分与自身重合：

$$
\tan\frac{\theta}{2} = \frac{n}{m}\,|\mathbf u|
$$

其中整数 $m$ 和 $n$ 没有公因子。两个晶粒共有的格点构成重合位置点阵。它的晶胞与晶体的晶胞之比是 $\Sigma$，即 $m^2 + n^2 |\mathbf u|^2$ 的奇数部分（[Ranganathan (1966)](../../reference/references.md#ranganathan1966)）。

在六方晶体中，第二个晶粒由第一个晶粒绕晶面法向旋转 180° 得到。因为晶体有反演中心，转过的晶粒就是第一个晶粒关于这个面的镜像。因此，不论 c/a 是多少，面内的每个晶格矢量都同时属于两个晶粒。

## 另见 { #see-also }

- [晶界能](../../properties/grain-boundary-energy.md)寻找能量最低的结构。
- [多晶与孪晶](polycrystals.md)构建任意取向的晶粒。

<!-- translated from 94afcd177d35 -->

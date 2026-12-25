# 晶界

`build_bicrystal` 把立方或六方晶体的两个晶粒放进周期盒子，之间是选定的晶界；`coincidence_boundaries` 列出立方晶体中绕某个轴、两晶粒晶格部分重合的晶界，`TwinBoundary` 指定六方晶体的这类晶界。[晶界能](../../properties/grain-boundary-energy.md)寻找晶界能量最低的结构。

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
bicrystal.table["grain"]  # 0 或 1，即每个原子所属的晶粒
```

晶界垂直于 z。左图沿晶界轴观察，右图是在扭转晶界处相接的两层原子面，沿 z 观察：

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

*左：铜的对称倾转晶界 Σ5 (310)，构建后弛豫之前，沿 [001] 观察。右：在扭转晶界 Σ5 (001) 处相接的两层原子面。*

## 六方晶体的孪晶 { #twins-of-hexagonal-crystals }

在镁、钛或锆这样的六方晶体中，`TwinBoundary` 只由其晶面 (hkil) 给出：两个晶粒在该面内互为镜像。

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

*镁的孪晶界 {10-12}、{11-21}、{10-11} 和 {11-22}，构建后的状态，沿两个晶粒共有的方向观察。*

该面可以是任意面，晶体本身就在其中互为镜像的那些面除外：(0001)、{10-10} 和 {11-20}。无论 c/a 比值如何，它都与两个晶粒匹配，因此两者都不产生应变。l = 0 时晶界是绕 [0001] 的对称倾转晶界，如 (2, 1, -3, 0)。晶体需要有反演中心，纤锌矿没有。不支持六方晶体的扭转晶界和非对称晶界，也不支持晶面指数为无理数的孪晶。

## 立方晶体的哪种晶界 { #which-boundary-of-a-cubic-crystal }

`GrainBoundary` 由从一个晶粒到另一个晶粒的旋转和晶界面给出：

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `axis` | 3 个 int32 | | | 旋转轴 [hkl]，两个晶粒中相同 |
| `sigma` | int32 | | | 每 `sigma` 个格点中有一个同时属于两个晶粒；奇数，从 3 起 |
| `plane` | 3 个 int32 | | | 晶界面 (hkl)，在第一个晶粒的坐标轴下 |
| `angle` | float64 | 见下 | 度 | 旋转角，精度 0.01 |

同一个轴和 `sigma` 可以有几个角度。不给 `angle` 时，若晶界面允许，取对称晶界，否则取角度最小者。它还有

| 属性 | 类型 | 含义 |
|---|---|---|
| `other_plane` | 3 个 int32 | 在第二个晶粒坐标轴下的晶界面 |
| `kind` | str | 轴在晶界面内时为 `"symmetric tilt"` 或 `"asymmetric tilt"`，轴垂直于晶界面时为 `"twist"`，否则为 `"mixed"` |
| `rotation` | (3, 3) float64 | 第二个晶粒的方向 v 在第一个晶粒坐标轴下为 `rotation @ v` |

`coincidence_boundaries(axis, *, max_sigma=30)` 以元组给出某个轴的对称倾转晶界和扭转晶界，按 `sigma` 排序，立方对称性使之等价的每一组只给一个。列表中不含非对称和混合晶界；用晶界面给出它们，如 `GrainBoundary((0, 0, 1), 5, (1, 0, 0))`。

## 参数 { #parameters }

`build_bicrystal(crystal, boundary, *, thickness=30.0, repeat=(1, 1), translation=(0, 0), removed=0)`

| 名称 | 类型 | 默认值 | 单位 | 含义 |
|---|---|---|---|---|
| `crystal` | `System` | | | 含任意原子的晶胞：立方晶胞，其矢量沿 x、y、z（fcc、bcc、金刚石、岩盐、有序合金），对 `TwinBoundary` 则为 `build_crystal` 生成的六方晶胞，a 沿 x、c 沿 z |
| `boundary` | `GrainBoundary` 或 `TwinBoundary` | | | 晶界 |
| `thickness` | float64 | `30.0` | Å | 每个晶粒的厚度，取整到整数个晶面 |
| `repeat` | 2 个 int32 | `(1, 1)` | | 沿前两个盒子矢量的晶界周期数 |
| `translation` | (2,) float64 | `(0, 0)` | Å | 第二个晶粒沿 x 和 y 的平移 |
| `removed` | int32 | `0` | | 每个晶界处删除的原子数：每次把最近的两个原子合成一个，放在两者中间 |

晶体的其他列（如电荷）保留，这些列不同的原子算作不同的种类。`minimize` 留在原子上的力、能量和维里不保留。

## 结果 { #results }

原子带有 `grain` 列，从 z = 0 起为 0，其上方为 1。前两个盒子矢量是晶界的最短周期，第一个沿 x；对倾转晶界，它沿旋转轴。

周期盒子中含两个晶界。晶体有反演中心时，对任意 `translation` 两者都相同：第三个盒子矢量为此倾斜。没有反演中心时（如闪锌矿），两者不同：它们以不同的原子结束。构建后晶界处的原子常常非常接近，因此在做任何其他事情之前应先用 `minimize(system, calculator, cell="c")` 弛豫。

## 错误 { #errors }

下列情况抛出 `InvalidParameter`：`sigma` 为偶数或小于 3；绕该轴的任何旋转都得不到该值；不属于该晶界的 `angle`；轴或晶界面不是三个整数或为零；孪晶面不是四个指数或 h + k + i 不为零；晶体在其中本身互为镜像的孪晶面；给 `TwinBoundary` 的晶体没有反演中心；晶体不是该晶界所需的周期立方或六方晶胞；厚度不为正；以及对含几种原子或没有反演中心的晶体给 `removed`，或晶粒太薄无法删除。

## 定义 { #definition }

绕轴 $\mathbf u$（无公因子的整数）旋转 $\theta$，当

$$
\tan\frac{\theta}{2} = \frac{n}{m}\,|\mathbf u|
$$

（$m$、$n$ 为整数）时，立方晶格部分地与自身重合。重合的格点构成重合位置点阵，$\Sigma$（即 $m^2 + n^2 |\mathbf u|^2$ 的奇数部分）是其晶胞与晶体晶胞的体积比（[Ranganathan 1966](../../reference/references.md#ranganathan1966)）。

在六方晶体中，第二个晶粒是第一个晶粒绕晶界面法向旋转 180° 得到的。由于晶体有反演中心，它就是第一个晶粒在该面中的镜像，无论 c/a 比值如何，面内每个晶格矢量都是两个晶粒共有的。

## 另见 { #see-also }

- [晶界能](../../properties/grain-boundary-energy.md)。
- [多晶与孪晶](polycrystals.md)，用于任意取向的晶粒。

<!-- translated from a4032c9fcc80 -->

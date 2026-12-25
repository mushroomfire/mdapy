# 穿越晶体的视频

[`render`](../analysis/visualization/rendering.md) 得到的图片是 NumPy 数组，图片中的一切都可以逐张改变。因此用一个循环就能制作视频。

本页的视频一步步展示一个纳米孪晶铜多晶。开始时是单纯的金属，然后依次显示它的晶粒、穿过晶粒的切片和每个原子的结构。接着，一个平面扫过并移除 fcc 原子。相机飞入晶体，沿两个孪晶面之间的通道飞行，再从侧面飞出。最后，相机绕剩下的原子旋转，同时晶体恢复原样。

<video controls loop muted playsinline preload="metadata" style="width: 100%">
  <source src="../images/movie.mp4" type="video/mp4">
</video>

*完整视频。从约 6 秒起，颜色表示[共近邻分析](../analysis/cna.md)得到的结构：fcc 原子为蓝色，孪晶面（hcp）为红色，晶界为白色。最后一秒，原子又变回铜的颜色。*

## 晶体 { #the-crystal }

晶体在 100 Å 的盒子中有六个晶粒。每个晶粒由厚六个原子面的孪晶片层组成。下面的代码构建它，并求出每个原子的结构：

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal, twin_lamellae
from mdapy.identify import CommonNeighborAnalysis

layers = build_crystal(
    "fcc", 3.615, elements="Cu", orientation=[(1, 1, -2), (-1, 1, 0), (1, 1, 1)]
)
grains = build_polycrystal(twin_lamellae(layers, 6), mp.Box(100.0), 6, seed=4)
structures = CommonNeighborAnalysis().compute(grains)
print(len(grains))
```

```text
82140
```

相对于视频的尺寸，体系要小一些，使每个原子覆盖许多像素。这里从外面看，一个原子约宽 15 个像素。只有几个像素的原子看起来模糊，还会带来第二个问题：在透视相机下，不同深度的原子行相互干涉，相机转动时会有大片明暗相间的环纹扫过晶体。

## 通道 { #the-channel }

相机在两个孪晶面之间飞行。代码从离盒子中心最近的孪晶原子出发，它决定了所用的晶粒和孪晶面。孪晶面的法向，是这个原子周围的原子分布范围最小的方向。飞行沿孪晶面上的原子分布范围最大的方向进行，因为这样路程最长。下一个孪晶面在六个原子面之外。

```python
positions = grains["positions"]
middle = np.full(3, 50.0)
crystal = structures.structure == 1
twins = structures.structure == 2

nearest = np.flatnonzero(twins)[
    np.linalg.norm(positions[twins] - middle, axis=1).argmin()
]
grain = twins & (np.asarray(grains["grain"]) == grains["grain"][nearest])
around_it = grain & (np.linalg.norm(positions - positions[nearest], axis=1) < 10.0)
center = positions[around_it].mean(axis=0)
normal = np.linalg.svd(positions[around_it] - center)[2][2]
plane = grain & (np.abs((positions - center) @ normal) < 1.0)
plane_center = positions[plane].mean(axis=0)
ahead = np.linalg.svd(positions[plane] - plane_center)[2][0]
normal = normal if normal[2] > 0 else -normal  # 画面中朝上
ahead = ahead if ahead[2] < 0 else -ahead  # 从上方进入

gap = 6 * 3.615 / np.sqrt(3)
next_plane = np.abs((positions[grain] - center) @ normal - gap) < 1.0
channel = plane_center + normal * gap / 2 * (1 if next_plane.any() else -1)
reach = (positions[plane] - plane_center) @ ahead
```

## 相机的路径 { #the-path-of-the-camera }

相机按一张表运动。表的每一行给出时刻、相机的位置、它注视的点、画面中朝上的方向和视角。飞入时视角增大到 78°，飞出时减小。`spline` 通过表中各点画出一条光滑曲线。

最初几秒，相机缓慢绕行，直到正对通道，使飞入的路线几乎是直的。飞行之后，相机绕晶体转将近一整圈，回到视频开始时的位置，因此视频循环播放时看不到跳变。

```python
SECONDS = 21.5
ORBIT = 16.5  # 最后一圈开始的秒数
UP = np.array([0.0, 0.0, 1.0])


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def on_circle(angle, distance=345.0):
    """The point at this angle of a circle around the box, looking at the middle."""
    look = np.array([np.cos(angle), np.sin(angle), -0.42])
    return middle - look / np.linalg.norm(look) * distance


def spline(times, values, t):
    """A smooth curve through the values at the times, at the time t."""
    times, values = np.asarray(times), np.asarray(values, dtype=float)
    k = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)

    def slope(i):
        a, b = max(i - 1, 0), min(i + 1, len(times) - 1)
        return (values[b] - values[a]) / (times[b] - times[a])

    h = times[k + 1] - times[k]
    s = (t - times[k]) / h
    return (
        (2 * s**3 - 3 * s**2 + 1) * values[k]
        + (s**3 - 2 * s**2 + s) * h * slope(k)
        + (-2 * s**3 + 3 * s**2) * values[k + 1]
        + (s**3 - s**2) * h * slope(k + 1)
    )


side = np.cross(normal, ahead) / np.linalg.norm(np.cross(normal, ahead))
side = side if side @ (middle - channel) < 0 else -side  # 远离中心的一侧
stop = channel + ahead * reach.max() * 0.45
leave = stop + side * 60 + UP * 12
outside = middle + (leave - middle) / np.linalg.norm(leave - middle) * 210
leaving = np.arctan2(*(middle - outside)[1::-1])
first, last = leaving - 0.35, leaving - 0.35 + 2 * np.pi
into = channel + ahead * reach.min() * 0.35

before = channel - ahead * 150
facing = np.arctan2(*(middle - before)[1::-1])
turning = (facing - first + np.pi) % (2 * np.pi) - np.pi  # 走较短的方向


def early(part, distance=345.0):
    """On the circle, this part of the way to facing the channel."""
    return on_circle(first + turning * part, distance)


# 秒数、眼睛位置、注视点、朝上方向、竖直视角（度）
TABLE = [
    (0.0, early(0.0), middle, UP, 30),
    (2.0, early(0.2), middle, UP, 30),
    (4.4, early(0.5), middle, UP, 30),
    (6.4, early(0.8, 335.0), middle, UP, 30),
    (7.6, early(1.0, 280.0), 0.7 * middle + 0.3 * channel, UP, 31),
    (8.6, before, channel, 0.6 * normal + 0.4 * UP, 38),
    (9.6, channel + ahead * (reach.min() - 14), channel, normal, 68),
    (11.1, into, into + ahead * 30, normal, 78),
    (12.8, stop, stop + ahead * 30, normal, 78),
    (
        14.0,
        stop + side * 22 - ahead * 4,
        0.75 * (stop + ahead * 14) + 0.25 * middle,
        normal,
        70,
    ),
    (14.9, leave, middle, UP, 55),
    (15.7, outside, middle, UP, 40),
    (ORBIT, on_circle(leaving), middle, UP, 30),
]


def camera(seconds):
    if seconds >= ORBIT:
        angle = leaving + (last - leaving) * ease((seconds - ORBIT) / (SECONDS - ORBIT))
        return on_circle(angle), middle, UP, 30.0
    times = [row[0] for row in TABLE]
    return [spline(times, [row[i] for row in TABLE], seconds) for i in (1, 2, 3, 4)]
```

## 单帧 { #one-frame }

一个以帧号为参数的函数包含所有变化的内容：

- `colors` 开始时是元素的颜色，然后变为每个晶粒一种颜色，再变为结构的颜色，最后回到元素的颜色。颜色是来自 [`atom_colors`](../analysis/visualization/colors.md) 的普通数组，因此可以从一种渐变到另一种。
- `sliced` 标记一个平面前方的原子，这个平面移进来，然后退回。平面的法向与朝向相机的方向成 55°。从侧面看，盒子仍框在原子周围，能清楚看出原子是被切开的。如果切面正对相机，看起来就像晶体的另一个表面。
- `gone` 标记一个平面后方的 fcc 原子，这个平面扫过晶体，之后又扫回。
- `radius` 使靠近相机的原子逐渐缩小直到消失。否则，原子会占满画面，然后突然消失。
- `focus` 和 `span` 决定相机的位置。相机与焦点的距离，正好使它在当前视角下显示给定的跨度，这里为 20 Å。
- `box` 在相机靠近盒子的边时隐藏这些边，因为它们看起来会像粗大的条。

晶体内部的光照是难点。`bright` 样式按原子能看到多少天空来决定它的明暗，而两个面之间的通道中的原子看不到天空。`ao_distance` 默认没有上限，因此内部的一切都会是黑的。所以当相机靠近原子时，代码减小 `ao_distance`，使只有最近的原子相互遮蔽，并去掉阴影。

这个变化要缓慢进行。这里在飞行的前后各用 5 秒。距离按对数标度变化，因为它的效果并不均匀。如果变化用时不到一秒，就能看到晶体在飞入途中突然变亮。

```python
from mdapy.visualization import (
    atom_colors,
    atom_radii,
    color_by_type,
    render,
    write_png,
)

copper = atom_colors(grains)
by_grain = atom_colors(color_by_type(grains, "grain"))
by_structure = atom_colors(grains, structures)
radii = atom_radii(grains)

FRAMES = round(30 * SECONDS)
sweep = np.array([1.0, 0.6, 0.35]) / np.linalg.norm([1.0, 0.6, 0.35])
along = (positions - middle) @ sweep
furthest = 1.02 * np.abs(along).max()

toward = np.arctan2(*(early(0.5) - middle)[1::-1]) + np.radians(55.0)
depth = (positions - middle) @ np.array([np.cos(toward), np.sin(toward), 0.0])
front = 1.02 * depth.max()


def frame(k, **options):
    seconds = k / 30
    eye, target, up, fov = camera(seconds)
    look = (target - eye) / np.linalg.norm(target - eye)

    colors = copper + ease((seconds - 1.6) / 0.7) * (by_grain - copper)
    colors = colors + ease((seconds - 5.6) / 0.6) * (by_structure - colors)
    colors = colors + ease((seconds - 20.8) / 0.7) * (copper - colors)

    cut = ease((seconds - 3.1) / 1.0) - ease((seconds - 4.7) / 0.9)
    sliced = depth > front - cut * (front + 8.0)

    wipe = ease((seconds - 6.1) / 2.6) - ease((seconds - 17.2) / 3.0)
    gone = crystal & (along < (2 * wipe - 1) * furthest)

    distance = np.linalg.norm(positions - eye, axis=1)
    deep = float(1 - ease((seconds - 5.5) / 5.0) + ease((seconds - 13.0) / 5.0))
    return render(
        grains,
        atoms=~(sliced | gone | (distance < 2.5)),
        color=colors,
        radius=radii * ease((distance - 2.5) / 5.0),
        ao_distance=6.0 * (100.0 / 6.0) ** deep,
        shadow_strength=deep,
        view=look,
        up=up,
        perspective=True,
        fov=float(fov),
        focus=eye + look * 20.0,
        span=2 * 20.0 * np.tan(np.radians(float(fov)) / 2),
        background="black",
        box=bool(np.abs(eye - middle).max() > 100),
        box_color="white",
        device="auto",
        **options,
    )


pictures = [frame(k, width=300, height=300) for k in (75, 120, 345, 500)]
write_png("images/movie_frames.png", np.hstack(pictures))
```

![视频中的四帧](images/movie_frames.png)

*第 75、120、345 和 500 帧，依次显示晶粒、切片、通道和最后一圈。*

制作完整视频之前，先画出几张这样的小图，按顺序查看。每隔二十帧画一帧，只需几秒。

## 完整视频 { #the-whole-movie }

[`write_movie`](../analysis/visualization/movies.md) 从生成器中逐张取出图片，交给 [FFmpeg](https://ffmpeg.org)。FFmpeg 需要事先安装：

<!-- skip-test -->
```python
from mdapy.visualization import write_movie

pictures = (frame(k, width=1080, height=1080) for k in range(FRAMES))
write_movie("movie.mp4", pictures, fps=30)
```

使用 `device="auto"` 时，如果有 GPU，MDAPY 就用 GPU 绘制图片。这一点在这里很重要，因为 645 帧在 NVIDIA RTX A2000 上约需 3 分钟，在 CPU（Intel Core i5-12600K）上约需 34 分钟。

构思情节时，改用 `style="fast"` 绘制，并去掉 `ao_distance` 和 `shadow_strength` 这两个明暗设置。这样整个视频约需一分钟。

## 其他视频 { #other-movies }

改动几行，同一个循环就能制作其他视频：

- **轨迹。** 用 `frames = mdapy.io.read_trajectory("run.dump")` 读入轨迹，在每张图片中绘制 `frames[k]`，使相机移动的同时原子也在运动。
- **另一种外观。** 使用另一种[样式或其设置](../analysis/visualization/rendering.md)，例如 `style="shiny"`，或用 `fog` 表现纵深。
- **另一个主题。** 给出任意的 `color` 和 `atoms`，或用 `dislocations=` 绘制体系中的[位错](../analysis/dislocations.md)。

## 另见 { #see-also }

- [视频](../analysis/visualization/movies.md)、[渲染](../analysis/visualization/rendering.md)和[原子着色](../analysis/visualization/colors.md)。
- [共近邻分析](../analysis/cna.md)和[位错分析](../analysis/dislocations.md)。
- [多晶与孪晶](../structures/build/polycrystals.md)。

下一篇：[用 MDAPY 绘制图表](plotting.md)。

<!-- translated from b21d12644f4f -->

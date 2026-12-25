# 穿越晶体的视频

[`render`](../analysis/visualization/rendering.md) 得到的图片是 NumPy 数组，图片中的一切都可以逐张改变。因此视频就是一个循环。本例依次讲述一个纳米孪晶铜多晶：纯金属、它的晶粒、穿过晶粒的切片、每个原子的结构。然后一个平面扫过并移除 fcc 原子，相机飞进去、沿两个孪晶面之间的通道飞行、从侧面飞出，并在晶体恢复的同时绕剩下的部分旋转。

<video controls loop muted playsinline preload="metadata" style="width: 100%">
  <source src="../images/movie.mp4" type="video/mp4">
</video>

*从中段起：fcc 原子为蓝色，孪晶面（hcp）为红色，晶界为白色，由[共近邻分析](../analysis/cna.md)得到。*

## 晶体 { #the-crystal }

100 Å 的盒子中六个晶粒，晶粒内是厚六个原子面的孪晶片层；并求出每个原子的结构：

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

体系相对视频尺寸要保持小，使每个原子覆盖许多像素：这里从外面看约 15 个像素。只有几个像素的原子不只是模糊。透过透视相机，不同深度的原子行会相互干涉，相机转动时大片明暗环纹扫过晶体。

## 通道 { #the-channel }

相机在两个孪晶面之间飞行。离盒子中心最近的孪晶原子确定了晶粒和平面：它周围原子中分布展开最小的方向是法向，该平面上原子中分布展开最大的方向是飞行距离最长的方向。下一个孪晶面在六个原子面之外。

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

相机由一张表描述：每个时刻它在哪里、看向哪里、哪个方向朝上、视角多宽。飞入时视角变宽到 78°，飞出时收窄。`spline` 通过表中各点画一条光滑曲线。最初几秒相机缓慢绕行，直到正对通道，使进入路线几乎是直的。飞行之后它几乎绕一整圈，回到视频开始处，使视频循环时没有接缝。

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

所有变化的内容都放进一个以帧号为参数的函数：

- `colors` 从元素颜色变为每个晶粒一种颜色，再变为结构颜色，最后回到元素颜色。颜色是来自 [`atom_colors`](../analysis/visualization/colors.md) 的普通数组，因此可以从一种渐变到另一种；
- `sliced` 是进来又退回的平面前方的原子。该平面的法向与相机方向成 55°，而不是正对相机：从侧面看，盒子仍框在周围，原子明显是被切开的，而正对相机的切面看起来只像晶体的另一个面；
- `gone` 是扫过又折回的平面后方的 fcc 原子；
- 相机靠近的原子半径按 `radius` 缩小直到消失，这样不会有原子占满画面后又突然消失；
- `focus` 和 `span` 确定眼睛位置：离焦点的距离使在该视角下焦点处恰好显示 `span` 的范围，这里为 20 Å；
- 相机靠近盒子边时去掉盒子边线，否则它们在那里会是粗大的条。

内部的光照是难点。`bright` 样式按原子能看到多少天空给它着色深浅，而在两个面之间的通道里看不到天空：`ao_distance` 取默认值（无限）时，内部一切都是黑的。因此在原子附近，遮蔽的作用范围缩小到每个原子旁边的原子，阴影也随之去掉。这要缓慢进行，这里在飞行前后两侧各用 5 秒，距离按对数标度变化，因为它的作用并不均匀：不到一秒内飞入时晶体会肉眼可见地变亮。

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

*晶粒、切片、通道和最后一圈：第 75、120、345 和 500 帧。做完整视频之前，先这样用小尺寸试几帧，按顺序查看。每隔二十帧看一帧只需几秒。*

## 完整视频 { #the-whole-movie }

[`write_movie`](../analysis/visualization/movies.md) 从生成器中逐张取图并交给 [FFmpeg](https://ffmpeg.org)，需要先安装它：

<!-- skip-test -->
```python
from mdapy.visualization import write_movie

pictures = (frame(k, width=1080, height=1080) for k in range(FRAMES))
write_movie("movie.mp4", pictures, fps=30)
```

`device="auto"` 在有 GPU 时用 GPU 绘制，这里这一点很重要：645 帧在 NVIDIA RTX A2000 上约需 3 分钟，在 CPU（Intel Core i5-12600K）上约需 34 分钟。

构思情节时，改用 `style="fast"` 绘制，并去掉两个遮蔽设置：整个视频约需一分钟。

## 其他视频 { #other-movies }

同一个循环改一两行就能做其他视频：

- 轨迹：读入 `frames = mdapy.io.read_trajectory("run.dump")`，每张图画 `frames[k]`，使相机移动的同时原子也在运动；
- 另一种外观：[某个样式或其设置](../analysis/visualization/rendering.md)，例如 `style="shiny"` 或用 `fog` 表现纵深；
- 另一个主题：任意的 `color` 和 `atoms`，例如用 `dislocations=` 显示体系中的[位错](../analysis/dislocations.md)。

## 另见 { #see-also }

- [视频](../analysis/visualization/movies.md)、[渲染](../analysis/visualization/rendering.md)和[原子着色](../analysis/visualization/colors.md)。
- [共近邻分析](../analysis/cna.md)和[位错分析](../analysis/dislocations.md)。
- [多晶与孪晶](../structures/build/polycrystals.md)。

下一篇：[用 MDAPY 绘制图表](plotting.md)。

<!-- translated from 128c5dffcfb2 -->

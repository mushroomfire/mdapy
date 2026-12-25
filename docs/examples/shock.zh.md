# 铜中的冲击与层裂

把活塞推入晶体时，它的前方会产生一道冲击波。冲击波的波阵面只有几个原子面厚。在波阵面中，静止的物质在瞬间被压缩，并加速到活塞的速度。

活塞停止后，一道卸载波跟在冲击波后面。冲击波到达另一侧的自由表面时，反射为第二道卸载波。两道卸载波在相遇处把铜拉开，这称为层裂（spall）。

本例用运动的[壁面](../simulation/walls.md)沿 [001] 推动铜 5 ps，然后撤去壁面。本例跟踪：

- 各道波，方法是在[固定的薄层](../analysis/spatial-binning.md#fixed-bins)中对[运动的原子做空间分箱](../analysis/spatial-binning.md#moving-atoms)；
- 自由表面的速度，这正是实验所测量的量；
- 晶体的结构和其中张开的孔洞，方法是[共近邻分析](../analysis/cna.md)。

模拟由 MDAPY 在 [GPU](../simulation/gpu.md) 上运行。对 320000 个原子，40 ps 的冲击、卸载和层裂在一块 V100 上用时 4 分钟。

## 晶体 { #the-crystal }

晶体沿 z 长 73 nm。先使它在零压强下达到 300 K，然后取消盒子沿 z 的周期性，使底面和顶面成为自由表面。

<!-- skip-test -->
```python
import mdapy
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics

copper = EAM.zhou(["Cu"], device="cuda")
crystal = build_crystal(
    "fcc", 3.615, elements="Cu", repeat=(20, 20, 200)
)  # 320000 个原子
with MolecularDynamics(crystal, copper, timestep=0.002) as md:
    md.velocities(600, seed=1)
    md.run(5000, ensemble="npt", temperature=300, pressure=0.0, barostat="aniso")
    warm = md.system

box = mdapy.Box(warm.box.matrix, origin=warm.box.origin, pbc=(True, True, False))
warm = warm.with_box(box)
```

## 活塞及其卸载 { #the-piston-and-its-release }

壁面从晶体下方 1 Å 处开始，以 10 Å/ps（即 1 km/s）向上运动 5 ps。下一次运行没有壁面。脚本每隔 0.2 ps 记录两项内容：

- **薄层。** 势函数计算每个原子的维里，再由 5 Å 厚的薄层统计沿 z 的应力和薄层质心的速度。薄层不动，原子从中穿过。薄层的范围从晶体下方 10 nm 到晶体上方 40 nm，因为盒子随飞出的原子增大。
- **自由表面。** 它的原子是开始时距顶面 3 Å 以内的原子，即最上面的两个原子面。不论这些原子到了哪里，脚本始终跟踪它们，并记录它们的平均速度。

脚本还保留几帧用于绘图。

<!-- skip-test -->
```python
from mdapy.analysis import SpatialBinning
from mdapy.simulation.controls import Wall

z = warm["positions.z"]
surface = z > z.max() - 3.0  # 自由表面最外的几个原子面
bounds = [(-100.0, float(warm.box.matrix[2, 2]) + 400.0)]
slabs = int((bounds[0][1] - bounds[0][0]) / 5.0)
stress = SpatialBinning("atomic_virials", slabs, reduction="stress", bounds=bounds)
velocity = SpatialBinning("velocities", slabs, reduction="mass_mean", bounds=bounds)

records, kept = [], {}


def record(frame, start):
    t = round(frame.info["time"] - start, 3)
    frame = copper.compute(frame, ("atomic_virials",)).attach(frame)
    moving = velocity.compute(frame)
    records.append(
        {
            "time": t,
            "stress": stress.compute(frame).values[:, 2, 2],
            "velocity": moving.values[:, 2],
            "counts": moving.counts,  # 每个薄层中的原子数
            "surface": frame["velocities"][surface, 2].mean(),
        }
    )
    if t in (5, 14, 18, 22, 26, 32, 40):
        kept[t] = frame


piston = Wall(position=float(z.min()) - 1.0, velocity=10.0)
with MolecularDynamics(warm, copper, timestep=0.001) as md:
    start = md.system.info["time"]
    for frame in md.iterate(5000, save_every=200, controls=piston):
        record(frame, start)
    for frame in md.iterate(35000, save_every=200):  # 无活塞
        record(frame, start)
z = stress.compute(kept[40]).centers[0]  # 各薄层位置，从 (0, 0, 0) 起
```

## 波 { #the-waves }

绘制每个薄层中沿 z 的应力随时间的变化，即这次运行的波系图，以及自由表面的速度：

<!-- skip-test -->
```python
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from mdapy.visualization import plot

time = np.array([r["time"] for r in records])
waves = np.array([r["stress"] for r in records])  # GPa，拉为正
waves[np.array([r["counts"] for r in records]) == 0] = np.nan  # 无原子处不上色
with plot.style():
    fig, (a, b) = plot.figure("double", 70, ncols=2, width_ratios=(1.6, 1))
    mesh = a.pcolormesh(
        z / 10,
        time,
        waves,
        cmap="berlin",  # 零处为深色，与无原子处的白色区分
        norm=TwoSlopeNorm(0.0, vmin=-50.0, vmax=20.0),  # 拉应力为纯红色
        shading="nearest",
    )
    fig.colorbar(mesh, ax=a, label="Stress along z (GPa), tension > 0")
    a.set(xlabel="z (nm)", ylabel="Time (ps)", xlim=(-5, 105))
    b.plot(time, [r["surface"] / 10 for r in records])
    b.set(xlabel="Time (ps)", ylabel="Velocity of the free surface (km/s)")
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/shock-spall-wave", formats=("png",))
```

![铜中沿 z 的应力随位置和时间的变化，以及自由表面的速度](images/shock-spall-wave.png)

*a：沿 z 的应力。没有原子的薄层为白色，没有应力的薄层为深色。活塞驱动出一道速度为 5.2 km/s 的冲击波（蓝色）。波后的应力约为 45 GPa，与突跃条件 ρ₀ U_s u_p = 8.70 g/cm³ × 5.2 km/s × 1.0 km/s 给出的值相符，个别薄层中高达 51 GPa。活塞在 5 ps 停止，卸载波跟随冲击波并使它减弱。14 ps 时，冲击波到达 73 nm 处的自由表面，并以卸载波返回。两道卸载波在 66 nm 附近相遇，那里的拉应力（红色）在 21 ps 时达到 19.3 GPa。铜在此处层裂；在脱离的那一层（层裂片）中，波在它的两个表面之间来回传播。b：冲击波在自由表面反射时，表面的速度跃升到 2.0 km/s，即活塞速度的两倍。冲击波后面的卸载波到达时，表面减速到 0.50 km/s。25.6 ps 时表面再次加速，因为层裂处发回的压缩波到达了这里。实验由这个回跳信号确定层裂强度。*

## 层裂 { #the-spall }

对保留的每一帧，画出垂直于 x、厚 1.2 nm 的切片，原子按结构着色。所有帧都画在 40 ps 时的盒子中：

<!-- skip-test -->
```python
from matplotlib.lines import Line2D

from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

cna = CommonNeighborAnalysis()
box = kept[40].box
with plot.style():
    fig, axes = plot.figure("double", 150, nrows=len(kept))
    for ax, (t, frame) in zip(axes, sorted(kept.items())):
        x = frame["positions.x"]
        middle = np.abs(x - 0.5 * (x.min() + x.max())) < 6.0
        structures = cna.compute(frame)
        picture = render(
            frame.with_box(box),
            atoms=middle,
            color=structures,
            view=(1.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            width=2000,
            height=170,
        )
        ax.imshow(picture)
        ax.set_axis_off()
        ax.text(
            -0.01, 0.5, f"{t:g} ps", transform=ax.transAxes, ha="right", va="center"
        )
    handles = [
        Line2D([], [], color="0.3", marker="o", ls="", mfc=color, mew=0.5, label=name)
        for name, color in zip(structures.names[:4], structures.colors[:4])
    ]
    fig.legend(handles=handles, loc="upper center", ncols=4, frameon=False)
    plot.save(fig, "images/shock-spall-frames", formats=("png",))
```

![5 到 40 ps 时铜的切片，从冲击到层裂](images/shock-spall-frames.png)

*z 从左到右。*

- *5 ps：波阵面后方，{111} 面上的层错相互交叉，每个层错是两层 hcp 原子。紧靠波阵面后方，晶格只沿 z 受压，并向 bcc 畸变。*
- *14 ps：冲击波已穿过整个晶体。*
- *18 ps：两道卸载波已在 66 nm 附近相遇，那里的铜在拉应力下失去有序。*
- *22 ps：孔洞在那里张开。*
- *26 ps：孔洞长大并连通。在离它们有一段距离、更靠近活塞的地方，另一个孔洞张开。*
- *32 ps：层裂片已撕脱。*
- *40 ps：层裂片飞离其余部分，盒子也随之增大。*

*从 22 到 32 ps，一道卸载波返回穿过铜，沿途使它向 bcc 畸变。*

## 另见 { #see-also }

- [壁面](../simulation/walls.md)、[Hugoniostat](../simulation/hugoniostat.md) 和[多尺度冲击技术](../simulation/msst.md)。
- [空间分箱](../analysis/spatial-binning.md)和[共近邻分析](../analysis/cna.md)。

下一篇：[金属玻璃薄膜](glass-film.md)。

<!-- translated from e4b94fda3a9d -->

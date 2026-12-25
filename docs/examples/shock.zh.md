# 铜中的冲击与层裂

推入晶体的活塞在其前方产生一道冲击波：一个几个原子面厚的波阵面，把物质从静止一下子加速到活塞速度，并将其一步压缩到位。活塞停止后，卸载波跟在冲击波后面；冲击波到达自由表面时，又以另一道卸载波返回。两道卸载波相遇处，铜被拉开：发生层裂。本例用一个运动的[壁面](../simulation/walls.md)沿 [001] 方向推动铜 5 ps，然后撤去壁面。用[固定分箱](../analysis/spatial-binning.md#fixed-bins)中的[运动原子空间分箱](../analysis/spatial-binning.md#moving-atoms)跟踪各个波，像实验那样测量自由表面的速度，并用[共近邻分析](../analysis/cna.md)观察张开的孔洞。分子动力学在 MDAPY 中于 [GPU](../simulation/gpu.md) 上运行：320000 个原子、40 ps 的冲击、卸载和层裂，在一块 V100 上需 4 分钟。

## 晶体 { #the-crystal }

300 K、零压强下的铜，沿 z 长 73 nm，随后在 z 方向打开：其底面和顶面是自由表面。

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

晶体下方 1 Å 处的壁面以 10 Å/ps（即 1 km/s）向上运动 5 ps；下一次运行没有壁面。每隔 0.2 ps 由势函数给出每个原子的维里，再用 5 Å 的薄层给出 z 方向应力及其质心速度。薄层固定不动，从晶体下方 1 nm 到晶体上方 40 nm，因为盒子随飞出的原子而增大。自由表面的最后几个原子面给出表面速度，并保留少量帧用于作图。自由表面指开始时距其 3 Å 以内的原子，即最后两个原子面，全程是同一批原子：表面速度就是这些原子的速度，不论它们走到哪里，而薄层保持原位，原子从中穿过。

<!-- skip-test -->
```python
from mdapy.analysis import SpatialBinning
from mdapy.simulation.controls import Wall

z = warm["positions.z"]
surface = z > z.max() - 3.0  # 自由表面最后几个原子面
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

每个薄层的 z 方向应力随时间的变化（即本次运行的波系图），以及自由表面的速度：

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

![铜中 z 方向应力随位置和时间的变化，以及自由表面的速度](images/shock-spall-wave.png)

*a：没有原子的薄层留白，无应力的薄层为深色。活塞驱动出一道 51 GPa 的冲击波（蓝色），速度为 5.2 km/s。活塞在 5 ps 停止，卸载波追着冲击波并使其衰减。14 ps 时冲击波到达 73 nm 处的自由表面，以卸载波返回。两道卸载波于 21 ps 在 66 nm 附近相遇，在那里以 19.3 GPa 的拉应力（红色）拉扯铜：铜在此层裂，其外侧的那层（层裂片）在它的两个新表面之间来回振荡。b：冲击波在自由表面反射时，表面速度跃升到 2.0 km/s，即活塞速度的两倍；冲击波后的卸载波到达后速度减慢，降到 0.50 km/s；25.6 ps 时层裂面送回的压缩波到达表面，速度再次加快：这就是实验用来测量层裂强度的回跳信号。*

## 层裂 { #the-spall }

从每个保留的帧中取沿 x 方向 1.2 nm 厚的切片，原子按结构着色，都放在 40 ps 时的盒子中：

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

*z 从左向右。5 ps 时，波阵面后方的 {111} 面上有层错穿过，每个层错是两层 hcp 原子；紧靠波阵面后方，只沿 z 受压的晶格畸变趋向 bcc。14 ps 时冲击波已穿过整个晶体。18 ps 时两道卸载波在 66 nm 附近相遇，该处的铜在拉应力下失去有序。22 ps 时其中张开孔洞；26 ps 时孔洞长大并连通，另有一个与它们分开的孔洞，位置更靠近活塞；32 ps 时层裂片已撕脱。40 ps 时它飞离其余部分；盒子也随之增大。从 22 到 32 ps，反向穿过铜的卸载波在途中使它向 bcc 畸变。*

## 另见 { #see-also }

- [壁面](../simulation/walls.md)、[Hugoniostat](../simulation/hugoniostat.md) 和[多尺度冲击技术](../simulation/msst.md)。
- [空间分箱](../analysis/spatial-binning.md)和[共近邻分析](../analysis/cna.md)。

下一篇：[从 MDAPY 运行 LAMMPS](molecular-dynamics.md)。

<!-- translated from e038a8449e91 -->

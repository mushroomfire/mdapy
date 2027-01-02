---
hide:
  - toc
---

# 结构

在 MDAPY 里，几乎做任何事都从 `System` 开始。它就是一个原子构型：一张表，每个原子一行，再加上[模拟盒子](box.md)和能量等几个全局值。它可以从文件读入，可以用 MDAPY 搭建，也可以从别的程序转换过来，然后交给计算器、模拟或分析使用。

**从这里开始：** 先看[原子体系](system.md)和[读写文件](io.md)。想一步一步地学，可以看教程第 [1](../getting-started/learn/table.md) 课和第 [4](../getting-started/learn/your-files.md) 课。

<div class="grid cards overview" markdown>

-   [![从晶体中选出的原子：每隔三个原子取一个、一个圆柱、一个球和一个平板](images/selecting.png)](#the-system)

    **[原子体系](#the-system)**

    原子、盒子和化学键都放在一个对象里，可以选出其中一部分原子来修改。

-   [![300、900 和 1500 K 下的半个铜团簇，按结构着色](../examples/images/cluster-melting-atoms.png)](#files-and-trajectories)

    **[文件与轨迹](#files-and-trajectories)**

    读取 LAMMPS、VASP、XYZ、CIF 和 PDB 文件，写出其中大部分格式，逐帧处理很长的轨迹。

-   [![三个多晶：晶粒、单独显示的晶界，以及从上方看的柱状晶粒](build/images/polycrystals.png)](#building)

    **[构建](#building)**

    搭建晶体、合金、缺陷、位错、多晶和晶界。

-   [![铜平板模型上方的金团簇，两个体系合并在一个盒子中](build/images/combine.png)](#transforming)

    **[变换](#transforming)**

    复制、旋转、切割、合并体系，给它施加应变，或者在原子之间创建化学键。

-   [![三斜盒子中红色的原子及其橙色的十二个最近邻](images/neighbor.png)](#neighbors-and-threads)

    **[近邻与线程](#neighbors-and-threads)**

    寻找每个原子的近邻，设定 MDAPY 使用多少个线程。

-   [![穿过铜中孔洞的切片，在 LAMMPS 中运行、由 MDAPY 绘制](../examples/images/mpi.png)](#with-other-programs)

    **[与其他程序协作](#with-other-programs)**

    与 ASE、OVITO、pymatgen、freud 互相转换原子体系，使用 LAMMPS、VASP 和 GPUMD 的文件。

</div>

## 原子体系 { #the-system }

<div class="features" markdown>

- **[原子体系](system.md)** 保存位置、元素和其他任意列，每个原子一行，还有盒子和全局值。`System`
- **[模拟盒子](box.md)** 用三个矢量描述盒子，形状任意，每个方向可以是周期的，也可以不是。`Box`
- **[选择与排序原子](selecting.md)** 用列上的任意条件挑选原子，或者给原子排序。`filter`、`where`、`sort`
- **[修改原子体系](changing.md)** 添加、修改或删除列和全局值，得到一个新体系。`with_columns`、`with_info`
- **[拓扑](topology.md)** 描述分子的键、键角、二面角和反常二面角。`Topology`

</div>

## 文件与轨迹 { #files-and-trajectories }

<div class="features" markdown>

- **[读写文件](io.md)** 根据文件名判断格式，压缩文件也可以直接读写。`read`、`write`
- **[轨迹](trajectory.md)** 用到哪一帧才读哪一帧，所以文件再长也不必全部装进内存。`read_trajectory`

</div>

## 构建 { #building }

<div class="features" markdown>

- **[晶体](build/crystals.md)** 搭建单质或有序化合物，晶体可以取任意取向。`build_crystal`
- **[随机合金](build/alloys.md)** 按精确的原子数随机放置各种元素。`random_alloy`
- **[特殊准随机结构](build/sqs.md)** 寻找一个小晶胞，让其中近邻原子对的分布和随机合金一样。`sqs_alloy`
- **[有序结构与磁序](build/enumerate.md)** 列出把元素或上下磁矩放到晶格上的所有不同方式。`ordered_structures`、`magnetic_orders`
- **[点缺陷、层错与表面](build/defects.md)** 加入空位、间隙原子和置换原子，让半个晶体滑移，或者加真空层。`add_vacancies`、`slip`、`add_vacuum`
- **[表面与滑移系](build/slip-systems.md)** 查表就能知道，要得到常见的表面和滑移系，晶体该怎样取向。
- **[位错](build/dislocations.md)** 在晶体或圆柱里插入一根位错，或者搭建周期性的位错四极子。`insert_dislocation`、`dislocation_quadrupole`
- **[位错环、空洞与析出相](build/loops-and-precipitates.md)** 构建金属辐照和时效后出现的缺陷。`insert_dislocation_loop`、`insert_particle`
- **[多晶与孪晶](build/polycrystals.md)** 用晶粒填满周期盒子，或者搭建孪晶片层。`build_polycrystal`、`twin_lamellae`
- **[晶界](build/grain-boundaries.md)** 列出立方和六方晶体的重合位置晶界，并把它们搭建出来。`coincidence_boundaries`、`build_bicrystal`
- **[晶界上的石墨烯](build/graphene.md)** 沿多晶的晶界铺上石墨烯片。`add_graphene`
- **[纳米颗粒与纳米线](build/nanoparticles.md)** 从晶体中切出 Wulff 形状的颗粒和纳米线，或构建二十面体。`WulffShape`、`build_nanowire`、`build_icosahedron`
- **[纳米管](build/nanotubes.md)** 按手性指数把石墨烯或氮化硼卷成单壁纳米管。`build_nanotube`
- **[界面与扭转层](build/matched-interfaces.md)** 找出两种晶体，或者相互转过一个角度的两层材料都能放进去的公共晶胞，并搭建出来。`match_lattices`、`commensurate_twists`、`build_interface`
- **[填充分子](build/molecules.md)** 用水或其他分子填满盒子或盒子的一部分，也可以填在表面或溶质周围。`pack_molecules`
- **[纳米多孔结构](build/porous.md)** 在固体中挖出孔隙，得到脱合金金属那样的结构。`build_porous`

</div>

## 变换 { #transforming }

<div class="features" markdown>

- **[周期复制与镜像](build/transform.md)** 复制盒子，把原子卷回盒内，或者还原原子穿过盒子边界的运动。`replicate`、`wrap`、`unwrap`
- **[正交胞](build/orthogonal-cell.md)** 把同一个晶体改用直角盒子来描述。`orthogonal_cell`
- **[仿射变换](build/affine.md)** 平移、旋转、剪切或缩放体系。`affine`
- **[弯曲与扭转](build/bending.md)** 把薄片弯到圆柱上，或者扭转纳米管和纳米线。`bend`、`twist`
- **[切片](build/slice.md)** 保留平面某一侧的原子，或者平面附近一层的原子。`slice`
- **[合并原子体系](build/combine.md)** 把一个体系的原子加到另一个体系里。`combine`
- **[创建化学键](build/bonds.md)** 按截断半径或共价半径，在相距很近的原子之间成键。`create_bonds`
- **[扩展选区](expand-selection.md)** 把所选原子的近邻，或者和它们成键的原子，也选进来。`expand_selection`
- **[重叠原子](overlapping.md)** 找出两个结构拼接处靠得太近的原子，以便删除。`find_overlapping`

</div>

## 近邻与线程 { #neighbors-and-threads }

<div class="features" markdown>

- **[近邻列表](neighbor.md)** 寻找截断半径以内的近邻、最近的 k 个近邻，或者 Voronoi 胞共面的近邻。`NeighborList`
- **[并行](parallelism.md)** 设定线程数，查看计算进度，取消计算。`set_num_threads`

</div>

## 与其他程序协作 { #with-other-programs }

<div class="features" markdown>

- **[ASE](interop/ase.md)** `to_ase`、`from_ase`
- **[OVITO](interop/ovito.md)** `to_ovito`、`from_ovito`
- **[pymatgen](interop/pymatgen.md)** `to_pymatgen`、`from_pymatgen`
- **[freud](interop/freud.md)** 互相转换盒子和原子位置。`to_freud`、`from_freud`
- **[MDAPY 与 LAMMPS](interop/lammps.md)** 读写 data 和 dump 文件，从 Python 运行 LAMMPS。
- **[MDAPY 与 VASP](interop/vasp.md)** 读写 POSCAR 文件，读取 OUTCAR 文件，把 VASP 当作计算器使用。
- **[MDAPY 与 GPUMD](interop/gpumd.md)** 共用扩展 XYZ 文件、NEP 模型和训练集。

</div>

## 原子体系的来源与去向 { #where-systems-come-from-and-where-they-go }

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    F["<b>文件</b><br/>LAMMPS · VASP · XYZ · CIF · PDB"] -- read --> S
    B["<b>结构构建函数</b><br/>晶体 · 合金 · 缺陷<br/>位错 · 多晶"] --> S
    O["<b>其他程序</b><br/>ASE · OVITO · pymatgen · freud"] -- from_… --> S
    S["<b>System</b><br/>原子表、盒子、info"]
    S -- "filter · slice · replicate<br/>affine · combine" --> S
    S --> C["计算器<br/>与模拟"]
    S --> A["分析<br/>与图片"]
    S -- write --> W["<b>文件</b><br/>LAMMPS · POSCAR · XYZ · MDAPY"]
```

原子体系本身不会改变，每次操作都返回一个新的体系。它的表是一个 [polars](https://pola.rs) DataFrame，各列是 NumPy 数组，所以 NumPy 和 polars 的代码都可以直接用。

## 有了原子体系之后 { #what-comes-out }

把体系交给[计算器](../simulation/potentials/calculators.md)或 [DFT](../dft/index.md)，可以计算它的能量和力；从它出发，可以做[能量最小化](../simulation/minimize.md)或[分子动力学](../simulation/index.md)模拟。还可以[分析](../analysis/index.md)它，画出它的[图片](../analysis/visualization/rendering.md)，或者写成其他程序能读的文件。

<!-- translated from 72d3c9f332a4 -->

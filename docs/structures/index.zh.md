---
hide:
  - toc
---

# 结构

这一部分讲的是其他各部分所使用的对象：`System`，即单个原子构型。它是一张每个原子一行的表、一个[模拟盒子](box.md)和几个全局值（如能量）。原子体系来自文件、MDAPY 的构建器或其他程序，然后送往计算器、模拟和分析。

**从这里开始：**[原子体系](system.md)和[读写文件](io.md)；教程第 [1](../getting-started/learn/table.md) 和 [4](../getting-started/learn/your-files.md) 课循序渐进地讲解这两部分。

<div class="grid cards overview" markdown>

-   [![从晶体中选出的原子：每隔三个原子取一个、一个圆柱、一个球和一个平板](images/selecting.png)](#the-system)

    **[原子体系](#the-system)**

    原子、盒子和化学键在同一个对象中；选择和修改原子。

-   [![300、900 和 1500 K 下半个铜团簇，按结构着色](../examples/images/cluster-melting-atoms.png)](#files-and-trajectories)

    **[文件与轨迹](#files-and-trajectories)**

    LAMMPS、VASP、XYZ、CIF 和 PDB 文件，以及逐帧读取的长轨迹。

-   [![三个多晶：晶粒、单独显示的晶界，以及从上方看的柱状晶粒](build/images/polycrystals.png)](#building)

    **[构建](#building)**

    晶体、合金、缺陷、位错、多晶和晶界。

-   [![铜平板上方的金团簇，两个体系合并在一个盒子中](build/images/combine.png)](#transforming)

    **[变换](#transforming)**

    复制、旋转、施加应变、切割和合并体系；创建化学键。

-   [![三斜盒子中红色的原子及其橙色的十二个最近邻](images/neighbor.png)](#neighbors-and-threads)

    **[近邻与线程](#neighbors-and-threads)**

    每个原子的近邻，以及 MDAPY 的线程。

-   [![穿过铜中孔洞的切片，在 LAMMPS 中运行、由 MDAPY 绘制](../examples/images/mpi.png)](#with-other-programs)

    **[与其他程序协作](#with-other-programs)**

    与 ASE、OVITO、pymatgen 和 freud 相互转换原子体系；LAMMPS、VASP、GPUMD 的文件。

</div>

## 原子体系 { #the-system }

<div class="features" markdown>

- **[原子体系](system.md)** 位置、元素和任意其他列，每个原子一行，附带盒子和全局值。`System`
- **[模拟盒子](box.md)** 任意形状的三个矢量，每个方向可以是周期或非周期。`Box`
- **[选择与排序原子](selecting.md)** 按列上的任意条件。`filter`、`where`、`sort`
- **[修改原子体系](changing.md)** 在新体系中添加、修改或删除列和值。`with_columns`、`with_info`
- **[拓扑](topology.md)** 分子的键、键角、二面角和反常二面角。`Topology`

</div>

## 文件与轨迹 { #files-and-trajectories }

<div class="features" markdown>

- **[读写文件](io.md)** 根据文件名判断格式，也支持压缩文件。`read`、`write`
- **[轨迹](trajectory.md)** 帧在使用时才读取，长文件不必全部装入内存。`read_trajectory`

</div>

## 构建 { #building }

<div class="features" markdown>

- **[晶体](build/crystals.md)** 单质或有序化合物，沿任意方向。`build_crystal`
- **[随机合金](build/alloys.md)** 元素按精确的数目随机放置。`random_alloy`
- **[特殊准随机结构](build/sqs.md)** 近邻对与随机合金一致的小晶胞。`sqs_alloy`
- **[点缺陷、层错与表面](build/defects.md)** 空位、间隙原子、置换、滑移和真空层。`add_vacancies`、`slip`、`add_vacuum`
- **[表面与滑移系](build/slip-systems.md)** 常见表面与滑移系的取向，以表格给出。
- **[位错](build/dislocations.md)** 晶体中或圆柱中的单个位错，或周期性四极子。`insert_dislocation`、`dislocation_quadrupole`
- **[多晶与孪晶](build/polycrystals.md)** 填满周期盒子的晶粒，以及孪晶片层。`build_polycrystal`、`twin_lamellae`
- **[晶界](build/grain-boundaries.md)** 立方和六方晶体的重合位置晶界，可列出和构建。`coincidence_boundaries`、`build_bicrystal`
- **[晶界上的石墨烯](build/graphene.md)** 沿多晶晶界的石墨烯片。`add_graphene`

</div>

## 变换 { #transforming }

<div class="features" markdown>

- **[周期复制与镜像](build/transform.md)** 复制盒子，把原子卷回盒内，或追踪它们离开盒子。`replicate`、`wrap`、`unwrap`
- **[正交胞](build/orthogonal-cell.md)** 为同一晶体构造直角盒子。`orthogonal_cell`
- **[仿射变换](build/affine.md)** 平移、旋转、剪切或缩放。`affine`
- **[切片](build/slice.md)** 保留平面一侧，或平面附近的薄层。`slice`
- **[合并原子体系](build/combine.md)** 把一个体系的原子加到另一个体系中。`combine`
- **[创建化学键](build/bonds.md)** 在邻近原子之间，按截断半径或共价半径。`create_bonds`
- **[扩展选区](expand-selection.md)** 按所选原子的近邻或成键原子扩展。`expand_selection`
- **[重叠原子](overlapping.md)** 结构拼接处发生冲突的原子，用于删除它们。`find_overlapping`

</div>

## 近邻与线程 { #neighbors-and-threads }

<div class="features" markdown>

- **[近邻列表](neighbor.md)** 截断半径内的近邻、最近的 k 个，或按 Voronoi 胞确定的近邻。`NeighborList`
- **[并行](parallelism.md)** 线程数、进度报告和中止计算。`set_num_threads`

</div>

## 与其他程序协作 { #with-other-programs }

<div class="features" markdown>

- **[ASE](interop/ase.md)** `to_ase`、`from_ase`
- **[OVITO](interop/ovito.md)** `to_ovito`、`from_ovito`
- **[pymatgen](interop/pymatgen.md)** `to_pymatgen`、`from_pymatgen`
- **[freud](interop/freud.md)** 盒子和点。`to_freud`、`from_freud`
- **[MDAPY 与 LAMMPS](interop/lammps.md)** data 和 dump 文件，以及从 Python 运行 LAMMPS。
- **[MDAPY 与 VASP](interop/vasp.md)** POSCAR 和 OUTCAR 文件，以及把 VASP 作为计算器运行。
- **[MDAPY 与 GPUMD](interop/gpumd.md)** 扩展 XYZ 文件、NEP 模型和训练集。

</div>

## 原子体系的来源与去向 { #where-systems-come-from-and-where-they-go }

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    F["<b>文件</b><br/>LAMMPS · VASP · XYZ · CIF · PDB"] -- read --> S
    B["<b>构建器</b><br/>晶体 · 合金 · 缺陷<br/>位错 · 多晶"] --> S
    O["<b>其他程序</b><br/>ASE · OVITO · pymatgen · freud"] -- from_… --> S
    S["<b>System</b><br/>原子表、盒子、info"]
    S -- "filter · slice · replicate<br/>affine · combine" --> S
    S --> C["计算器<br/>与模拟"]
    S --> A["分析<br/>与图片"]
    S -- write --> F
```

原子体系从不改变：每个操作都返回一个新体系。它的表是一个 [polars](https://pola.rs) DataFrame，各列是 NumPy 数组，因此任何 NumPy 或 polars 代码都能用在上面。

## 输出结果 { #what-comes-out }

原子体系可以送到[计算器](../simulation/potentials/calculators.md)求能量和力，送到[能量最小化](../simulation/minimize.md)和[分子动力学](../simulation/index.md)，送到 [DFT](../dft/index.md)，送到[分析](../analysis/index.md)和[图片](../analysis/visualization/rendering.md)，也可以写回供其他程序读取的文件。

<!-- translated from 2c1c037eac0d -->

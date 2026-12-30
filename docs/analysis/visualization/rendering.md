# Rendering

A picture of a structure should show its atoms clearly, in colors that carry a meaning,
and be good enough for a paper. `mdapy.visualization.render` draws such pictures from a
system by ray tracing, without a window or another program. It draws the atoms as spheres.
It can also draw bonds, the box, Voronoi cells, surfaces, dislocation lines and vectors,
with ambient occlusion, shadows and outlines.

The example draws a polycrystal colored by its structure, and then only its grain
boundaries:

```python
import mdapy as mp
from mdapy.build import build_crystal, build_polycrystal
from mdapy.identify import CommonNeighborAnalysis
from mdapy.visualization import render

copper = build_crystal("fcc", 3.615, elements="Cu")
grains = build_polycrystal(copper, mp.Box(60.0), 6, seed=1)
structures = CommonNeighborAnalysis().compute(grains)

image = render(grains, color=structures, width=800, height=600)  # (600, 800, 4)
boundaries = render(
    grains, atoms=structures.structure != 1, color=structures, style="flat"
)
```

Five styles set the light and the surfaces. The next code draws the same system in each of
them:

```python
import numpy as np
from mdapy.visualization import write_png

pictures = [
    render(grains, color=structures, style=style, width=400, height=400, device="auto")
    for style in ("bright", "matte", "fast", "shiny", "flat")  # STYLES holds the names
]
blank = np.full_like(pictures[0], 255)
rows = [np.hstack(pictures[:3]), np.hstack([*pictures[3:], blank])]
write_png("images/styles.png", np.vstack(rows))
```

![The styles](images/styles.png)

*A polycrystal colored by common neighbor analysis in the five styles. Top: bright, which
is the default, matte and fast. Bottom: shiny and flat.*

To combine spheres, cylinders and polygons of your own, use a [`Scene`](#scenes).

## Parameters

`render(system, path=None, *, atoms=None, color=None, colormap="viridis",
value_range=None, representation="spheres", radius=None, bonds=None,
bond_radius=None, box=True,
box_radius=None, box_color="black", polyhedra=None, polyhedra_alpha=0.6,
polyhedra_color="atom", polyhedra_edges=None, mesh=None, mesh_color="#aacffa",
mesh_alpha=1.0, dislocations=None, dislocation_radius=0.5, dislocation_color="family",
burgers_vectors=False, burgers_scale=3.0, burgers_radius=0.3,
burgers_color=(0.7, 0.7, 0.7), vectors=None, vector_scale=1.0,
vector_radius=0.5, vector_color="#ed733f", vector_alignment="base",
lines=None, line_radius=0.1, line_color=(0.6, 0.6, 0.6), wrap_lines=False, legend=False,
**options)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `path` | str or path | `None` | | a PNG file to write |
| `atoms` | mask or indices | all | | the atoms to draw |
| `color` | | the `color` column, else the elements | | the colors of the atoms, described in [Colors of the atoms](#colors-of-the-atoms) |
| `colormap` | str | `"viridis"` | | one of `COLORMAPS`, which converts values to [colors](#colormaps) |
| `value_range` | (float64, float64) | finite range | | the values at the two ends of the colormap |
| `representation` | str | `"spheres"` | | how atoms and bonds are drawn, one of the [representations](#representations-and-bonds); it sets the defaults of `radius`, `bonds` and `bond_radius` |
| `radius` | float32, (N,) float32 or str | the `radius` column, else that of the representation | Å | the radius of the atoms, or the kind of radius of the elements: `"display"`, `"covalent"` or `"vdw"` |
| `bonds` | float64, `NeighborList`, `"covalent"` or `"topology"` | that of the representation | Å | the bonds to draw: between atoms closer than a cutoff, between the pairs of a list, covalent bonds, or the bonds in the topology of the system, such as those of a data file or of [`create_bonds`](../../structures/build/bonds.md) |
| `bond_radius` | float32 | that of the representation | Å | the radius of the bonds |
| `box`, `box_radius` | bool, float32 | `True`, 0.1 × radius | Å | whether to draw the edges of the box, and their radius |
| `box_color` | color | `"black"` | | the color of the edges of the box |
| `polyhedra` | `VoronoiPolyhedra` | `None` | | the [Voronoi cells](../voronoi.md) of the atoms drawn |
| `polyhedra_alpha` | float32 | 0.6 | | the opacity of the cells |
| `polyhedra_color` | str | `"atom"` | | the color of the faces: `"atom"` for the color of their atom, `"edges"` for a color by their number of edges |
| `polyhedra_edges` | float32 | 0.05 × radius | Å | the radius of the edges of the cells; 0 draws none |
| `mesh` | `TriangleMesh` | `None` | | a surface, such as that of a [surface mesh](../surface-mesh.md). A triangle that crosses a periodic boundary is cut there, and the part outside appears at the opposite face |
| `mesh_color` | color or (F, 3) float32 | light blue | | one color, or one for each triangle |
| `mesh_alpha` | float32 | 1 | | the opacity of the surface |
| `dislocations` | `DislocationResult` | `None` | | dislocation lines, such as those of the [dislocation analysis](../dislocations.md), drawn as tubes and cut at the periodic faces of the box |
| `dislocation_radius` | float32 | 0.5 | Å | the radius of the tubes |
| `dislocation_color` | | `"family"` | | `"family"` for the color of the family of the Burgers vector of each line; `"character"` for the angle between each piece and its Burgers vector, from blue for screw (0°) to red for edge (90°) on coolwarm; or one color |
| `burgers_vectors` | bool | `False` | | also draw the Burgers vector of each line in space, as an arrow from its middle |
| `burgers_scale` | float32 | 3 | | the length of these arrows in units of the Burgers vector |
| `burgers_radius` | float32 | 0.3 | Å | the radius of the shafts of these arrows |
| `burgers_color` | color or `"family"` | light gray | | one color for these arrows, or the color of each line |
| `vectors` | str, (N, 3) or (N,) float32 | `None` | | an [arrow](#vectors) for each atom drawn: a column with three components, such as `displacement`, `velocities` or `forces`, or an array. Single numbers, such as the moments of a collinear calculation in `magmoms`, are arrows along z |
| `vector_scale` | float32 | 1 | | the length of the arrows in units of the vectors; a negative value reverses them |
| `vector_radius` | float32 | 0.5 | Å | the radius of the shafts of the arrows |
| `vector_color` | color or `"atom"` | orange | | one color for the arrows, or the color of each atom |
| `vector_alignment` | str | `"base"` | | the point of the arrow that is at the atom: `base`, `center` or `head` |
| `lines` | (M, T, 3) float32 or list of (T, 3) float32 | `None` | Å | polylines, such as the paths of [`trajectory_lines`](../trajectory-lines.md) |
| `line_radius`, `line_color` | float32, color or a color for each line | 0.1, gray | Å | the radius and the color of the lines |
| `wrap_lines` | bool | `False` | | cut the lines at the periodic faces of the box and draw the parts outside at the opposite faces |
| `legend` | bool, str or mapping | `False` | | a [legend](#legends) to the left of the scene |

### Representations and bonds

| Representation | Atoms | Bonds |
|---|---|---|
| `spheres` | display radii | none; radius 0.15 Å when you give `bonds` |
| `ball_and_stick` | a quarter of the van der Waals radii | covalent, radius 0.15 Å |
| `space_filling` | van der Waals radii | none |
| `licorice` | as wide as the bonds | covalent, radius 0.2 Å |

**Radii.** The display radii are those of OVITO, and the covalent radii for elements that
OVITO does not include. The covalent radii are those of [Cordero et al.
(2008)](../../reference/references.md#cordero2008), and 1.5 Å for elements without one.
The van der Waals radii are those of [Alvarez
(2013)](../../reference/references.md#alvarez2013), and 2 Å for elements without one.

**Bonds.** Covalent bonds join atoms closer than the sum of their covalent radii plus 0.45
Å, as in Jmol. The function `covalent_bonds(system)` returns them. Each half of a bond has
the color of its atom. For a bond to a periodic image, only the half next to each atom is
drawn, so nothing extends out of the box.

### Colors of the atoms

`color` accepts

- `None`, for the `color` column of the system, which [`color_coding`, `color_by_type` and
  `assign_color`](colors.md) write, or without this column for the [colors of the
  elements](colors.md#the-colors-of-elements) of MDAPY;
- a single color: `"#rrggbb"`, a name such as `"red"`, or three numbers from 0 to 1;
- (N, 3) colors;
- values that the colormap converts to colors: a column, a component such as
  `"positions.z"`, an expression over the columns, or an array (N,);
- a structure result, such as that of [`CommonNeighborAnalysis`](../cna.md), for the
  colors of its structures.

### Colormaps

`colormap(values, name="viridis", value_range=None)` returns the (N, 3) colors of values.
`COLORMAPS` contains the names:

- rainbow (the default of OVITO), viridis, magma, jet, hot, blue_white_red and gray are
  the same as in the color coding of OVITO; viridis and magma use its tables of 256
  colors;
- plasma and coolwarm are MDAPY's own;
- `labels` is for discrete values such as clusters, layers or grains.

`render(system, color="grain", colormap="labels", legend=True)` shows how to use `labels`.
Each value has one of the twelve `LABEL_COLORS`, in increasing order. The thirteenth value
has the first color again. This colormap takes no `value_range`. Its legend lists the
values with their colors, and is possible for up to twelve values.

### Legends

The legend is drawn by matplotlib in a separate column to the left of the scene:

- `True` lists the structures or elements of the atoms drawn, with their colors. For a
  column or (N,) values it draws a color bar with the values instead.
- A string does the same, with this string as the title.
- A mapping of names to colors makes a legend with these entries.

### Size, camera and style

The `options` are the parameters of `Scene.render`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `width`, `height` | int32 | 1200, 900 | the size in pixels |
| `view` | str or (3,) float32 | `"iso"` | `top`, `bottom`, `front`, `back`, `left`, `right`, `iso`, or the direction in which the camera looks |
| `up` | (3,) float32 | that of the view | the direction that points up in the picture |
| `perspective`, `fov` | bool, float32 | `False`, 30 | whether to use a perspective camera, and its vertical angle of view in degrees |
| `zoom` | float32 | 1 | the magnification; at 1 the scene fills the picture |
| `focus` | (3,) float32 | middle of the scene | the point in Å at the middle of the picture |
| `span` | float32 | the whole scene | the length in Å from the bottom to the top of the picture at the focus, used instead of `zoom`. Together with `focus` it fixes the region that the picture shows |
| `style` | str | `"bright"` | one of the styles below |
| `background` | color or `None` | `"white"` | the background; `None` makes it transparent |
| `device` | str | `"cpu"` | `"cpu"`, `"gpu"`, or `"auto"` for the GPU when there is one, as described in [On the GPU](#on-the-gpu) |
| `progress`, `cancel` | | `None` | as in [Parallelism](../../structures/parallelism.md#progress-and-cancellation) |

| Style | Look |
|---|---|
| `fast` | quick, like the viewports of OVITO: ambient light, a light from the viewer and a broad highlight from the upper left, without occlusion or shadows |
| `matte` | matte spheres, like the pictures of the Tachyon renderer of OVITO: a bright sky darkened by ambient occlusion, and a weak light from the viewer with sharp shadows |
| `bright` | like `matte`, with a little more light where the sky is hidden, so that the faces of a crystal show the colors of its atoms nearly as you gave them |
| `shiny` | shiny spheres with a metallic look, like the pictures of the OSPRay renderer of OVITO: light from a sky and from a wide key light, which is reflected once between the atoms, with soft shadows and small highlights; about three times slower than `matte` |
| `flat` | plain colors with an outline around every atom, as ASE draws atoms; for small systems |

### Settings of a style

You can change any setting of a style by its name, for example
`render(system, style="flat", outline_width=2)`. `style_settings(style)` returns all
settings of a style as a dictionary.

| Setting | Meaning |
|---|---|
| `ambient` | the strength of the ambient light, or with `bounces` the brightness of the sky |
| `base_light` | light that every surface receives, whatever hides it |
| `diffuse` | the strength of the diffuse light of both lights |
| `key`, `fill`, `fill_intensity` | the directions toward the key light and the fill light, and the strength of the fill light. A direction has the components right, up and toward the viewer |
| `specular`, `shininess`, `highlight` | the strength of the highlights, their sharpness, and the direction toward their light, by default that of the key light |
| `metalness` | from 0 to 1; metals reflect less diffuse light and have colored highlights |
| `srgb` | compute the light with the colors as given in sRGB, as the renderers of OVITO do, instead of in linear light; the contrast is stronger |
| `ao_samples`, `ao_distance`, `ao_strength` | the number of rays for ambient occlusion, the distance in Å within which atoms occlude, and the strength. The distance is infinite in `matte` and `bright`, and 3 times the median radius in the other styles |
| `shadows`, `shadow_strength` | whether there are shadows, and how dark they are |
| `light_size` | the angular radius of the key light in radians; 0 is a point, and a wider light has softer shadows |
| `flat` | draw plain colors without light; ambient occlusion still darkens them unless you also set `ao_samples=0` |
| `toon_levels` | the number of levels to which the diffuse light is rounded; 0 for none |
| `outline_width`, `outline_depth`, `outline_color` | the width of the outlines in pixels, at most 100, the smallest difference in depth in Å that has an outline, and the color |
| `fog` | the fraction of the background color mixed in at the far end of the scene |
| `supersample` | the number of rays per pixel along each axis |
| `samples` | the number of rays per subpixel, of which the first goes through the middle and the others through random points; more samples make soft shadows and global illumination smoother |
| `bounces` | the number of reflections for global illumination; 0 for none |

Global illumination computes the light in its own way. With `bounces` above 0, as in
`shiny`, these settings have no effect: `base_light`, `fill`, `fill_intensity`, the three
of ambient occlusion, `shadows`, `shadow_strength`, `flat` and `toon_levels`. If you set one of
them all the same, a warning says so.

A key light with a positive `light_size` casts soft shadows in every style with shadows.
`fast` and `flat` have none. In `fast`, `shadows=True` turns them on. In `flat` you need
`flat=False` as well. Soft shadows look grainy when there are few rays per pixel. Increase
`samples` for a smoother picture. The time increases in proportion.

## On the GPU

`device="gpu"` traces the rays on a GPU. MDAPY uses the native interface of each system:

- **Linux** uses Vulkan. Its loader and driver come with the graphics drivers of NVIDIA,
  AMD and Intel. A build from source needs the headers of Vulkan, as described in
  [Installation](../../getting-started/installation.md#pictures-on-the-gpu).
- **Windows** uses Direct3D 12, which comes with the system.
- **macOS** uses Metal.

`gpu_available()` returns whether there is a GPU. A driver that runs on the CPU, as in a
virtual machine without a GPU, does not count, because the threads of MDAPY are faster
there. `device="auto"` uses these threads in that case.

**Ray tracing units.** MDAPY uses the ray tracing units of a GPU if it has them. On Linux
and Windows these are NVIDIA RTX, AMD Radeon RX 6000 and later, and Intel Arc, where the
units trace every ray. On macOS they are M3 and later, where the units trace the rays of
occlusion and shadows. The environment variable `MDAPY_GPU_RAY_TRACING=0` turns them off.

**The same picture.** The GPU uses the same random samples and the same precision as the
CPU. The pictures are the same, up to rounding at a few edges.

The times for a million atoms at 1920 × 1080 are

| Device | matte | shiny |
|---|---|---|
| Apple M5, GPU | 0.3 s | 1.6 s |
| the same without its ray tracing units | 0.9 s | 2.2 s |
| Apple M5, CPU | 3.9 s | 11.2 s |
| NVIDIA RTX A2000 | 0.4 s | 1.0 s |
| the same without its ray tracing units | 1.2 s | 2.8 s |
| Intel Core i5-12600K, CPU | 4.2 s | 11.8 s |
| NVIDIA RTX 4060 Laptop | 0.2 s | 0.5 s |
| the same without its ray tracing units | 0.7 s | 1.5 s |
| AMD Ryzen 9 7945HX, CPU | 2.3 s | 7.4 s |

```python
from mdapy.visualization import gpu_available

device = "gpu" if gpu_available() else "cpu"
picture = render(grains, color=structures, device=device)
```

## Molecules

For organic molecules, choose a representation with bonds. MDAPY finds the covalent bonds
from the elements. The example draws benzene in three representations:

```python
import numpy as np

# benzene: C-C 1.39 Å, C-H 1.09 Å
angles = np.arange(6) * np.pi / 3
ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(6)], axis=1)
benzene = mp.System(
    np.vstack([1.39 * ring, 2.48 * ring]), elements=["C"] * 6 + ["H"] * 6
)
drawn = {
    representation: render(
        benzene,
        representation=representation,
        box=False,
        view=(0.3, 0.6, -1.0),
        style="shiny",
        width=520,
        height=400,
        device="auto",
        legend=True,
    )
    for representation in ("ball_and_stick", "licorice", "space_filling")
}
write_png("images/molecules.png", np.hstack(list(drawn.values())))
```

![Molecules](images/molecules.png)

*Benzene in the representations ball_and_stick, licorice and space_filling, in the shiny
style.*

## Vectors

`vectors` draws an arrow for a vector of each atom, such as its displacement, velocity or
force. The example puts an extra atom at an octahedral site of copper, minimizes the
energy, and draws the displacements of the atoms in the plane of the extra atom:

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import minimize

a = 3.615
crystal = build_crystal("fcc", a, elements="Cu", repeat=(9, 9, 9))
site = np.array([4.5, 4.0, 4.0]) * a  # the middle of an edge of a cubic cell
start = mp.System(np.vstack([crystal["positions"], site]), crystal.box, elements="Cu")
relaxed = minimize(start, EAM.zhou(["Cu"]), max_force=1e-4).system
moved = relaxed["positions"] - start["positions"]
start = start.with_columns(displacement=moved)

distance = np.linalg.norm(start["positions"] - site, axis=1)
plane = np.abs(start["positions.z"] - site[2]) < 0.5
render(
    start,
    "images/vectors.png",
    atoms=plane & (distance < 10.5),
    color=np.linalg.norm(moved, axis=1),
    value_range=(0, 0.2),
    legend="displacement (Å)",
    radius=0.3,
    vectors="displacement",
    vector_scale=5,
    vector_radius=0.08,
    vector_color="atom",
    view="top",
    box=False,
    width=800,
    height=700,
)
```

![Displacements around an extra atom](images/vectors.png)

*The displacements of copper atoms around an extra atom in the middle of a (001) plane.
The arrows start at the original positions, are five times as long as the displacements,
and are colored by their length. The four nearest neighbors in this plane move outward by
0.44 Å, the next ones by 0.13 Å, and the others by less.*

The arrows look like those of the vector display of OVITO with normal shading. The shaft
has the radius `vector_radius`, which is the arrow width of OVITO. The head is 2.5 times
as wide and 4.5 times as long as that radius. An arrow shorter than its head is only a
cone, narrowed in proportion. By default OVITO draws flat arrows that face the viewer.
Zero vectors have no arrow, and neither have atoms that are not drawn.

[Vibrations and magnetic structures](vibrations-and-moments.md) draws the displacements of
phonons and magnetic moments in this way.

## Scenes

A `Scene` is a picture that you build from spheres, cylinders and polygons:

```python
import numpy as np
from mdapy.visualization import Scene

scene = Scene()
scene.add_spheres([[0, 0, 0], [2.5, 0, 0]], 1.0, [[0.8, 0.5, 0.2], [0.2, 0.5, 0.8]])
scene.add_cylinders([[0, 0, 0]], [[2.5, 0, 0]], 0.3, (0.5, 0.5, 0.5))
scene.add_triangles([[[-2, -2, -1.5], [4, -2, -1.5], [1, 3, -1.5]]], "gray", alpha=0.5)
picture = scene.render(width=400, height=300, style="shiny", view="front")
```

| Method | Adds |
|---|---|
| `add_spheres(centers, radii, colors, *, ids=None)` | spheres |
| `add_cylinders(starts, ends, radii, colors, *, ids=None)` | cylinders without caps |
| `add_triangles(vertices, colors, *, alpha=1.0, ids=None)` | (T, 3, 3) triangles, visible from both sides, opaque or transparent |
| `add_polygons(vertices, corner_offsets, corners, colors, *, alpha=1.0, ids=None)` | convex polygons, in the layout of `VoronoiPolyhedra` |
| `add_box(box, *, radius=0.15, color="black")` | the twelve edges of a box |

Outlines separate objects with different `ids`. These functions help to build a scene:

- `write_png(path, image)` writes a uint8 picture, (H, W, 4) RGBA or (H, W, 3) RGB.
- `voxel_faces(values, box)` returns the cells of a grid as triangles on the faces of the
  box, for `mesh`, as described in [Isosurfaces and voxels](../isosurface.md).
- `colormap(values, name, value_range)`, `element_colors(elements)` and
  `element_radii(elements, kind="display")` return the colors and radii that `render`
  uses.

## In a notebook

`render` returns the picture as an array. `show_image` shows it in a notebook such as
Jupyter, without saving a file. It also takes a PNG or JPEG file. `width` sets the width
on the page in pixels. The function needs IPython.

<!-- skip-test -->
```python
from mdapy.visualization import render, show_image

show_image(render(system))
show_image("picture.png", width=400)
```

## Results

`render` and `Scene.render` return a (height, width, 4) uint8 array of RGBA pixels in
sRGB, with the rows from the top. The result is the same for any number of threads.

## Errors

The functions of this page raise `InvalidParameter`

- when a style, view, colormap, color or option is unknown;
- when an option is out of its range, such as a `zoom` that is not positive or an
  `outline_width` above 100;
- when the width or the height is not positive, or is above the limits below;
- when an array has the wrong shape;
- when an opacity is not from 0 to 1;
- when a polygon has fewer than three corners;
- when an id is negative;
- when `atoms` is not a valid mask or indices;
- when `device="gpu"` is used and there is no GPU.

`render` raises `MissingProperty` with `bonds="topology"` when the topology of the system
has no bonds.

**Limits.** A picture has at most 8192 pixels on a side, and `supersample` times this side
is at most 16384. Larger pictures can use up the memory. A picture of 8192 × 8192 pixels
with `supersample=2` takes about 5 GB, and each doubling of the side takes four times as
much.

## Definition

**The rays.** Each pixel traces `supersample`² × `samples` rays from an orthographic or a
perspective camera. A bounding volume hierarchy of the objects finds the nearest hit. The
rays of a pixel are averaged, laid over the background and converted to sRGB.

**The light at a hit.** The color of the object, in linear RGB (or as given with `srgb`),
is multiplied by the sum of

- `base_light`;
- the ambient light, weighted by ambient occlusion. This is the fraction of `ao_samples`
  rays that hit nothing closer than `ao_distance`. The rays are cosine-weighted around the
  normal: there is one in each of `ao_samples` rings of equal weight, and they are turned
  by a golden angle from ring to ring;
- the diffuse light of the key light, darkened by its shadow toward a random point of the
  light;
- the diffuse light of the fill light.

A Phong highlight is added: the light from `highlight`, mirrored about the normal toward
the viewer. A metal reflects 1 − 0.6 `metalness` of the diffuse light and has colored
highlights, which is how the rasterizer of OVITO approximates metals.

**Transparency and outlines.** A transparent triangle adds its color, and the ray
continues. An outline is drawn on the pixels of an object beside another one that is
more than `outline_depth` closer, and on the pixels of the background beside any object.

**Global illumination.** With `bounces` above 0, `samples` paths replace the rays of a
subpixel. The first starts through the center of its part of the pixel, and the others
through random points in it. At each surface, a path does the following:

1. It adds the light of the key light, sampled over a disk of the size `light_size` and
   blocked by anything in the way.
2. It continues in a cosine-weighted direction around the normal. The first directions of
   the paths of a subpixel are spread over rings of equal weight.
3. If it leaves the scene, it adds the light of the sky, whose brightness is `ambient`.
   Otherwise it reaches the next surface, and its light is multiplied by the colors of the
   surfaces that it met. This happens for at most `bounces` more surfaces.

This makes shadows soft and corners dark without ambient occlusion, and colors spread to
neighboring surfaces. The noise decreases as the number of samples increases.

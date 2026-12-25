# Visualization

## Pictures

::: mdapy.visualization.render

::: mdapy.visualization.show_image

::: mdapy.visualization.Scene

::: mdapy.visualization.write_png

::: mdapy.visualization.gpu_available

::: mdapy.visualization.STYLES
    options:
      show_attribute_values: false

A mapping from the names of the styles of `render`, `"fast"`, `"matte"`, `"bright"`, `"shiny"` and
`"flat"`, to their lights, shadows and outlines.

::: mdapy.visualization.VIEWS

A mapping from the names of the views of `render` to the direction in which you look and the
direction that points up in the picture.

::: mdapy.visualization.REPRESENTATIONS

A mapping from the names of the representations of `render` to the radii of the atoms, the bonds
and the radius of the bonds in Å.

## Colors, radii and bonds

::: mdapy.visualization.atom_names

::: mdapy.visualization.atom_colors

::: mdapy.visualization.atom_radii

::: mdapy.visualization.color_coding

::: mdapy.visualization.color_by_type

::: mdapy.visualization.TYPE_COLORS
    options:
      show_attribute_values: false

The colors of atom types without elements, a (9, 3) float64 array of red, green and blue from
0 to 1. Type 10 has the color of type 1 again.

::: mdapy.visualization.LABEL_COLORS
    options:
      show_attribute_values: false

The colors of labels, such as the clusters of an analysis, a (12, 3) float64 array of red, green
and blue from 0 to 1.

::: mdapy.visualization.assign_color

::: mdapy.visualization.colormap

::: mdapy.visualization.COLORMAPS
    options:
      show_attribute_values: false

The names of the colormaps that `colormap` accepts: `"rainbow"`, `"viridis"`, `"magma"`,
`"jet"`, `"hot"`, `"blue_white_red"`, `"gray"`, `"plasma"`, `"coolwarm"` and `"labels"`.

::: mdapy.visualization.element_colors

::: mdapy.visualization.element_radii

::: mdapy.visualization.covalent_bonds

::: mdapy.visualization.voxel_faces

::: mdapy.visualization.style_settings

## Movies

::: mdapy.visualization.write_movie

## Plots

::: mdapy.visualization.plot

::: mdapy.visualization.plot.COLORS

The colors of the curves, in this order: eight that readers with color blindness can tell apart.

::: mdapy.visualization.plot.STYLE
    options:
      show_attribute_values: false

A mapping of matplotlib settings for the figures of journals: sans-serif text of 5 to 7 points,
thin lines, and no spines at the top and on the right.

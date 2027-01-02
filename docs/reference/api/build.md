# Structure builder

## Crystals and alloys

::: mdapy.build.build_crystal

::: mdapy.build.STRUCTURES
    options:
      show_attribute_values: false

A mapping from the names of the crystal structures that `build_crystal` accepts to their
cells and sites. `list(STRUCTURES)` lists the names.

::: mdapy.build.random_alloy

::: mdapy.build.sqs_alloy

## Defects

::: mdapy.build.add_vacancies

::: mdapy.build.add_interstitials

::: mdapy.build.substitute

::: mdapy.build.slip

::: mdapy.build.add_vacuum

## Dislocations

::: mdapy.build.insert_dislocation

::: mdapy.build.edge_dislocation

::: mdapy.build.Dislocation

::: mdapy.build.DISLOCATIONS
    options:
      show_attribute_values: false

A mapping from the names of the dislocations of bcc, fcc and diamond crystals, such as
`"bcc screw"`, to their `Dislocation`. `dislocation_cylinder` and `dislocation_quadrupole`
accept these names, and `list(DISLOCATIONS)` lists them.

::: mdapy.build.dislocation_cylinder

::: mdapy.build.dislocation_quadrupole

## Polycrystals

::: mdapy.build.build_polycrystal

::: mdapy.build.random_rotations

::: mdapy.build.rotations_about

::: mdapy.build.gradient_seeds

::: mdapy.build.twin_lamellae

::: mdapy.build.add_graphene

## Molecules

::: mdapy.build.pack_molecules

::: mdapy.build.Sphere

::: mdapy.build.Cylinder

::: mdapy.build.Block

::: mdapy.build.build_molecule

::: mdapy.build.MOLECULES
    options:
      show_attribute_values: false

The names of the molecules that `build_molecule` and `pack_molecules` accept.

## Ice

::: mdapy.build.build_ice

## Grain boundaries

::: mdapy.build.GrainBoundary

::: mdapy.build.TwinBoundary

::: mdapy.build.coincidence_boundaries

::: mdapy.build.build_bicrystal

## Transforming

::: mdapy.transform.replicate

::: mdapy.transform.wrap

::: mdapy.transform.unwrap

::: mdapy.transform.orthogonal_cell

::: mdapy.transform.affine

::: mdapy.transform.combine

::: mdapy.transform.slice

::: mdapy.transform.slice_mask

::: mdapy.transform.create_bonds

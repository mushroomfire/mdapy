# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Cells from lattice parameters, and the images of a site by symmetry
operations: for CIF files and for crystals built from a space group."""

import numpy as np


def cell_matrix(a, b, c, alpha, beta, gamma) -> np.ndarray:
    """Lattice vectors of cell parameters: a along x, b in the xy plane."""
    cosines = []
    for angle in (alpha, beta, gamma):
        # right angles exactly, so that orthogonal cells stay so
        cosines.append(0.0 if abs(angle - 90.0) < 1e-10 else np.cos(np.radians(angle)))
    ca, cb, cg = cosines
    sg = np.sin(np.radians(gamma))
    cy = (ca - cb * cg) / sg
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * cg, b * sg, 0.0],
            [c * cb, c * cy, c * np.sqrt(1.0 - cb * cb - cy * cy)],
        ]
    )


def site_images(
    fraction: np.ndarray,
    error: np.ndarray,
    operations: list,
    matrix: np.ndarray,
    tolerance: float,
    close: float,
) -> list[np.ndarray]:
    """The atoms of a site in the cell: its images by the operations. Images
    closer than tolerance are one atom at their mean, and so are those closer
    than close that the errors of the coordinates may have parted."""
    first: list[np.ndarray] = []  # of each atom, the first image and its rotation,
    rotations: list[np.ndarray] = []
    offsets: list[list[np.ndarray]] = []  # and all its images relative to it
    for rotation, translation in operations:
        image = rotation @ fraction + translation
        image -= np.floor(image)
        if first:
            offset = image - np.array(first)
            offset -= np.round(offset)
            distance = np.linalg.norm(offset @ matrix, axis=1)
            allowed = np.abs(rotation - np.array(rotations)) @ error + 1e-9
            one = (distance < tolerance) | (
                (distance < close) & (np.abs(offset) <= allowed).all(axis=1)
            )
            if one.any():
                k = int(np.flatnonzero(one)[distance[one].argmin()])
                offsets[k].append(offset[k])
                continue
        first.append(image)
        rotations.append(rotation)
        offsets.append([np.zeros(3)])
    sites = [a + np.mean(o, axis=0) for a, o in zip(first, offsets)]
    sites = [s - np.floor(s) for s in sites]
    return [np.where(s < 1.0, s, 0.0) for s in sites]  # a rounding error below 0

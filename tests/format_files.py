# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Files laid out as VASP writes vasprun.xml and XDATCAR, and as LAMMPS writes
binary dumps, written by the tests themselves."""

import struct

import numpy as np

BOXES = {
    0: (0.0, 5.0, -1.0, 5.0, 0.0, 6.0),
    # the bounding box of a box of edges 5 x 6 x 6 with tilts 1, -0.5, 0.25
    1: (-0.5, 6.0, 0.0, 6.25, 0.0, 6.0, 1.0, -0.5, 0.25),
    2: (1.0, 5.0, 0.0, -4.0, 1.0, 0.0, 0.0, 0.5, 6.0, 0.1, 0.2, 0.3),
}
TABLE = np.array(
    [[2, 1, 0.5, 1.5, 2.5, 10.0], [1, 2, 3.0, 4.0, 5.0, -20.0], [3, 1, 1, 1, 1, 0]]
)
NAMES = "id type x y z vx"


def binary_frame(
    order="<",
    step=7,
    shape=0,
    revision=2,
    columns=NAMES,
    units="metal",
    time=None,
    chunks=(2, 1),
    table=TABLE,
    style=b"DUMPCUSTOM",
    boundary=(0, 0, 0, 0, 1, 1),
):
    def pack(form, *values):
        return struct.pack(order + form, *values)

    def text(words):
        return pack("i", len(words)) + words.encode()

    out = b""
    if revision:
        out += pack("q", -len(style)) + style + pack("ii", 1, revision)
    out += pack("qqi6i", step, len(table), shape, *boundary)
    out += pack(f"{len(BOXES[shape])}d", *BOXES[shape])
    out += pack("i", table.shape[1])
    if revision == 2:
        out += text(units) + pack("b", time is not None)
        if time is not None:
            out += pack("d", time)
        out += text(columns)
    out += pack("i", len(chunks))
    row = 0
    for rows in chunks:
        part = table[row : row + rows]
        row += rows
        out += pack("i", part.size) + part.astype(order + "f8").tobytes()
    return out


def varray(name, rows, indent="   "):
    body = "".join(
        f"{indent} <v> {'  '.join(f'{x:16.8f}' for x in row)} </v>\n" for row in rows
    )
    return f'{indent}<varray name="{name}" >\n{body}{indent}</varray>\n'


def structure(lattice, fractions):
    return (
        "  <structure>\n   <crystal>\n"
        + varray("basis", lattice)
        + '    <i name="volume">  1.0 </i>\n   </crystal>\n'
        + varray("positions", fractions)
        + "  </structure>\n"
    )


def energies(free, indent="  "):
    return (
        f'{indent}<energy>\n{indent} <i name="e_fr_energy"> {free:.8f} </i>\n'
        f'{indent} <i name="e_wo_entrp"> {free + 0.01:.8f} </i>\n'
        f'{indent} <i name="e_0_energy"> {free + 0.005:.8f} </i>\n{indent}</energy>\n'
    )


def calculation(step, n_scf=3, stress=True, extra=True):
    lattice, fractions, forces, free, pressure = step
    text = " <calculation>\n"
    for k in range(n_scf):
        text += "  <scstep>\n" + energies(free + 1.0 / (k + 1), "   ") + "  </scstep>\n"
    text += structure(lattice, fractions)
    text += varray("forces", forces, "  ")
    if stress:
        text += varray("stress", pressure, "  ")
    text += energies(free)
    if extra:  # what MDAPY passes over
        text += (
            "  <eigenvalues>\n   <array>\n    <set><set comment='spin 1'>"
            "<r> 1.0 1.0 </r></set></set>\n   </array>\n  </eigenvalues>\n"
        )
    return text + " </calculation>\n"


def vasprun_text(
    steps,
    species=("Si", "Si", "O"),
    parameters=(("NELM", 60), ("ISIF", 3), ("PSTRESS", 0.0)),
    **options,
):
    lattice, fractions = steps[0][:2]
    rc = "".join(f"    <rc><c>{s:2s}</c><c>   1</c></rc>\n" for s in species)
    items = "".join(f'   <i name="{k}"> {v} </i>\n' for k, v in parameters)
    return (
        '<?xml version="1.0" encoding="ISO-8859-1"?>\n<modeling>\n'
        ' <generator>\n  <i name="program" type="string">vasp </i>\n </generator>\n'
        f' <parameters>\n  <separator name="general" >\n{items}  </separator>\n'
        " </parameters>\n"
        ' <kpoints>\n  <varray name="kpointlist" >\n   <v> 0 0 0 </v>\n  </varray>\n'
        '  <varray name="weights" >\n   <v> 1 </v>\n  </varray>\n </kpoints>\n'
        f" <atominfo>\n  <atoms> {len(species)} </atoms>\n"
        f'  <array name="atoms" >\n   <set>\n{rc}   </set>\n  </array>\n </atominfo>\n'
        + structure(lattice, fractions).replace(
            "<structure>", '<structure name="initialpos" >'
        )
        + "".join(calculation(s, **options) for s in steps)
        + structure(lattice, fractions).replace(
            "<structure>", '<structure name="finalpos" >'
        )
        + "</modeling>\n"
    )


def steps(count=3, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        lattice = np.array([[4.0, 0, 0], [0.5, 4.2, 0], [0.1, 0.2, 4.4]]) * (
            1 + 0.01 * k
        )
        pressure = rng.normal(size=(3, 3)) * 10
        out.append(
            (
                np.round(lattice, 8),
                np.round(rng.random((3, 3)), 8),
                np.round(rng.normal(size=(3, 3)), 8),
                round(-20.0 - k, 8),
                np.round(pressure + pressure.T, 8),
            )
        )
    return out


BOX = np.array([[4.0, 0, 0], [1.0, 4.0, 0], [0.0, 0.0, 5.0]])


def xdatcar_frames(count=3):
    rng = np.random.default_rng(2)
    return [np.round(rng.random((3, 3)), 8) for _ in range(count)]


def header(box, scale="1.0", species="Si O"):
    rows = "".join(f"  {a:12.6f}{b:12.6f}{c:12.6f}\n" for a, b, c in box)
    names = f"   {species}\n" if species else ""
    return f"unknown system\n   {scale}\n{rows}{names}     2     1\n"


def configuration(k, fractions):
    return f"Direct configuration={k:6d}\n" + "".join(
        f"  {a:.8f}  {b:.8f}  {c:.8f}\n" for a, b, c in fractions
    )


def xdatcar(every, boxes=None, **options):
    if boxes is None:
        return header(BOX, **options) + "".join(
            configuration(k, f) for k, f in enumerate(every, 1)
        )
    return "".join(
        header(box, **options) + configuration(k, f)
        for k, (box, f) in enumerate(zip(boxes, every), 1)
    )

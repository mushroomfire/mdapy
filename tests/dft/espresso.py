# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""Quantum ESPRESSO's pw.x run live as the reference of the tests of the DFT:
the same cell, pseudopotentials, cutoffs, k-points (given one by one, without
symmetry) and smearing; its energies (hartree) and eigenvalues (hartree, per
k-point) read from its output. The tests skip without pw.x on the PATH or
without the pseudopotentials in MDAPY_PSEUDO_DIR.

Its runs take most of the time of these tests on the processor, and depend on
their input alone. With a folder in MDAPY_REFERENCE_CACHE what they gave is
kept there and read back for the same input, the same pseudopotentials and the
same programs (_kept); without it, the default, every run is live."""

import functools
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from mdapy.calculators._dft import loader

RY = 0.5  # hartree
EV = 1 / 27.211386245988  # hartree

_SMEARING = {
    "gaussian": "gaussian",
    "methfessel-paxton": "m-p",
    "marzari-vanderbilt": "m-v",
    "fermi-dirac": "f-d",
}


def pseudo(name: str) -> Path:
    """The path of a pseudopotential in MDAPY_PSEUDO_DIR, or a skip."""
    folder = os.environ.get("MDAPY_PSEUDO_DIR")
    if not folder or not (Path(folder) / name).is_file():
        pytest.skip(f"{name} not in MDAPY_PSEUDO_DIR")
    return Path(folder) / name


def _programs() -> list[str]:
    """The digests of the programs that the runs call, "" for one missing."""
    found = [shutil.which(x) for x in ("pw.x", "ph.x", "pp.x", "dos.x", "projwfc.x")]
    return [_digest(p) if p else "" for p in (*found, os.environ.get("MDAPY_PW_LIBXC"))]


@functools.lru_cache(maxsize=None)
def _digest(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tuples(value):
    """What json read, with the tuples that it wrote as lists."""
    if isinstance(value, list):
        return tuple(_tuples(x) for x in value)
    return value


def _kept(run):
    """A run of the programs, a function of its arguments alone that returns
    texts: made once in a process and, with MDAPY_REFERENCE_CACHE, once for
    its source, its arguments, the programs and the pseudopotentials that its
    inputs name. A run that fails or skips is not kept."""

    @functools.lru_cache(maxsize=None)
    def kept(*args, **kwargs):
        folder = os.environ.get("MDAPY_REFERENCE_CACHE")
        if not folder:
            return run(*args, **kwargs)
        given = repr((args, sorted(kwargs.items())))
        names = sorted(set(re.findall(r"[^\s'\"\\/]+\.upf", given, re.I)))
        where = sorted(set(re.findall(r"pseudo_dir *= *\\?['\"]([^'\"\\]+)", given)))
        files = [
            _digest(str(p)) for d in where for n in names if (p := Path(d, n)).is_file()
        ]
        if len(files) != len(names):  # not all found in one folder: live
            return run(*args, **kwargs)
        for d in where:  # the same files elsewhere are the same run
            given = given.replace(d, "")
        key = json.dumps([inspect.getsource(run), given, names, files, _programs()])
        target = Path(
            folder, f"{run.__name__}-{hashlib.sha256(key.encode()).hexdigest()}.json"
        )
        if target.is_file():
            return _tuples(json.loads(target.read_text()))
        result = run(*args, **kwargs)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(f".{os.getpid()}.part")
        part.write_text(json.dumps(result))
        part.replace(target)
        return result

    return kept


@_kept
def _run(
    text: str, folder: str, threads: int = 4, bands: str | None = None,
    dos: tuple[str, ...] = (), libxc: bool = False,
) -> tuple:  # fmt: skip
    """pw.x of an input: its output and its XML data file; with bands, the
    input of a second run in the same folder (the bands at the density of the
    first), also the XML of that one; with dos, inputs of dos.x run after the
    second, which write dos0.dat, dos1.dat, ..., also the texts of those. With
    libxc, the pw.x built with libxc that MDAPY_PW_LIBXC names, for the
    functionals of libxc alone (r2SCAN): libxc 7 or newer, or one configured with
    --disable-fhc. Older ones cap sigma at 8 n tau, which pw.x turns off from 7
    on, and the stress of iron is off by 3e-6."""
    exe = os.environ.get("MDAPY_PW_LIBXC") if libxc else shutil.which("pw.x")
    if exe is None:
        pytest.skip("no pw.x" + (" with libxc (MDAPY_PW_LIBXC)" if libxc else ""))
    if dos and shutil.which("dos.x") is None:
        pytest.skip("no dos.x")
    with tempfile.TemporaryDirectory() as work:
        Path(work, "pw.in").write_text(text)
        # three hours: HSE06 of spinors (test_hse) took more than one on 16
        # cores shared with other workers of pytest
        out = subprocess.run(
            [exe, "-in", "pw.in"], cwd=work, capture_output=True, text=True,
            env={**os.environ, "OMP_NUM_THREADS": str(threads)}, check=True, timeout=10800,
        ).stdout  # fmt: skip
        if "convergence has been achieved" not in out:
            raise RuntimeError("pw.x did not converge:\n" + out[-3000:])
        xml = Path(work, "tmp", "pwscf.save", "data-file-schema.xml").read_text()
        if bands is not None:

            def again(given):
                Path(work, "bands.in").write_text(given)
                return subprocess.run(
                    [exe, "-in", "bands.in"], cwd=work, capture_output=True, text=True,
                    env={**os.environ, "OMP_NUM_THREADS": str(threads)}, check=False,
                    timeout=1800,
                ).stdout  # fmt: skip

            second = again(bands)
            if "JOB DONE" not in second or "not converged" in second:
                raise RuntimeError("the bands of pw.x:\n" + second[-3000:])
            found = Path(work, "tmp", "pwscf.save", "data-file-schema.xml").read_text()
            if not dos:
                return out, xml, found
            texts = []
            for i, settings in enumerate(dos):
                Path(work, f"dos{i}.in").write_text(settings)
                subprocess.run(
                    [shutil.which("dos.x"), "-in", f"dos{i}.in"], cwd=work, capture_output=True,
                    text=True, env={**os.environ, "OMP_NUM_THREADS": str(threads)}, check=True,
                    timeout=1800,
                )  # fmt: skip
                texts.append(Path(work, f"dos{i}.dat").read_text())
            return out, xml, found, tuple(texts)
    return out, xml


@_kept
def _forcet_run(first: str, passes: tuple[str, ...], threads: int) -> tuple:
    """pw.x of the input first, then of each of passes from its own copy of
    the save folder of the first (outdir ./tmp1, ./tmp2, ...): lforcet writes
    the turned density back into the folder, which the next direction would
    turn again. Their outputs and the XML data file of the first."""
    exe = shutil.which("pw.x")
    if exe is None:
        pytest.skip("no pw.x")
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    outs = []
    with tempfile.TemporaryDirectory() as work:
        for i, text in enumerate((first, *passes)):
            if i:
                shutil.copytree(Path(work, "tmp"), Path(work, f"tmp{i}"))
                text = text.replace("outdir = './tmp'", f"outdir = './tmp{i}'")
            Path(work, f"pw{i}.in").write_text(text)
            outs.append(subprocess.run(
                [exe, "-in", f"pw{i}.in"], cwd=work, capture_output=True, text=True, env=env,
                check=True, timeout=1800,
            ).stdout)  # fmt: skip
            if not i:
                xml = Path(work, "tmp", "x.save", "data-file-schema.xml").read_text()
    if "convergence has been achieved" not in outs[0]:
        raise RuntimeError("pw.x did not converge:\n" + outs[0][-3000:])
    return tuple(outs), xml


def force_theorem(cell, positions, symbol, file, cutoff, mesh, sigma, moment, directions,
                  bands, grid, extra="", threads=8):  # fmt: skip
    """pw.x's force theorem (lforcet) on atoms of one element: the collinear
    field of a cell (rows, bohr) and fractional positions, the UPF file
    (fully relativistic ones averaged by pw.x), a cutoff in hartree, a mesh
    through Γ with QE's symmetry, Gaussian smearing of sigma (hartree), the
    first moment of each atom (Bohr magnetons) and the FFT grid; then for each
    direction (Cartesian) the magnetization of the field turned along it and
    one pass of bands (spinors with spin-orbit coupling, every band
    converged). The energy and Fermi level of the field, and of the
    directions their band energies (QE's eband), Fermi levels, hartree, and
    k-points. extra adds settings to the namelist &system."""
    from mdapy.calculators._dft.upf import read_upf

    head = [
        "&control",
        f"  prefix = 'x', outdir = './tmp', pseudo_dir = '{Path(file).parent}',",
        "  calculation = 'scf'",
        "/",
        "&system",
        f"  ibrav = 0, nat = {len(positions)}, ntyp = 1, ecutwfc = {cutoff / RY:.10f},",
        f"  nr1 = {grid[0]}, nr2 = {grid[1]}, nr3 = {grid[2]},",
        f"  occupations = 'smearing', smearing = 'gaussian', degauss = {sigma / RY:.12f},",
        *([f"  {extra},"] if extra else []),
    ]
    tail = [
        "ATOMIC_SPECIES",
        f"  {symbol} 1.0 {Path(file).name}",
        "CELL_PARAMETERS bohr",
        *[" ".join(f"{x:.15f}" for x in row) for row in cell],
        "ATOMIC_POSITIONS crystal",
        *[f"  {symbol} " + " ".join(f"{x:.15f}" for x in p) for p in positions],
        "K_POINTS automatic",
        " ".join(str(int(n)) for n in mesh) + " 0 0 0",
        "",
    ]
    start = moment / read_upf(file).valence
    first = "\n".join([*head, f"  nspin = 2, starting_magnetization(1) = {start:.12f}", "/",
                       "&electrons", "  conv_thr = 1e-13", "/", *tail])  # fmt: skip
    passes = []
    for u in np.asarray(directions, dtype=float):
        u = u / np.linalg.norm(u)
        theta, phi = np.degrees(np.arccos(u[2])), np.degrees(np.arctan2(u[1], u[0]))
        passes.append("\n".join([
            *head, "  noncolin = .true., lspinorb = .true., lforcet = .true.,",
            f"  angle1(1) = {theta:.12f}, angle2(1) = {phi:.12f}, starting_magnetization(1) = {start:.12f},",
            f"  nbnd = {int(bands)}", "/", "&electrons", "  conv_thr = 1e-13, diago_full_acc = .true.", "/", *tail,
        ]).replace("calculation = 'scf'", "calculation = 'nscf'"))  # fmt: skip
    outs, xml = _forcet_run(first, tuple(passes), threads)
    found = [re.findall(r"eband, Ef \(eV\) =\s+(\S+)\s+(\S+)", out) for out in outs[1:]]
    if not all(found):
        raise RuntimeError(
            "pw.x's force theorem:\n" + outs[1 + found.index([])][-3000:]
        )
    return {
        "energy": float(re.findall(r"^!\s+total energy\s+=\s+(-?\d+\.\d+) Ry", outs[0], re.M)[-1]) * RY,
        # of the XML: the output rounds it to 1e-4 eV
        "fermi": float(re.search(r"<fermi_energy>\s*(\S+)\s*</fermi_energy>", xml)[1]),
        "band": np.array([float(f[-1][0]) for f in found]) * EV,
        "fermis": np.array([float(f[-1][1]) for f in found]) * EV,
        "kpoints": [int(re.findall(r"number of k points=\s+(\d+)", out)[0]) for out in outs[1:]],
    }  # fmt: skip


@_kept
def _plots_run(text: str, threads: int, inputs: tuple[str, ...]) -> tuple:
    """pw.x of an input, then pp.x with each of inputs, which writes plot0,
    plot1, ... (filplot, ten digits): the output, the XML data file and the
    texts of those files."""
    exe, post = shutil.which("pw.x"), shutil.which("pp.x")
    if exe is None or post is None:
        pytest.skip("no pw.x or pp.x")
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    with tempfile.TemporaryDirectory() as work:
        Path(work, "pw.in").write_text(text)
        out = subprocess.run([exe, "-in", "pw.in"], cwd=work, capture_output=True,
                             text=True, env=env, check=True, timeout=1800).stdout  # fmt: skip
        if "convergence has been achieved" not in out:
            raise RuntimeError("pw.x did not converge:\n" + out[-3000:])
        xml = Path(work, "tmp", "pwscf.save", "data-file-schema.xml").read_text()
        cubes = []
        for i, settings in enumerate(inputs):
            Path(work, f"pp{i}.in").write_text(settings)
            subprocess.run([post, "-in", f"pp{i}.in"], cwd=work, capture_output=True,
                           text=True, env=env, check=True, timeout=1800)  # fmt: skip
            cubes.append(Path(work, f"plot{i}").read_text())
        return out, xml, tuple(cubes)


@_kept
def _projwfc_run(text: str, threads: int, settings: str) -> tuple:
    """pw.x of an input, then projwfc.x with the settings of its namelist
    besides prefix, outdir and filpdos: the output and XML of pw.x, the output
    of projwfc.x and the texts of its files of the projected density of
    states by name."""
    exe, post = shutil.which("pw.x"), shutil.which("projwfc.x")
    if exe is None or post is None:
        pytest.skip("no pw.x or projwfc.x")
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    with tempfile.TemporaryDirectory() as work:
        Path(work, "pw.in").write_text(text)
        out = subprocess.run([exe, "-in", "pw.in"], cwd=work, capture_output=True,
                             text=True, env=env, check=True, timeout=1800).stdout  # fmt: skip
        if "convergence has been achieved" not in out:
            raise RuntimeError("pw.x did not converge:\n" + out[-3000:])
        xml = Path(work, "tmp", "pwscf.save", "data-file-schema.xml").read_text()
        Path(work, "projwfc.in").write_text(
            f"&projwfc\n  prefix = 'pwscf', outdir = './tmp', filpdos = 'pdos', {settings}\n/\n"
        )
        projected = subprocess.run([post, "-in", "projwfc.in"], cwd=work, capture_output=True,
                                   text=True, env=env, check=True, timeout=1800).stdout  # fmt: skip
        files = {f.name: f.read_text() for f in Path(work).glob("pdos.pdos_atm*")}
        return out, xml, projected, files


@_kept
def _ph_run(
    text: str, threads: int, settings: str, q: tuple = (0.0, 0.0, 0.0)
) -> tuple:
    """pw.x of an input, then ph.x at the wave vector q (Cartesian, in units
    of 2 pi / alat; Gamma by default) with the settings of its namelist
    besides prefix, outdir and fildyn: the output and XML of pw.x, the output
    of ph.x, the text of its tensors.xml (empty without the response to a
    field) and that of its file of the dynamical matrix (empty without
    phonons)."""
    exe, post = shutil.which("pw.x"), shutil.which("ph.x")
    if exe is None or post is None:
        pytest.skip("no pw.x or ph.x")
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    with tempfile.TemporaryDirectory() as work:
        Path(work, "pw.in").write_text(text)
        out = subprocess.run([exe, "-in", "pw.in"], cwd=work, capture_output=True,
                             text=True, env=env, check=True, timeout=1800).stdout  # fmt: skip
        if "convergence has been achieved" not in out:
            raise RuntimeError("pw.x did not converge:\n" + out[-3000:])
        xml = Path(work, "tmp", "pwscf.save", "data-file-schema.xml").read_text()
        Path(work, "ph.in").write_text(
            f"phonons\n&inputph\n  prefix = 'pwscf', outdir = './tmp', fildyn = 'dyn', {settings}\n/\n"
            + " ".join(f"{x:.15f}" for x in q)
            + "\n"
        )
        response = subprocess.run([post, "-in", "ph.in"], cwd=work, capture_output=True,
                                  text=True, env=env, check=True, timeout=3600).stdout  # fmt: skip
        found = Path(work, "tmp", "_ph0", "pwscf.phsave", "tensors.xml")
        tensors = found.read_text() if found.is_file() else ""
        matrix = Path(work, "dyn").read_text() if Path(work, "dyn").is_file() else ""
        return out, xml, response, tensors, matrix


def dynamical(text: str, atoms: int) -> np.ndarray:
    """The first dynamical matrix of ph.x's file fildyn, in Cartesian axes:
    (3 atoms, 3 atoms) complex, rows and columns 3 I + a, the second
    derivatives of the energy in hartree / bohr^2 (not divided by the
    masses), before the acoustic sum rule."""
    lines = text.split("Dynamical  Matrix in cartesian axes")[1].splitlines()
    out = np.zeros((atoms, 3, atoms, 3), dtype=complex)
    at = 0
    for _ in range(atoms * atoms):
        while len(lines[at].split()) != 2:
            at += 1
        i, j = (int(x) - 1 for x in lines[at].split())
        for a in range(3):
            v = [float(x) for x in lines[at + 1 + a].split()]
            out[i, a, j, :] = np.array(v[0::2]) + 1j * np.array(v[1::2])
        at += 4
    return RY * out.reshape(3 * atoms, 3 * atoms)


def tensors(text: str, atoms: int) -> dict:
    """epsilon (3, 3) (polarization, field) and the Born effective charges
    (atoms, 3, 3) (atom, field, force) of ph.x's tensors.xml, before the
    acoustic sum rule."""

    def values(tag):
        found = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", text, re.S)
        return np.array([float(x) for x in found.group(1).split()])

    epsilon = values("DIELECTRIC_CONSTANT").reshape((3, 3), order="F")
    born = values("EFFECTIVE_CHARGES_EU").reshape((3, 3, atoms), order="F")
    return {"epsilon": epsilon, "born": born.transpose(2, 0, 1)}


def lowdin(text: str) -> dict:
    """The Löwdin charges of an output of projwfc.x: of each atom (from 0)
    its total charge and its charge of each l ("s", "p", "d", "f"), and with
    spin those of each spin and the polarization likewise, as {"charge":
    {atom: {...}}, "up": ..., "down": ..., "polarization": ..., "spilling":
    float}."""
    found = {"charge": {}, "up": {}, "down": {}, "polarization": {}}
    atom = None
    for line in text.splitlines():
        head = re.match(r"\s*Atom #\s*(\d+):\s*total charge\s*=\s*([-\d.]+)", line)
        spin = re.match(r"\s*(spin up|spin down|polarization)\s*=\s*([-\d.]+)", line)
        if head:
            atom, kind, total = int(head.group(1)) - 1, "charge", head.group(2)
        elif spin and atom is not None:
            kind = {"spin up": "up", "spin down": "down"}.get(
                spin.group(1), "polarization"
            )
            total = spin.group(2)
        else:
            continue
        entry = found[kind].setdefault(atom, {"total": float(total)})
        for label, value in re.findall(r"\b([spdf])\s*=\s*([-\d.]+)", line):
            entry[label] = float(value)
    spilling = re.search(r"Spilling Parameter:\s*([-\d.]+)", text)
    found["spilling"] = float(spilling.group(1)) if spilling else None
    return found


def filplot(text: str, grid) -> np.ndarray:
    """The values of a filplot of pp.x on the grid (n1, n2, n3): the last
    n1 n2 n3 numbers of the file, the first index the fastest, as Fortran
    writes them (its cube files keep five digits, these ten)."""
    n1, n2, n3 = grid
    values = np.array(text.split()[-n1 * n2 * n3 :], dtype=float)
    return values.reshape(n3, n2, n1).transpose(2, 1, 0)


def run(cell, positions, symbols, files, cutoff, kpoints, weights, smearing="fixed",
        sigma=0.0, conv_thr=1e-12, extra="", magmoms=None, beta=0.7, maxstep=100,
        symmetric=False, threads=4, hubbard=None, band_kpoints=None, band_count=None,
        dos_mesh=None, dos_inputs=(), plots=(), projwfc=None, control="", libxc=False,
        phonon=None, phonon_q=None, filled=None):  # fmt: skip
    """pw.x of a cell (rows, bohr), fractional positions, symbols and their UPF
    files (by element), a cutoff of the bands in hartree, k-points (fractions
    of the reciprocal vectors) and weights; sigma in hartree; with magmoms (Bohr
    magnetons per atom) collinear spins, a species for each element and moment;
    with magmoms of 3-vectors noncollinear spins (noncolin, angle1 from z and
    angle2 from x), the magnetization then a vector;
    symmetric lets QE use the symmetry of the crystal on the k-points given
    (irreducible ones); threads, those of OpenMP; hubbard, element: (orbital
    label, U in hartree), DFT+U on QE's atomic projectors. A dict of the energies and the eigenvalues ((2,) K,
    bands). With band_kpoints (P, 3), a second run, calculation = "bands", at
    the density of the first: band_count bands at each of them, every one
    converged (diago_full_acc; equal k-points run once), as band_eigenvalues
    ((2,) P, band_count),
    hartree, from its XML data file. With dos_mesh (3,), instead a second run
    calculation = "nscf" on that mesh through Γ, every k-point of it
    (without symmetry), band_count bands each, as mesh_eigenvalues ((2,) K,
    band_count) in the order of the indices of the third vector first, and
    dos.x after it with each of dos_inputs, the settings of its namelist
    &dos besides outdir and fildos: the columns of each output (energy in eV,
    the density of states, up and down with spin, in states per eV, and
    their integral) as dos, a list of (F, 3 or 4) arrays. With plots, numbers
    of pp.x's plot_num, its fields after the first run on the FFT grid of the
    density as plots, a dict of (n1, n2, n3) arrays in pp.x's units (electrons
    per bohr^3, rydberg). With projwfc, the settings of projwfc.x run after
    the first: its Löwdin charges (``lowdin``) as lowdin, its files of the
    projected density of states by name as pdos and its output as projwfc.
    control adds settings to the namelist &control, extra to &system; libxc
    runs the pw.x of MDAPY_PW_LIBXC (a functional of libxc in extra). With
    phonon, the settings of ph.x's namelist run after the first at Gamma: its
    tensors (``tensors``) as dielectric and born, and its output as ph; with
    phonon_q, a wave vector in fractions of the reciprocal vectors, ph.x runs
    there, and its dynamical matrix (``dynamical``) is dynamical. With filled,
    (2, bands) occupations of the bands of spin up and down of one k-point,
    occupations = "from_input", each band by its place."""
    from mdapy.calculators._dft.upf import read_upf

    folder = str(Path(next(iter(files.values()))).parent)
    occupations = (
        'occupations = "fixed"'
        if smearing == "fixed"
        else f'occupations = "smearing", smearing = "{_SMEARING[smearing]}", '
        f"degauss = {sigma / RY:.12f}"
    )
    if filled is not None:
        filled = np.asarray(filled, dtype=float)
        occupations = f'occupations = "from_input", nbnd = {filled.shape[1]}'
    # the species of QE: one per element and first moment
    noncollinear = magmoms is not None and np.ndim(magmoms) == 2
    moments = [0.0] * len(symbols) if magmoms is None else list(magmoms)
    if noncollinear:
        moments = [tuple(float(x) for x in m) for m in magmoms]
    kinds = list(dict.fromkeys(zip(symbols, moments)))
    labels = [f"{el}{i + 1}" for i, (el, _) in enumerate(kinds)]
    spin = ""
    if magmoms is not None and noncollinear:
        valence = {el: read_upf(f).valence for el, f in files.items()}
        parts = []
        for i, (el, m) in enumerate(kinds):
            size = float(np.linalg.norm(m))
            theta = np.degrees(np.arccos(m[2] / size)) if size > 0 else 0.0
            phi = np.degrees(np.arctan2(m[1], m[0])) if size > 0 else 0.0
            parts.append(
                f"starting_magnetization({i + 1}) = {size / valence[el]:.12f}, "
                f"angle1({i + 1}) = {theta:.12f}, angle2({i + 1}) = {phi:.12f}"
            )
        spin = ", noncolin = .true., " + ", ".join(parts)
    elif magmoms is not None:
        valence = {el: read_upf(f).valence for el, f in files.items()}
        spin = ", nspin = 2, " + ", ".join(
            f"starting_magnetization({i + 1}) = {m / valence[el]:.12f}"
            for i, (el, m) in enumerate(kinds)
        )
    b = np.linalg.inv(np.asarray(cell)).T  # rows, without 2 pi
    alat = np.linalg.norm(cell[0])
    cart = np.asarray(kpoints) @ b * alat  # units of 2 pi / alat
    lines = [
        "&control",
        f'  calculation = "scf", pseudo_dir = "{folder}", outdir = "./tmp",',
        "  verbosity = 'high', tprnfor = .true., tstress = .true."
        + (f", {control}" if control else ""),
        "/",
        "&system",
        f"  ibrav = 0, celldm(1) = {alat:.15f}, nat = {len(symbols)}, "
        f"ntyp = {len(kinds)}, ecutwfc = {cutoff / RY:.10f},",
        f"  {occupations}, {'' if symmetric else 'nosym = .true., noinv = .true.,'} {spin} {extra}",
        "/",
        "&electrons",
        f"  conv_thr = {conv_thr}, mixing_beta = {beta}, electron_maxstep = {maxstep}",
        "/",
        "ATOMIC_SPECIES",
        *[
            f"{label} 1.0 {Path(files[el]).name}"
            for label, (el, _) in zip(labels, kinds)
        ],
        "CELL_PARAMETERS alat",
        *[" ".join(f"{x / alat:.15f}" for x in row) for row in cell],
        "ATOMIC_POSITIONS crystal",
        *[
            f"{labels[kinds.index((s, m))]} " + " ".join(f"{x:.15f}" for x in p)
            for s, m, p in zip(symbols, moments, positions)
        ],
        "K_POINTS tpiba",
        str(len(cart)),
        *[
            " ".join(f"{x:.15f}" for x in k) + f" {w:.15f}"
            for k, w in zip(cart, weights)
        ],
    ]
    if filled is not None:  # ten in a line at most, each spin on lines of its own
        lines.append("OCCUPATIONS")
        for row in filled:
            lines += [" ".join(f"{f:.12f}" for f in row[i : i + 10])
                      for i in range(0, len(row), 10)]  # fmt: skip
    if hubbard:
        lines.append("HUBBARD (atomic)")
        for label, (el, _) in zip(labels, kinds):
            if el in hubbard:
                orbital, u = hubbard[el]
                lines.append(f"U {label}-{orbital.lower()} {u / EV:.12f}")
    text = "\n".join(lines) + "\n"
    if phonon is not None:
        wave = (0.0, 0.0, 0.0)
        if phonon_q is not None:
            wave = tuple(float(x) for x in np.asarray(phonon_q, dtype=float) @ b * alat)
        out, xml, response, found, matrix = _ph_run(text, threads, phonon, wave)
        result = parse(out, xml, len(cart))
        result["ph"] = response
        if found:
            got = tensors(found, len(symbols))
            result["dielectric"], result["born"] = got["epsilon"], got["born"]
        if matrix:
            result["dynamical"] = dynamical(matrix, len(symbols))
        return result
    if projwfc is not None:
        out, xml, projected, files = _projwfc_run(text, threads, projwfc)
        result = parse(out, xml, len(cart))
        result["lowdin"] = lowdin(projected)
        result["pdos"] = files
        result["projwfc"] = projected
        return result
    if plots:
        inputs = tuple(
            f"&inputpp\n  prefix = 'pwscf', outdir = './tmp', filplot = 'plot{i}', "
            f"plot_num = {n}\n/\n&plot\n  iflag = 3, output_format = 6, "
            f"fileout = 'pp{i}.cube'\n/\n"
            for i, n in enumerate(plots)
        )
        out, xml, files = _plots_run(text, threads, inputs)
        result = parse(out, xml, len(cart))
        result["plots"] = {n: filplot(f, result["grid"]) for n, f in zip(plots, files)}
        return result
    if dos_mesh is not None:
        return _mesh_run(lines, text, folder, threads, len(cart), cell, alat,
                         dos_mesh, band_count, dos_inputs, hubbard)  # fmt: skip
    if band_kpoints is None:
        out, xml = _run(text, folder, threads, libxc=libxc)
        return parse(out, xml, len(cart))
    # each k-point once, and the bands by cg: the Davidson of pw.x 7.6 gives
    # PAW iron now and then a level at H of bcc that is not there, between the
    # 3s and the 3p levels (-1.918, -1.895, -1.427 Ha in different runs), at
    # times with "S matrix not positive definite", at times without a word;
    # cg in up to 400 iterations, as its 20 leave some of PAW silicon open
    single, where = np.unique(
        np.round(np.asarray(band_kpoints, dtype=float), 12), axis=0, return_inverse=True
    )
    path = single @ b * alat
    first = lines.index("K_POINTS tpiba")
    second = [
        line.replace('calculation = "scf"', 'calculation = "bands"')
        .replace("tprnfor = .true., tstress = .true.", "")
        .replace("ibrav = 0,", f"ibrav = 0, nbnd = {int(band_count)},")
        .replace(
            "conv_thr =",
            "diago_full_acc = .true., diagonalization = 'cg', diago_cg_maxiter = 400, conv_thr =",
        )
        for line in lines[:first]
    ]
    second += ["K_POINTS tpiba", str(len(path))]
    second += [" ".join(f"{x:.15f}" for x in k) + " 1.0" for k in path]
    if hubbard:
        second += lines[lines.index("HUBBARD (atomic)") :]
    out, xml, xml_bands = _run(text, folder, threads, "\n".join(second) + "\n")
    result = parse(out, xml, len(cart))
    found = eigenvalues(xml_bands, len(path))[0]
    result["band_eigenvalues"] = np.take(found, where.reshape(-1), axis=-2)
    return result


def _mesh_run(
    lines, text, folder, threads, nk, cell, alat, mesh, count, inputs, hubbard
):
    """The field of the input text, then pw.x's nscf on a mesh and dos.x
    (run's dos_mesh)."""
    first = lines.index("K_POINTS tpiba")
    second = [
        line.replace('calculation = "scf"', 'calculation = "nscf"')
        .replace("tprnfor = .true., tstress = .true.", "")
        .replace("ibrav = 0,", f"ibrav = 0, nbnd = {int(count)},")
        .replace(
            "conv_thr =",
            "diago_full_acc = .true., diagonalization = 'cg', diago_cg_maxiter = 400, conv_thr =",
        )
        for line in lines[:first]
    ]
    second += ["K_POINTS automatic", " ".join(str(int(n)) for n in mesh) + " 0 0 0"]
    if hubbard:
        second += lines[lines.index("HUBBARD (atomic)") :]
    dos = tuple(
        f"&dos\n  outdir = './tmp', fildos = 'dos{i}.dat', {settings}\n/\n"
        for i, settings in enumerate(inputs)
    )
    out, xml, found, texts = _run(text, folder, threads, "\n".join(second) + "\n", dos)
    result = parse(out, xml, nk)
    counts = np.asarray(mesh, dtype=int)
    eigen = eigenvalues(found, int(counts.prod()))[0]
    # the k-points of QE (2 pi / alat) as fractions of the reciprocal vectors,
    # and their places in the mesh
    bs = ElementTree.fromstring(found).find("output/band_structure")
    k = np.array([[float(x) for x in ks.find("k_point").text.split()]
                  for ks in bs.findall("ks_energies")])  # fmt: skip
    steps = np.round(k @ np.asarray(cell).T / alat * counts).astype(int) % counts
    place = (steps[:, 0] * counts[1] + steps[:, 1]) * counts[2] + steps[:, 2]
    assert sorted(place) == list(range(len(place)))
    order = np.argsort(place)
    result["mesh_eigenvalues"] = np.take(eigen, order, axis=-2)
    result["dos"] = [np.loadtxt(t.splitlines(), comments="#") for t in texts]
    return result


def eigenvalues(xml: str, nk: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The eigenvalues (hartree) and occupations ((2,) K, bands, up then down
    with spin) of the first nk k-points of an XML data file, and the plane
    waves of each."""
    bs = ElementTree.fromstring(xml).find("output/band_structure")
    eigen, occ, pws = [], [], []
    for ks in bs.findall("ks_energies"):
        eigen.append([float(x) for x in ks.find("eigenvalues").text.split()])
        occ.append([float(x) for x in ks.find("occupations").text.split()])
        pws.append(int(ks.find("npw").text))
    eigen, occ = np.array(eigen[:nk]), np.array(occ[:nk])
    if bs.find("lsda").text.strip() == "true":
        # up then down at each k-point
        half = eigen.shape[1] // 2
        eigen = np.stack([eigen[:, :half], eigen[:, half:]])
        occ = np.stack([occ[:, :half], occ[:, half:]])
    return eigen, occ, pws[:nk]


def parse(out: str, xml: str, nk: int) -> dict:
    """The energies (hartree, full precision from the XML data file), the Fermi
    level (with tot_magnetization fermi_levels, those of spin up and down,
    instead), the eigenvalues and occupations (K, bands), the plane waves of
    each k-point and the density grid."""
    root = ElementTree.fromstring(xml)
    energy = root.find("output/total_energy")

    def get(tag):
        node = energy.find(tag)
        return None if node is None else float(node.text)

    result = {
        "energy": get("etot"),
        "band": get("eband"),
        "hartree": get("ehart"),
        "xc": get("etxc"),
        "ewald": get("ewald"),
        "entropy": get("demet"),
        "hxc_density": None,
    }
    # the one-electron energy as QE prints it, the rest of the total
    rest = [result[k] or 0.0 for k in ("hartree", "xc", "ewald", "entropy")]
    result["one_electron"] = result["energy"] - sum(rest)
    bs = root.find("output/band_structure")
    level = bs.find("fermi_energy")
    if level is None:
        level = bs.find("highestOccupiedLevel")
    two = bs.find("two_fermi_energies")
    if two is not None:  # tot_magnetization: a level of spin up and of spin down
        result["fermi_levels"] = np.array([float(x) for x in two.text.split()])
    elif level is not None:  # none with occupations from the input
        result["fermi"] = float(level.text)
    eigen, occ, pws = eigenvalues(xml, nk)
    if bs.find("lsda").text.strip() == "true":
        magnet = root.find("output/magnetization")
        result["magnetization"] = float(magnet.find("total").text)
        result["absolute_magnetization"] = float(magnet.find("absolute").text)
    elif bs.find("noncolin").text.strip() == "true":
        magnet = root.find("output/magnetization")
        result["magnetization"] = np.array(
            [float(x) for x in magnet.find("total_vec").text.split()]
        )
        result["absolute_magnetization"] = float(magnet.find("absolute").text)
    stress = root.find("output/stress")
    if stress is not None:  # QE's sign: -(1/Omega) dE/d epsilon
        result["stress"] = np.array([float(x) for x in stress.text.split()]).reshape(
            3, 3
        )
    forces = root.find("output/forces")
    if forces is not None:
        result["forces"] = np.array([float(x) for x in forces.text.split()]).reshape(
            -1, 3
        )
    result["eigenvalues"] = eigen
    result["occupations"] = occ
    result["plane_waves"] = pws
    grid = re.search(
        r"Dense\s+grid:\s+(\d+) G-vectors\s+FFT dimensions: \(\s*(\d+),\s*(\d+),\s*(\d+)\)",
        out,
    )
    result["dense_g"] = int(grid.group(1))
    result["grid"] = tuple(int(grid.group(i)) for i in (2, 3, 4))
    smooth = re.search(
        r"Smooth grid:\s+(\d+) G-vectors\s+FFT dimensions: \(\s*(\d+),\s*(\d+),\s*(\d+)\)",
        out,
    )
    result["smooth_grid"] = (
        result["grid"]
        if smooth is None
        else tuple(int(smooth.group(i)) for i in (2, 3, 4))
    )
    # DFT+U: the Hubbard energy and the traces of the occupations of each atom
    # as last printed (up, down and total, or the total without spin)
    found = re.findall(r"Hubbard energy\s*=\s*(\S+)\s*Ry", out)
    if found:
        result["hubbard_energy"] = float(found[-1]) * RY
        traces = re.findall(
            r"Tr\[ns\(\s*(\d+)\)\](?:\s*\(up, down, total\))?\s*=((?:\s+[-\d.]+)+)",
            out,
        )
        # the last of each atom, in the order of the atoms; one number, the
        # total, without spin
        latest = {int(row[0]): [float(x) for x in row[1].split()] for row in traces}
        result["hubbard_traces"] = np.array([latest[i] for i in sorted(latest)])
    # PAW: the one-center energy and its parts as QE prints them, rydberg
    found = re.findall(r"one-center paw contrib\.\s*=\s*(\S+)\s*Ry", out)
    if found:
        result["onecenter"] = float(found[-1]) * RY
        for key, label in (("hartree_ae", "PAW hartree energy AE"), ("hartree_ps", "PAW hartree energy PS"),
                           ("xc_ae", "PAW xc energy AE"), ("xc_ps", "PAW xc energy PS")):  # fmt: skip
            part = re.findall(rf"-> {label}\s*=\s*(\S+)\s*Ry", out)
            if part:
                result["paw_" + key] = float(part[-1]) * RY
    # the dipole correction: the last dipole of the cell, e bohr, four decimals
    found = re.findall(r"Dipole\s+(-?[\d.]+) Ry au", out)
    if found:
        result["dipole"] = float(found[-1])
    result["text"] = out
    return result


def _pw_g(rs, a, a1, b1, b2, b3, b4):
    q = 2 * a * (b1 * np.sqrt(rs) + b2 * rs + b3 * rs**1.5 + b4 * rs * rs)
    return -2 * a * (1 + a1 * rs) * np.log1p(1 / q)


def rounded_gamma(result, cell, positions, kinds, pseudos, density_cutoff) -> float:
    """E_c(gamma = 0.031091) - E_c(gamma = (1 - ln 2) / pi^2) of PBE on the
    PW92 correlation of the paper, on the spin densities of our result with
    the core charge. QE's spin-polarized PBE takes the rounded gamma and its
    paramagnetic PBE the exact one; the energy, stationary in the density,
    moves by this difference to first order."""
    import math

    from mdapy.calculators._dft import scf

    _dft = loader.module()
    grid = result["grid"]
    miller, _, _, _ = _dft.sphere(cell, [0.0, 0.0, 0.0], density_cutoff, grid)
    _, core_g, _, _ = scf.radial_parts(
        np.asarray(cell), np.asarray(positions, dtype=float), kinds, pseudos, miller
    )
    density = result["density"]
    if len(density) == 4:  # noncollinear: the spins along m
        size = np.linalg.norm(density[1:], axis=0)
        up, down = 0.5 * (density[0] + size), 0.5 * (density[0] - size)
    else:
        up, down = density
    n = up + down + (0.0 if core_g is None else scf.on_grid(core_g, miller, grid))
    m = up - down
    # |grad n|^2 from the components of n on the sphere, as the GPU's
    index = np.mod(miller, grid)
    components = np.fft.fftn(n)[index[:, 0], index[:, 1], index[:, 2]] / n.size
    g = miller @ (2 * math.pi * np.linalg.inv(cell).T)
    grad2 = np.zeros(grid)
    for j in range(3):
        box = np.zeros(grid, dtype=complex)
        box[index[:, 0], index[:, 1], index[:, 2]] = 1j * g[:, j] * components
        grad2 += (np.fft.ifftn(box).real * n.size) ** 2
    keep = n > 1e-10
    volume = abs(np.linalg.det(cell))
    return float(
        gamma_difference(n[keep], m[keep], grad2[keep]).sum() * volume / up.size
    )


def gamma_difference(n, m, grad2):
    """n (H(gamma = 0.031091) - H(gamma = (1 - ln 2) / pi^2)) of PBE at points
    of density n > 0, magnetization m and |grad n|^2, with the PW92
    correlation of the paper."""
    import math

    zeta = np.clip(m / n, -1 + 1e-12, 1 - 1e-12)
    rs = (3 / (4 * math.pi * n)) ** (1 / 3)
    e0 = _pw_g(rs, 0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    e1 = _pw_g(rs, 0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    alpha = -_pw_g(rs, 0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
    fz = ((1 + zeta) ** (4 / 3) + (1 - zeta) ** (4 / 3) - 2) / (2 ** (4 / 3) - 2)
    ec = e0 + alpha * fz / 1.709921 * (1 - zeta**4) + (e1 - e0) * fz * zeta**4
    phi3 = (0.5 * ((1 + zeta) ** (2 / 3) + (1 - zeta) ** (2 / 3))) ** 3
    kf = (3 * math.pi**2 * n) ** (1 / 3)
    t2 = grad2 / (4 * phi3 ** (2 / 3) * (4 * kf / math.pi) * n * n)
    beta = 0.06672455060314922

    def h(gamma):
        a = beta / gamma / (np.exp(-ec / (gamma * phi3)) - 1)
        at2 = a * t2
        return (
            gamma
            * phi3
            * np.log1p(beta / gamma * t2 * (1 + at2) / (1 + at2 + at2 * at2))
        )

    exact = (1 - math.log(2)) / math.pi**2
    return n * (h(0.031091) - h(exact))

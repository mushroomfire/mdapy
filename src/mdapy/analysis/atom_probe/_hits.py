# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""What the detector of an atom probe records."""

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from mdapy.analysis.atom_probe._checks import number
from mdapy.core.system import System
from mdapy.errors import InvalidParameter


@dataclass(frozen=True, eq=False, repr=False)
class DetectorHits:
    """The ions of an atom probe in the order in which they left, from
    ``evaporate`` or from an experiment.

    For a measurement give ``x``, ``y`` and what else was recorded. ``hits[mask]``
    is a selection, with ``remaining`` None.

    Parameters
    ----------
    x, y : numpy.ndarray
        (M,) float64 the place on the detector in mm from its center, a plane
        across the axis of the tip. NaN for an ion that does not fly towards
        the plane.
    flight_length : float64, optional
        The distance from the tip to the detector in mm. Default 100.
    element : numpy.ndarray, optional
        (M,) str the element of each ion.
    voltage : numpy.ndarray, optional
        (M,) float64 the voltage of the tip when each ion left in kV.
    detected : numpy.ndarray, optional
        (M,) bool the ions on the detector. Default those with finite ``x`` and
        ``y``.
    direction : numpy.ndarray, optional
        (M, 3) float64 the direction of each ion at the end of its flight, a
        unit vector. Default from ``x`` and ``y``.
    atom : numpy.ndarray, optional
        (M,) int64 the index of the atom in the tip.
    site : numpy.ndarray, optional
        (M, 3) float64 where the atom was in the tip in Å.
    remaining : System, optional
        The tip that is left.

    Raises
    ------
    InvalidParameter
        For arrays of different lengths, and for a flight length or voltages
        that are not positive.
    """

    x: np.ndarray
    y: np.ndarray
    flight_length: float = 100.0
    element: np.ndarray | None = None
    voltage: np.ndarray | None = None
    detected: np.ndarray | None = None
    direction: np.ndarray | None = None
    atom: np.ndarray | None = None
    site: np.ndarray | None = None
    remaining: System | None = None

    def __post_init__(self) -> None:
        length = number(self.flight_length, "flight_length", above=0)
        x = np.array(self.x, dtype=np.float64)
        y = np.array(self.y, dtype=np.float64)
        if x.ndim != 1 or y.shape != x.shape:
            raise InvalidParameter("x and y are (M,) numbers, as many of each")
        n = len(x)
        made: dict[str, Any] = {"x": x, "y": y, "flight_length": length}
        kinds: tuple[tuple[str, Any, tuple[int, ...]], ...] = (
            ("element", None, (n,)),
            ("voltage", np.float64, (n,)),
            ("detected", bool, (n,)),
            ("direction", np.float64, (n, 3)),
            ("atom", np.int64, (n,)),
            ("site", np.float64, (n, 3)),
        )
        for name, kind, shape in kinds:
            value = getattr(self, name)
            if value is None:
                continue
            value = np.array(value, dtype=kind)
            if value.shape != shape:
                raise InvalidParameter(
                    f"{name} has the shape {value.shape}, not {shape} as {n} ions need"
                )
            made[name] = value
        finite = np.isfinite(x) & np.isfinite(y)
        made["detected"] = made.get("detected", finite) & finite
        if self.direction is None:
            towards = np.stack([x, y, np.full(n, length)], axis=1)
            made["direction"] = towards / np.linalg.norm(towards, axis=1)[:, None]
        if self.voltage is not None and not (made["voltage"] > 0).all():
            raise InvalidParameter("voltage must be positive, in kV")
        for name, value in made.items():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        """The number of ions, with those that miss the detector."""
        return len(self.x)

    def __getitem__(self, ions: Any) -> "DetectorHits":
        """Some of the ions.

        Parameters
        ----------
        ions : numpy.ndarray or slice
            (M,) bool a mask, int64 indices, or a slice.

        Returns
        -------
        DetectorHits
            These ions, without ``remaining``.
        """
        if isinstance(ions, (int, np.integer)):
            raise InvalidParameter("hits take a mask, an array of indices or a slice")
        chosen = {
            f.name: value[ions]
            for f in fields(self)
            if isinstance(value := getattr(self, f.name), np.ndarray)
        }
        return DetectorHits(flight_length=self.flight_length, **chosen)

    def map(
        self, bins: int = 200, width: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The number of detected ions in squares of the detector.

        Parameters
        ----------
        bins : int64, optional
            The squares along x and along y. Default 200.
        width : float64, optional
            The side of the map in mm, with the center of the detector in its
            middle. Default as wide as the outermost ion needs.

        Returns
        -------
        counts : numpy.ndarray
            (bins, bins) int64 the ions in each square, x along the first axis.
        edges : numpy.ndarray
            (bins + 1,) float64 the edges of the squares in mm, along both.

        Raises
        ------
        InvalidParameter
            For a number of squares or a width that is not positive, and
            without detected ions.
        """
        if (
            isinstance(bins, bool)
            or not isinstance(bins, (int, np.integer))
            or bins < 1
        ):
            raise InvalidParameter(f"bins must be a positive integer, not {bins!r}")
        x, y = self.x[self.detected], self.y[self.detected]
        if not len(x):
            raise InvalidParameter("no ion was detected")
        if width is not None:
            half = 0.5 * number(width, "width", above=0)
        else:
            half = float(max(np.abs(x).max(), np.abs(y).max(), 1e-9))
        edges = np.linspace(-half, half, bins + 1)
        counts = np.histogram2d(x, y, bins=(edges, edges))[0]
        return counts.astype(np.int64), edges

    def __repr__(self) -> str:
        parts = f"{len(self)} ions, {int(self.detected.sum())} detected"
        if self.element is not None and self.detected.any():
            kinds, count = np.unique(self.element[self.detected], return_counts=True)
            parts += ": " + ", ".join(f"{k} {c}" for k, c in zip(kinds, count))
        return f"DetectorHits({parts})"

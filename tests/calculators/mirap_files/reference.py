# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The reference of mirap for a model file: per-atom energies, forces and
per-atom virials in float64 by autograd (mirap.export.energy_from_file, the
evaluator written the way the kernels compute).

Run with mirap installed (not in the test environment):
    python reference.py MODEL.txt MODEL.pt STRUCTURES.npz OUT.npz
STRUCTURES.npz holds, for k = 0 .. count - 1, positions{k} (n, 3), cell{k}
(3, 3, lattice vectors as rows), species{k} (n,) element symbols, and count.
OUT.npz gets energies{k} (n,), forces{k} (n, 3), virial{k} (3, 3) and, for a
model with at most one message layer, virials{k} (n, 3, 3): the centroid
virials, [a][b] = sum r_a F_b.
"""

import sys

import numpy as np
import torch
from mirap.common import ops
from mirap.export import energy_from_file, read_mirap
from mirap.model import MIRAPConfig, geometry_args, message_virial
from mirap.train import build_store


def reference(m, config, frame, moments=None):
    """Energies, forces, virials and whether the virials are those of the atoms;
    with moments (n, 3), also minus the derivatives of the energy by them."""
    store = build_store([frame], config, torch.device("cpu"), torch.float64)
    g = geometry_args(store.collate([0]))
    radial = g[0].detach().clone().requires_grad_(True)
    angular = g[1].detach().clone().requires_grad_(True)
    remap = torch.tensor(
        [m["types"].index(n) if n in m["types"] else -1 for n in config.type_names]
    )
    tap = {} if len(m.get("mp") or []) == 1 else None
    spins = {}
    if moments is not None:
        spins["spins"] = torch.tensor(moments, dtype=torch.float64, requires_grad=True)
    energies = energy_from_file(
        m, radial, angular, *g[2:6], remap[g[6]], tap=tap, **spins
    )
    wanted = [radial, angular] + ([tap["h_pairs"]] if tap else [])
    wanted += list(spins.values())
    grads = torch.autograd.grad(energies.sum(), wanted, retain_graph=bool(tap))
    forces, virials = ops.accumulate_forces_virial(
        energies.shape[0],
        g[2],
        g[3],
        radial,
        grads[0],
        g[4],
        g[5],
        angular,
        grads[1],
        torch.float64,
        radial.device,
    )
    if tap:
        message_virial(virials.view(-1, 3, 3), tap, grads[2], radial, angular, *g[2:6])
    virials = virials.detach().numpy().reshape(-1, 3, 3)
    per_atom = len(m.get("mp") or []) <= 1
    result = energies.detach().numpy(), forces.detach().numpy(), virials, per_atom
    return (*result, -grads[-1].numpy()) if spins else result


def main():
    txt, pt, structures, out = sys.argv[1:5]
    m = read_mirap(txt)
    config = MIRAPConfig.from_dict(
        torch.load(pt, map_location="cpu", weights_only=False)["config"]
    )
    s = np.load(structures)
    if m.get("spin") is not None:
        sys.exit("a magnetic model: call reference() with the moments")
    result = {"count": int(s["count"])}
    for k in range(int(s["count"])):
        positions = np.asarray(s[f"positions{k}"], dtype=np.float64)
        n = len(positions)
        # (the labels a training frame carries; unused here)
        frame = {
            "positions": positions,
            "cell": np.asarray(s[f"cell{k}"], dtype=np.float64),
            "species": [str(x) for x in s[f"species{k}"]],
            "natoms": n,
            "energy": 0.0,
            "forces": np.zeros((n, 3)),
            "virial": np.zeros(9),
        }
        energies, forces, virials, per_atom = reference(m, config, frame)
        result[f"energies{k}"] = energies
        result[f"forces{k}"] = forces
        result[f"virial{k}"] = virials.sum(0)
        if per_atom:
            result[f"virials{k}"] = virials
    np.savez(out, **result)


if __name__ == "__main__":
    main()

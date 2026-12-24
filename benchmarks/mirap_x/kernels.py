# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
"""The kernels of a run by their time, from `nsys stats -r cuda_gpu_kern_sum
--format csv` on the standard input; a step has one net_edges."""

import csv
import re
import sys

rows = list(csv.DictReader(line for line in sys.stdin if line.count(",") > 5))
total = {
    r["Name"]: (float(r["Total Time (ns)"]) / 1e6, int(r["Instances"])) for r in rows
}
steps = sum(c for n, (_, c) in total.items() if "net_edges" in n)
groups = {}
for name, (ms, count) in total.items():
    group = (
        "matrix products"
        if "gemm" in name.lower() or "product" in name and "node" not in name
        else "edge block"
        if re.search(r"gather|rotate|wigner", name)
        else "edges, pointwise"
        if re.search(r"net_|hidden", name)
        else "atoms, pointwise"
        if "node_" in name
        else "the rest of MIRAP and dynamics"
    )
    groups[group] = groups.get(group, 0) + ms / steps
print(f"{steps} steps, {sum(groups.values()):.2f} ms on the GPU a step")
for g, ms in sorted(groups.items(), key=lambda v: -v[1]):
    print(f"  {ms:8.2f} ms  {g}")
for name, (ms, count) in sorted(total.items(), key=lambda v: -v[1][0])[:32]:
    print(f"    {ms / steps:8.3f} ms  {count / steps:6.1f} x  {name[:120]}")

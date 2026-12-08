# Copyright (c) 2022-2026, Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.

"""The barriers of the kernels of MDAPY in the assembly of an AMD GPU of gfx9
(clang --cuda-device-only -S) that some path reaches from a shared memory (ds_)
instruction with no s_waitcnt lgkmcnt(0) in between: there a wavefront may read
shared memory before another has written it. Called by hip_barriers.sh:

    python3 tests/cpp/hip_barriers.py file.s [...]

Prints each such barrier and exits with 1 if there is one. Also each kernel
of the fast Fourier transforms (files of src/dft/fft) that keeps values in
scratch memory: the clang of ROCm copies a Cx<double> by memcpy, and an array
of them stayed in scratch, each load of a thread waiting for the one before.
"""

import re
import sys

LABEL = re.compile(r"^([.\w$]+):")
BRANCH = re.compile(r"^(s_branch|s_cbranch_\w+)\s+([.\w$]+)")
ENDS = ("s_branch", "s_endpgm", "s_setpc")


def functions(lines):
    """(name, lines) of each function."""
    name, body = None, []
    for line in lines:
        m = LABEL.match(line)
        if m and not m.group(1).startswith("."):
            if name is not None:
                yield name, body
            name, body = m.group(1), []
        elif name is not None:
            if line.startswith(".Lfunc_end"):
                yield name, body
                name, body = None, []
            else:
                body.append(line)
    if name is not None:
        yield name, body


def blocks_of(body):
    """The basic blocks (label, instructions) and the predecessors of each."""
    blocks, label, code = [], "<entry>", []
    for line in body:
        text = line.split(";")[0].strip()
        m = LABEL.match(text)
        if m:
            blocks.append((label, code))
            label, code = m.group(1), []
        elif text and not text.startswith("."):
            code.append(text)
            if text.startswith(("s_branch", "s_cbranch", "s_endpgm", "s_setpc")):
                blocks.append((label, code))
                label, code = f"<{len(blocks)}>", []
    blocks.append((label, code))
    index = {label: i for i, (label, _) in enumerate(blocks)}
    preds = [[] for _ in blocks]
    for i, (_, code) in enumerate(blocks):
        last = code[-1] if code else ""
        m = BRANCH.match(last)
        if m and m.group(2) in index:
            preds[index[m.group(2)]].append(i)
        if i + 1 < len(blocks) and not last.startswith(ENDS):
            preds[i + 1].append(i)
    return blocks, preds


def waits(text):
    """Whether the instruction waits for every shared memory operation."""
    return text.startswith("s_waitcnt") and (
        "lgkmcnt(0)" in text or re.fullmatch(r"s_waitcnt\s+0", text) is not None
    )


def unguarded(body):
    """(block, instruction) of each barrier reached from a ds_ instruction with no wait."""
    blocks, preds = blocks_of(body)
    found = []
    for i, (label, code) in enumerate(blocks):
        for k, text in enumerate(code):
            if not text.startswith("s_barrier"):
                continue
            stack, seen, culprit = [(i, k)], set(), None
            while stack and culprit is None:
                b, upto = stack.pop()
                if (b, upto) in seen:
                    continue
                seen.add((b, upto))
                for t in reversed(blocks[b][1][:upto]):
                    if waits(t) or t.startswith("s_barrier"):
                        break
                    if t.startswith("ds_"):
                        culprit = (blocks[b][0], t)
                        break
                else:
                    stack.extend((p, len(blocks[p][1])) for p in preds[b])
            if culprit is not None:
                found.append((label, culprit))
    return found


def scratch(lines):
    """(name, bytes) of the scratch memory of each kernel, from the metadata."""
    name = None
    for line in lines:
        text = line.strip()
        if text.startswith(".name:"):
            name = text.split(":", 1)[1].strip()
        elif text.startswith(".private_segment_fixed_size:") and name is not None:
            yield name, int(text.split(":", 1)[1])
            name = None


def main(paths):
    count = spilled = 0
    for path in paths:
        with open(path) as f:
            lines = f.read().splitlines()
        for name, body in functions(lines):
            if "mdapy" not in name:  # those of ROCm's libraries are theirs
                continue
            for label, (where, op) in unguarded(body):
                count += 1
                print(f"{path}: {name}: barrier in {label} after {op} in {where}")
        if "dft_fft_" in path:
            for name, size in scratch(lines):
                if "mdapy" in name and size > 0:
                    spilled += 1
                    print(f"{path}: {name}: {size} bytes of scratch memory")
    print(f"{count} barriers of MDAPY without the wait in {len(paths)} files")
    print(f"{spilled} kernels of the transforms with scratch memory")
    return 1 if count or spilled else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

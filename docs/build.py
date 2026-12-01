"""Build the data the preprocessing walkthrough (``docs/index.html``) draws.

Runs :func:`skeliner.preprocess`' steps one call at a time on one mesh, in
its order and with its arguments, and stops unless the result is exactly
``sk.preprocess(mesh, compact=True)``'s.  Every step before the compaction
keeps the ids of the faces and vertices it is given — a face taken out
collapses to ``[v, v, v]``, new faces and vertices are appended, only the
fill moves vertices — so one mesh holding every face any step had, each face
with the stage it appears at and the stage it is gone at, draws them all.

Written to ``OUT/<slug>/``:

- ``cell.json`` — each step's log and counts, the soma, the gaps, the sites
  worth flying to, per stage the sum the page's decoding must reproduce, and
  where each array lies in the bundle;
- ``cell.bin`` — the arrays, gzipped: positions (quantised, delta-coded),
  faces (each corner as how far behind the next new vertex it lies), each
  face's birth and death stage, the positions the fill moved, the faces
  drawn with other vertices at a stage, per-face labels for each step's
  overlay, and the skeleton.

``OUT/cells.json`` lists the cells built there, the page's default first.

Usage::

    python docs/build.py MESH.obj --slug NAME --label "..." [--source "..."]
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np

import skeliner as sk

#: The meshes the steps leave, in order; each keeps the ids of the last.
STAGES = ("raw", "patched", "bridged", "defused", "filled", "isolated")
#: The death stage of a face no step takes out.
NEVER = 255
#: The fill patches flown to, largest first.
MAX_HOLE_SITES = 40


# ── running the steps ─────────────────────────────────────────────────


def logged(fn, *args, **kwargs):
    """``fn(*args, **kwargs)`` and what it printed, which is echoed too."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*args, **kwargs)
    text = buf.getvalue()
    sys.stdout.write(text)
    return out, text.rstrip("\n")


def run_steps(mesh):
    """``preprocess(mesh, compact=True)``, a call at a time.

    Returns the mesh each stage leaves (:data:`STAGES`), what the steps
    found (indexing the stage they ran on), each public call's log, and the
    compacted mesh and components."""
    pre = sk.pre
    meshes = {"raw": mesh}
    logs: dict[str, str] = {}

    bounds, logs["find_chunk_boundaries"] = logged(pre.find_chunk_boundaries, mesh)
    patches, logs["find_parallel_patches"] = logged(
        pre.find_parallel_patches, mesh, boundaries=bounds, verbose=True
    )
    before_patches = np.asarray(mesh.faces, dtype=np.int64)
    m, logs["remove_parallel_patches"] = logged(
        pre.remove_parallel_patches,
        mesh,
        patches=patches,
        boundaries=bounds,
        verbose=True,
    )
    meshes["patched"] = m
    # the pieces of the mesh before and after: what the double walls cut off
    pieces_before = pre._face_edge_components(mesh)
    pieces_after = pre._face_edge_components(m)

    ms, logs["compute_mesh_stats"] = logged(pre.compute_mesh_stats, m, verbose=True)
    org, logs["find_organelles"] = logged(
        pre.find_organelles, m, mesh_stats=ms, verbose=True
    )
    soma, logs["find_soma"] = logged(
        pre.find_soma, m, organelles=org, mesh_stats=ms, verbose=True
    )
    fusions, logs["find_fusions"] = logged(
        pre.find_fusions, m, mesh_stats=ms, verbose=True
    )
    # the soma is settled: none is none from here on
    settled = False if soma is None else soma
    disconnected, logs["find_disconnected"] = logged(
        pre.find_disconnected,
        m,
        soma=settled,
        organelles=org,
        mesh_stats=ms,
        fusions=fusions,
        verbose=True,
    )
    gaps, logs["find_gaps"] = logged(
        pre.find_gaps,
        m,
        soma=settled,
        disconnected=disconnected,
        mesh_stats=ms,
        fusions=fusions,
        verbose=True,
    )
    found = dict(
        patches=patches,
        cut_off=cut_off(mesh, m, pieces_before, pieces_after, soma),
        organelles=org,
        soma=soma,
        fusions=fusions,
        disconnected=disconnected,
        gaps=gaps,
    )

    if gaps:
        m, logs["remove_gaps"] = logged(
            pre.remove_gaps, m, gaps=gaps, mesh_stats=ms, fusions=fusions, verbose=True
        )
    rejoined = []
    if disconnected:
        m, rejoined = pre._rejoin_holding(m, settled, org, fusions, ms)
    found["rejoined"] = rejoined
    meshes["bridged"] = m

    if fusions:
        m, logs["remove_fusions"] = logged(
            pre.remove_fusions, m, fusions=fusions, mesh_stats=ms, verbose=True
        )
    split = pre._settled(m, before_patches)
    found["pinch_copies"] = len(split.vertices) - len(m.vertices)
    if split is not m:
        ms.invalidate_topology()
        m = split
    meshes["defused"] = m

    broken, logs["break_up_mesh"] = logged(
        pre.break_up_mesh,
        m,
        soma,
        org,
        rescued=None,
        released=None,
        claim_min_faces=0,
        verbose=True,
    )
    unfaired, n_before = m.vertices, len(m.faces)
    m, logs["fill_holes"] = logged(
        pre.fill_holes,
        m,
        organelles=broken.organelles,
        soma=broken.soma,
        neurites=broken.neurites,
        mesh_stats=ms,
        verbose=True,
    )
    comps = pre._with_patches(m, broken, n_before)
    meshes["filled"] = m

    n_before = len(m.vertices)
    m, sources = pre._isolated(m, comps.organelles, unfaired, ms)
    comps = pre._soma_keeps_its_copies(m, comps, sources, n_before)
    found["cut_free"] = len(sources)
    found["components"] = comps
    meshes["isolated"] = m

    (clean, clean_comps), logs["compact_mesh"] = logged(
        pre.compact_mesh, m, components=comps, verbose=True
    )
    return meshes, found, logs, clean, clean_comps


def cut_off(raw, patched, before, after, soma) -> list[np.ndarray]:
    """The raw mesh's pieces apart from the cell that the patches' removal
    joins to it, largest first: what the double walls had cut off.
    *before* and *after* are the face-edge components of *raw* and
    *patched* (labels, largest); the cell is the soma's component."""
    lab, largest = before
    raw_main = sk.pre._main_component(raw, lab, largest, soma)
    main = sk.pre._main_component(patched, after[0], after[1], soma)
    joined = (np.asarray(after[0])[: len(lab)] == main) & (lab >= 0)
    ids = np.unique(lab[joined & (lab != raw_main)])
    return sorted((np.flatnonzero(lab == c) for c in ids), key=len, reverse=True)


def check_equals_preprocess(path: Path, clean, comps) -> str:
    """Stop unless ``preprocess(compact=True)`` gives this mesh and these
    components; returns its log."""
    (ref, ref_comps), log = logged(
        lambda: sk.preprocess(sk.io.load_mesh(path), compact=True, verbose=True)
    )
    same = (
        np.array_equal(ref.vertices, clean.vertices)
        and np.array_equal(ref.faces, clean.faces)
        and np.array_equal(ref_comps.organelles.mask, comps.organelles.mask)
        and _same_lists(ref_comps.neurites, comps.neurites)
        and _same_lists(ref_comps.discarded, comps.discarded)
        and (ref_comps.soma is None) == (comps.soma is None)
        and (
            comps.soma is None or np.array_equal(ref_comps.soma.verts, comps.soma.verts)
        )
    )
    if not same:
        sys.exit("the steps one at a time do not give preprocess' result")
    return log


def _same_lists(a, b) -> bool:
    a, b = list(a), list(b)
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


# ── one mesh for every stage ──────────────────────────────────────────


def _collapsed(faces: np.ndarray) -> np.ndarray:
    return (faces[:, 0] == faces[:, 1]) & (faces[:, 1] == faces[:, 2])


def _alive(mesh, n_faces: int) -> np.ndarray:
    f = np.asarray(mesh.faces, dtype=np.int64)
    alive = np.zeros(n_faces, dtype=bool)
    alive[: len(f)] = ~_collapsed(f)
    return alive


def union_of(meshes: dict):
    """Every face any stage has, by id: its vertices where it was last
    alive, its birth and death stage; the last stage's positions and, per
    stage that moved vertices, where they stood before it."""
    last = meshes[STAGES[-1]]
    n_f = len(last.faces)
    birth = np.full(n_f, NEVER, dtype=np.uint8)
    death = np.full(n_f, NEVER, dtype=np.uint8)
    faces = np.zeros((n_f, 3), dtype=np.int64)
    for s, key in enumerate(STAGES):
        f = np.asarray(meshes[key].faces, dtype=np.int64)
        alive = _alive(meshes[key], n_f)
        birth[alive & (birth == NEVER)] = s
        death[~alive & (birth != NEVER) & (death == NEVER)] = s
        faces[alive] = f[alive[: len(f)]]
    for s, key in enumerate(STAGES):
        if not np.array_equal(_alive(meshes[key], n_f), (birth <= s) & (s < death)):
            sys.exit(f"a face comes back at stage {key!r}")

    verts = np.asarray(last.vertices, dtype=np.float64)
    moves = []
    for s in range(1, len(STAGES)):
        a = np.asarray(meshes[STAGES[s - 1]].vertices, dtype=np.float64)
        b = np.asarray(meshes[STAGES[s]].vertices, dtype=np.float64)[: len(a)]
        ids = np.flatnonzero(np.any(a != b, axis=1))
        if len(ids):
            moves.append((s, ids, a[ids]))
    return faces, birth, death, verts, moves


def positions_at(verts: np.ndarray, moves, stage: int) -> np.ndarray:
    """The union's positions as they stood at *stage*."""
    p = verts.copy()
    for s, ids, before in sorted(moves, key=lambda m: -m[0]):
        if s > stage:
            p[ids] = before
    return p


def drawn_offsets(meshes, faces, birth, death, verts, moves, overrides=()):
    """Per stage, the faces the union draws there and how far (nm) each lies
    from the stage's own face; *overrides* are ``(stage, face ids, their
    vertices there)`` drawn instead of the union's."""
    out = []
    for s, key in enumerate(STAGES):
        m = meshes[key]
        f = np.asarray(m.faces, dtype=np.int64)
        ids = np.flatnonzero((birth <= s) & (s < death))
        drawn = faces[ids]
        for t, fid, idx in overrides:
            if t == s:
                drawn[np.searchsorted(ids, fid)] = idx
        p = positions_at(verts, moves, s)
        own = np.asarray(m.vertices, dtype=np.float64)[f[ids]]
        out.append((ids, np.linalg.norm(p[drawn] - own, axis=2).max(axis=1)))
    return out


# ── encoding ──────────────────────────────────────────────────────────


def morton(points: np.ndarray) -> np.ndarray:
    """Z-order codes of (n, 3) *points*, 21 bits an axis over their box."""

    def spread(x):
        x = x.astype(np.uint64)
        for shift, mask in (
            (32, 0x1F00000000FFFF),
            (16, 0x1F0000FF0000FF),
            (8, 0x100F00F00F00F00F),
            (4, 0x10C30C30C30C30C3),
            (2, 0x1249249249249249),
        ):
            x = (x | (x << np.uint64(shift))) & np.uint64(mask)
        return x

    lo, hi = points.min(axis=0), points.max(axis=0)
    q = np.rint((points - lo) / np.where(hi > lo, hi - lo, 1.0) * (2**21 - 1))
    return (
        spread(q[:, 0])
        | spread(q[:, 1]) << np.uint64(1)
        | spread(q[:, 2]) << np.uint64(2)
    )


def vertex_codes(flat: np.ndarray) -> np.ndarray:
    """Indices numbered by first use as how far each lies behind the next
    new one: 0 for a new vertex, k for the k-th last before it."""
    seen = np.maximum.accumulate(flat)
    nxt = np.concatenate([[0], seen[:-1] + 1])
    return nxt - flat


def leb128(values: np.ndarray) -> np.ndarray:
    """Non-negative ints below 2^35 as LEB128 bytes (7 bits a byte, the high
    bit set on every byte but a value's last)."""
    v = np.asarray(values, dtype=np.uint64)
    n = np.ones(len(v), dtype=np.int64)
    for k in (7, 14, 21, 28):
        n += v >= np.uint64(1 << k)
    out = np.zeros(int(n.sum()), dtype=np.uint8)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    for b in range(5):
        has = n > b
        byte = (v[has] >> np.uint64(7 * b)) & np.uint64(0x7F)
        more = (n[has] > b + 1).astype(np.uint64) << np.uint64(7)
        out[start[has] + b] = (byte | more).astype(np.uint8)
    return out


def zigzag_delta_u16(q: np.ndarray) -> np.ndarray:
    """Per row of uint16 *q*, each value minus the one before it, modulo
    2^16 and zigzagged."""
    d = np.diff(q.astype(np.int32), axis=-1, prepend=0)
    d = (d + 32768) % 65536 - 32768
    return ((d << 1) ^ (d >> 31)).astype(np.uint16)


class Bundle:
    """Arrays laid end to end, each at a multiple of 4 bytes."""

    def __init__(self):
        self.parts: list[bytes] = []
        self.index: dict[str, dict] = {}
        self.size = 0

    def add(self, name: str, arr, **meta) -> None:
        arr = np.ascontiguousarray(arr)
        arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
        pad = -self.size % 4
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        self.index[name] = {
            "offset": self.size,
            "dtype": arr.dtype.name,
            "length": int(arr.size),
            **meta,
        }
        data = arr.tobytes()
        self.parts.append(data)
        self.size += len(data)

    def write(self, path: Path) -> int:
        data = gzip.compress(b"".join(self.parts), compresslevel=9, mtime=0)
        path.write_bytes(data)
        return len(data)


# ── what each step shows ──────────────────────────────────────────────


def _labels(n_f: int, faces: np.ndarray, found: dict) -> dict[str, np.ndarray]:
    """Per-face labels, by union id: the patches, the organelles and the
    soma as found on the patched mesh, the fusions, the pieces apart and
    the gaps' tips there, and the components the run ends with."""
    patch = np.zeros(n_f, dtype=np.uint8)
    for p in found["patches"]:
        patch[np.asarray(p["faces"], dtype=np.int64)] = 2 * p["axis"] + 1
        patch[np.asarray(p["down_faces"], dtype=np.int64)] = 2 * p["axis"] + 2

    org = found["organelles"]
    n1 = len(org.pocket)
    organelle = np.zeros(n_f, dtype=np.uint8)
    organelle[:n1][org.pocket] = 1
    organelle[:n1][org.isolated] = 2
    organelle[:n1][org.expanded | org.manual] = 3

    soma = np.zeros(n_f, dtype=np.uint8)
    if found["soma"] is not None:
        soma[:n1] = sk.pre.soma_face_mask(faces[:n1], found["soma"].verts)

    def numbered(lists, dtype=np.uint16):
        out = np.zeros(n_f, dtype=dtype)
        if len(lists) >= np.iinfo(dtype).max:
            raise ValueError("too many groups for the label's type")
        for i, c in enumerate(lists):
            out[np.asarray(c, dtype=np.int64)] = i + 1
        return out

    tip = np.zeros(n_f, dtype=np.uint16)
    for i, (a, b, *_) in enumerate(found["gaps"]):
        tip[np.asarray(a, dtype=np.int64)] = 2 * i + 1
        tip[np.asarray(b, dtype=np.int64)] = 2 * i + 2

    comps = found["components"]
    kind = np.zeros(n_f, dtype=np.uint8)  # 1 soma 2 organelle 3 neurite 4 discarded
    index = np.zeros(n_f, dtype=np.uint16)
    for k, lists in ((4, comps.discarded), (3, comps.neurites)):
        for i, c in enumerate(lists):
            c = np.asarray(c, dtype=np.int64)
            kind[c], index[c] = k, i
    if comps.soma is not None:
        kind[sk.pre.soma_face_mask(faces, comps.soma.verts)] = 1
    om = np.asarray(comps.organelles.mask, dtype=bool)
    kind[: len(om)][om] = 2

    return {
        "patch": patch,
        "cut": numbered(found["cut_off"]),
        "organelle": organelle,
        "soma": soma,
        "fusion": numbered(found["fusions"]),
        "piece": numbered(found["disconnected"]),
        "tip": tip,
        "kind": kind,
        "index": index,
    }


def _box(points: np.ndarray, floor: float) -> dict:
    lo, hi = points.min(axis=0), points.max(axis=0)
    return {
        "center": np.round((lo + hi) / 2, 1).tolist(),
        "radius": round(max(float(np.linalg.norm(hi - lo)) / 2, floor), 1),
    }


def _groups(faces: np.ndarray, ids: np.ndarray, n_v: int) -> list[np.ndarray]:
    """*ids* split into the groups their faces' shared vertices join,
    largest first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(ids) == 0:
        return []
    rows = np.repeat(np.arange(len(ids)), 3)
    a = coo_matrix(
        (np.ones(len(rows)), (rows, faces[ids].ravel())), shape=(len(ids), n_v)
    ).tocsr()
    _, lab = connected_components(a @ a.T, directed=False)
    groups = [ids[lab == g] for g in range(lab.max() + 1)]
    return sorted(groups, key=len, reverse=True)


def _unit(v) -> list[float] | None:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return None if n == 0 else np.round(v / n, 4).tolist()


#: Where the camera looks from at a wall across each axis: along its plane,
#: a little from above (z is up on the page), so the two sheets and what
#: they part show edge-on.
WALL_LOOK = {0: (0.0, -1.0, 0.3), 1: (1.0, 0.0, 0.3), 2: (0.45, -1.0, 0.0)}


def _sites(faces, birth, death, verts, moves, found, median_edge) -> dict:
    """Places worth a look in each step, the one a step opens on first: the
    camera's target, how much to show round it, and where to look from
    when that matters (``look``, from the target towards the camera)."""
    floor = 4 * median_edge
    n_v = len(verts)
    p = [positions_at(verts, moves, s) for s in range(len(STAGES))]

    def boxed(stage, ids, label):
        ids = np.asarray(ids, dtype=np.int64)
        return {**_box(p[stage][faces[ids]].reshape(-1, 3), floor), "label": label}

    patch_axis = np.full(len(faces), -1, dtype=np.int64)
    for q in found["patches"]:
        patch_axis[np.asarray(q["faces"], dtype=np.int64)] = q["axis"]

    def wall(piece):
        """Where a cut-off piece was joined, seen along the wall: its cap,
        else the stitches touching it, else the piece."""
        piece = np.asarray(piece, dtype=np.int64)
        label = f"{len(piece):,} faces cut off"
        cap = piece[death[piece] == 1]
        if len(cap):
            site = boxed(0, cap, label)
            axes = patch_axis[cap][patch_axis[cap] >= 0]
            if len(axes):
                site["look"] = _unit(WALL_LOOK[int(np.bincount(axes).argmax())])
            return site
        stitches = np.flatnonzero(birth == 1)
        touching = stitches[np.isin(faces[stitches], faces[piece]).any(axis=1)]
        return boxed(1, touching if len(touching) else piece, label)

    sizes = [len(c) for c in found["disconnected"]]

    def gap(g):
        """A gap seen from the side, across the line from tip to tip; the
        size of the piece it joins."""
        a, b, d, *pieces = g
        piece = max((sizes[i] for i in pieces[:2] if i >= 0), default=0)
        site = boxed(1, list(a) + list(b), f"{d:.0f} nm, piece of {piece:,} faces")
        pa, pb = (
            p[1][faces[np.asarray(t, dtype=np.int64)]].reshape(-1, 3).mean(axis=0)
            for t in (a, b)
        )
        side = np.cross(pb - pa, (0.0, 0.0, 1.0))
        if np.linalg.norm(side) <= 1e-6 * np.linalg.norm(pb - pa):
            side = np.array([1.0, 0.0, 0.0])
        site["look"] = _unit(np.asarray(_unit(side)) + (0.0, 0.0, 0.3))
        return piece, site

    axis = "XYZ"
    patches = sorted(found["patches"], key=lambda q: len(q["faces"]), reverse=True)
    return {
        "cut_off": [wall(c) for c in found["cut_off"]],
        "patches": [
            {
                **boxed(0, q["faces"], f"{axis[q['axis']]} = {q['bval']:.0f}"),
                "look": _unit(WALL_LOOK[q["axis"]]),
            }
            for q in patches
        ],
        "fusions": [
            boxed(1, c, f"{len(c)} faces")
            for c in sorted(found["fusions"], key=len, reverse=True)
            if len(c)
        ],
        # the gap joining the largest piece first
        "gaps": [
            s for _, s in sorted((gap(g) for g in found["gaps"]), key=lambda t: -t[0])
        ],
        "holes": [
            boxed(4, g, f"{len(g)} faces")
            for g in _groups(faces, np.flatnonzero(birth == 4), n_v)[:MAX_HOLE_SITES]
        ],
        "discarded": [
            boxed(5, c, f"{len(c)} faces")
            for c in found["components"].discarded
            if len(c)
        ],
    }


def _skeleton_soma(skel) -> dict | None:
    """The skeleton's soma, its ellipsoid, and the node standing for it (the
    node at its centre, which carries the soma's spherical radius)."""
    soma = _soma_json(skel.soma)
    if soma is None or len(skel.nodes) == 0:
        return soma
    d = np.linalg.norm(np.asarray(skel.nodes) - skel.soma.center, axis=1)
    node = int(np.argmin(d))
    return {**soma, "node": node if d[node] == 0 else None}


def _soma_json(soma) -> dict | None:
    if soma is None:
        return None
    out = {
        "center": soma.center.round(1).tolist(),
        "axes": soma.axes.round(1).tolist(),
        "R": soma.R.round(6).tolist(),
    }
    nuc = soma.nucleus
    if nuc:
        out["nucleus"] = {
            "center": np.asarray(nuc["center"], dtype=float).round(1).tolist(),
            "peak_r": round(float(nuc["peak_r"]), 1),
            "z_range": [round(float(z), 1) for z in nuc["z_range"]],
        }
    return out


# ── main ──────────────────────────────────────────────────────────────


def build(path: Path, out_dir: Path, slug: str, label: str, source: str) -> None:
    mesh = sk.io.load_mesh(path)
    print(f"{path}: {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")

    meshes, found, logs, clean, clean_comps = run_steps(mesh)
    logs["preprocess"] = check_equals_preprocess(path, clean, clean_comps)
    print("the steps one at a time give preprocess' result")

    skel, logs["skeletonize"] = logged(
        sk.skeletonize, clean, components=clean_comps, verbose=True
    )

    faces, birth, death, verts, moves = union_of(meshes)
    # a face a later step re-points to a copy placed elsewhere (the
    # organelles' rims, where they stood before the fill faired them) is
    # drawn with its own vertices at the stages it is off
    overrides = []
    for s, (ids, dev) in enumerate(
        drawn_offsets(meshes, faces, birth, death, verts, moves)
    ):
        off = ids[dev > 1.0]
        if len(off):
            f = np.asarray(meshes[STAGES[s]].faces, dtype=np.int64)
            overrides.append((s, off, f[off]))
    offsets = []
    for s, (ids, dev) in enumerate(
        drawn_offsets(meshes, faces, birth, death, verts, moves, overrides)
    ):
        worst = float(dev.max(initial=0.0))
        offsets.append({"stage": STAGES[s], "faces": len(ids), "max_nm": worst})
        print(f"stage {STAGES[s]:>9}: {len(ids):,} faces, at most {worst:.2f} nm off")
        if worst > 1.0:
            sys.exit(f"stage {STAGES[s]!r} is drawn {worst:.1f} nm off")
    n_f = len(faces)

    # the faces along a Z-order curve, the vertices numbered by first use:
    # an index then mostly names one of the last few vertices
    forder = np.argsort(morton(verts[faces].mean(axis=1)), kind="stable")
    used = np.concatenate(
        [faces[forder].ravel(), *[idx.ravel() for _, _, idx in overrides]]
    )
    uniq, first_use = np.unique(used, return_index=True)
    vorder = uniq[np.argsort(first_use, kind="stable")]
    vnew = np.full(len(verts), -1, dtype=np.int64)
    vnew[vorder] = np.arange(len(vorder))
    frank = np.empty(n_f, dtype=np.int64)
    frank[forder] = np.arange(n_f)
    n_v = len(vorder)

    # positions on a uint16 grid over everything any stage draws
    every = np.vstack([verts, *[b for _, _, b in moves]])
    lo, hi = every.min(axis=0), every.max(axis=0)
    step = np.where(hi > lo, (hi - lo) / 65535, 1.0)

    def quantised(x):
        return np.rint((x - lo) / step).astype(np.uint16)

    bundle = Bundle()
    bundle.add(
        "positions", zigzag_delta_u16(quantised(verts[vorder]).T), shape=[3, n_v]
    )
    bundle.add(
        "faces", leb128(vertex_codes(vnew[faces[forder]].ravel())), count=3 * n_f
    )
    bundle.add("birth", birth[forder])
    bundle.add("death", death[forder])
    for i, (s, ids, before) in enumerate(moves):
        keep = vnew[ids] >= 0
        bundle.add(f"moved{i}_ids", vnew[ids][keep].astype(np.uint32), stage=s)
        bundle.add(f"moved{i}_positions", quantised(before[keep]), stage=s)
    for i, (s, fid, idx) in enumerate(overrides):
        bundle.add(f"override{i}_faces", frank[fid].astype(np.uint32), stage=s)
        bundle.add(f"override{i}_verts", vnew[idx].astype(np.uint32), stage=s)
    for name, arr in _labels(n_f, faces, found).items():
        bundle.add(f"label_{name}", arr[forder])
    bundle.add("skel_nodes", skel.nodes.astype(np.float32))
    bundle.add("skel_edges", skel.edges.astype(np.uint32))
    bundle.add("skel_radius", np.asarray(skel.r, dtype=np.float32))

    # what the page must draw at each stage, for a reader to check its
    # decoding against: the sum of the grid coordinates of every corner of
    # every face drawn there
    qverts = quantised(verts).astype(np.int64)
    checks = []
    for s in range(len(STAGES)):
        q = qverts.copy()
        for t, ids, before in sorted(moves, key=lambda m: -m[0]):
            if t > s:
                q[ids] = quantised(before)
        ids = np.flatnonzero((birth <= s) & (s < death))
        drawn = faces[ids]
        for t, fid, idx in overrides:
            if t == s:
                drawn[np.searchsorted(ids, fid)] = idx
        checks.append(q[drawn].sum(axis=(0, 1)).tolist())

    org, comps = found["organelles"], found["components"]
    median_edge = float(np.median(np.asarray(meshes["patched"].edges_unique_length)))
    counts = {
        "stages": [
            {
                "key": key,
                "faces": int(((birth <= s) & (s < death)).sum()),
                "vertices": len(meshes[key].vertices),
            }
            for s, key in enumerate(STAGES)
        ],
        "clean": {"vertices": len(clean.vertices), "faces": len(clean.faces)},
        "patches": len(found["patches"]),
        "patch_faces": int(sum(len(p["faces"]) for p in found["patches"])),
        "patch_removed": int((death == 1).sum()),
        "patch_stitched": int((birth == 1).sum()),
        "cut_pieces": len(found["cut_off"]),
        "cut_faces": int(sum(len(c) for c in found["cut_off"])),
        "pocket": int(org.pocket.sum()),
        "isolated": int(org.isolated.sum()),
        "fusions": len(found["fusions"]),
        "fusion_faces": int(sum(len(c) for c in found["fusions"])),
        "pieces": len(found["disconnected"]),
        "piece_faces": int(sum(len(c) for c in found["disconnected"])),
        "gaps": len(found["gaps"]),
        "rejoined": len(found["rejoined"]),
        "bridge_faces": int((birth == 2).sum()),
        "peeled_faces": int((death == 2).sum()),
        "fusion_removed": int((death == 3).sum()),
        "pinch_copies": found["pinch_copies"],
        "neurites": len(comps.neurites),
        "discarded": len(comps.discarded),
        "discarded_faces": int(sum(len(c) for c in comps.discarded)),
        "organelle_faces": int(np.asarray(comps.organelles.mask).sum()),
        "fill_faces": int((birth == 4).sum()),
        "fill_dropped": int((death == 4).sum()),
        "fill_moved": int(sum(len(ids) for s, ids, _ in moves if s == 4)),
        "cut_free": found["cut_free"],
        "skel_nodes": len(skel.nodes),
        "skel_edges": len(skel.edges),
        "median_edge": round(median_edge, 1),
    }
    meta = {
        "slug": slug,
        "label": label,
        "source": source,
        "skeliner": sk.__version__,
        "built": datetime.date.today().isoformat(),
        "units": "nm",
        "stages": list(STAGES),
        "quant": {"min": lo.tolist(), "step": step.tolist()},
        "counts": counts,
        "offsets": offsets,
        "checks": checks,
        "soma": _soma_json(found["soma"]),
        "skel_soma": _skeleton_soma(skel),
        "gaps": [
            {
                "a": np.round(
                    meshes["patched"]
                    .vertices[meshes["patched"].faces[a]]
                    .reshape(-1, 3)
                    .mean(axis=0),
                    1,
                ).tolist(),
                "b": np.round(
                    meshes["patched"]
                    .vertices[meshes["patched"].faces[b]]
                    .reshape(-1, 3)
                    .mean(axis=0),
                    1,
                ).tolist(),
                "dist": round(float(d), 1),
            }
            for a, b, d, *_ in found["gaps"]
        ],
        "sites": _sites(faces, birth, death, verts, moves, found, median_edge),
        "logs": logs,
        "arrays": bundle.index,
    }

    cell_dir = out_dir / slug
    cell_dir.mkdir(parents=True, exist_ok=True)
    size = bundle.write(cell_dir / "cell.bin")
    (cell_dir / "cell.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(f"{cell_dir}: cell.bin {size / 1e6:.2f} MB (gzip), {n_f:,} faces")

    # a cell built again keeps its place in the list
    listing = out_dir / "cells.json"
    cells = json.loads(listing.read_text()) if listing.exists() else []
    entry = {
        "slug": slug,
        "label": label,
        "faces": len(mesh.faces),
        # what the page can send a reader to when another cell has none
        "has": {k: counts[k] for k in ("cut_pieces", "fusions", "gaps", "discarded")},
    }
    if any(c["slug"] == slug for c in cells):
        cells = [entry if c["slug"] == slug else c for c in cells]
    else:
        cells.append(entry)
    listing.write_text(json.dumps(cells, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mesh", type=Path, help="the raw mesh (.obj)")
    ap.add_argument("--slug", required=True, help="the cell's folder name")
    ap.add_argument("--label", required=True, help="the cell's name on the page")
    ap.add_argument("--source", default="", help="where the mesh comes from")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "data",
        help="where the cells' folders go (default: data/ beside this)",
    )
    args = ap.parse_args()
    build(args.mesh, args.out, args.slug, args.label, args.source)


if __name__ == "__main__":
    main()

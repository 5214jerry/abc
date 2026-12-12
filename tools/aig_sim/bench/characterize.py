#!/usr/bin/env python3
"""Compute structural features of every AIG in the suite and write manifest.csv.

The features follow the proposal's cost-model inputs (size, depth, level
width, memory footprint) and add a few that matter for GPU simulation:
fanout, edge span (locality between producer and consumer levels) and the
peak number of values alive when gates are evaluated level by level.

The subsets column tags circuits with named subsets (see select_core) that
gpu_benchmark selects with --subset.

  python3 tools/aig_sim/bench/characterize.py [--out build/aig_bench]   # needs NumPy, so no -I
"""

import argparse
import concurrent.futures as cf
import csv
import math
import os
import sys
from pathlib import Path

import numpy as np

SIZE_CLASSES = [(1_000, "tiny"), (10_000, "small"), (100_000, "medium"), (1_000_000, "large")]
FIELDS = ["family", "name", "path", "size_class", "pis", "pos", "ands", "orig_latches", "depth", "avg_width",
          "max_width", "median_width", "width_cv", "max_width_frac", "fanout_mean", "fanout_max", "compl_frac",
          "edge_span_mean", "edge_span1_frac", "peak_live", "peak_live_frac", "const_pos", "io_per_and",
          "value_bytes_per_64", "subsets"]

# Representative subset "core". Every EPFL circuit is in it, since the proposal
# compares on EPFL. Controlled series go in whole, since a trend needs all points.
CORE_SERIES = {
    "scaled": ("multiplier_x", "voter_x"),        # width x2..x16 at fixed depth
    "synth_random": ("rand_n128k_", "rand_n1024k_d32_", "rand_n1024k_d2048_"),  # depth x locality; two 1M pairs
    "synth_abc": ("adder", "mult"),               # size series, deep-narrow and shallow-wide
}
# Real families: per (family, size class) take the most typical circuit, then the
# ones farthest in structure from everything chosen so far.
CORE_QUOTA = {"tiny": 1, "small": 1, "medium": 2, "large": 2, "huge": 2}
CORE_FAMILIES = ["iscas85", "mcnc", "iscas89", "itc99", "iwls2005", "openabcd", "hwmcc11", "hwmcc20", "epfl_best",
                 "epfl_opt", "mtm"]
CORE_REDUCED = {"epfl_opt": 1}  # near variants of EPFL: at most one per size class


def read_aiger(path):
    """Read a binary combinational AIGER file. Returns (pis, fanin0, fanin1, outputs) as numpy arrays."""
    data = Path(path).read_bytes()
    newline = data.index(b"\n")
    header = data[:newline].split()
    if header[0] != b"aig":
        raise ValueError(f"{path}: not binary AIGER")
    _, inputs, latches, outputs, ands = map(int, header[1:6])
    if latches:
        raise ValueError(f"{path}: has {latches} latches")
    pos = newline + 1
    out_lits = []
    for _ in range(outputs):
        end = data.index(b"\n", pos)
        out_lits.append(int(data[pos:end]))
        pos = end + 1
    raw = np.frombuffer(data, dtype=np.uint8, offset=pos)
    count = 2 * ands
    ends = np.flatnonzero(raw < 128)[:count]
    if len(ends) < count:
        raise ValueError(f"{path}: truncated AND section")
    if count:
        starts = np.concatenate(([0], ends[:-1] + 1))
        byte_var = np.repeat(np.arange(count), ends - starts + 1)
        shift = 7 * (np.arange(ends[-1] + 1) - starts[byte_var])
        weights = (raw[: ends[-1] + 1].astype(np.int64) & 0x7F) << shift
        deltas = np.bincount(byte_var, weights=weights, minlength=count).astype(np.int64)
    else:
        deltas = np.zeros(0, dtype=np.int64)
    lhs = 2 * (inputs + 1 + np.arange(ands, dtype=np.int64))
    f0 = lhs - deltas[0::2]
    f1 = f0 - deltas[1::2]
    return inputs, f0, f1, np.array(out_lits, dtype=np.int64)


def features(path):
    inputs, f0, f1, outs = read_aiger(path)
    ands = len(f0)
    nodes = 1 + inputs + ands
    n0, n1 = (f0 >> 1).tolist(), (f1 >> 1).tolist()
    level = [0] * nodes
    first = inputs + 1
    for i in range(ands):
        a, b = level[n0[i]], level[n1[i]]
        level[first + i] = (a if a > b else b) + 1
    level = np.array(level, dtype=np.int64)
    out_nodes = outs >> 1
    depth = int(level[out_nodes].max()) if len(outs) else 0
    gate_level = level[first:]
    levels = int(gate_level.max()) if ands else 0

    widths = np.bincount(gate_level, minlength=levels + 1)[1:] if ands else np.zeros(1, dtype=np.int64)
    fanout = np.bincount(np.concatenate((f0 >> 1, f1 >> 1, out_nodes)), minlength=nodes)[1:]
    span = np.concatenate((gate_level - level[f0 >> 1], gate_level - level[f1 >> 1])) if ands else np.zeros(1)

    # Value v is alive from its level up to the last level that reads it; PO drivers stay alive to the end.
    last_use = level.copy()
    gate_ids = np.arange(first, nodes)
    np.maximum.at(last_use, f0 >> 1, level[gate_ids])
    np.maximum.at(last_use, f1 >> 1, level[gate_ids])
    last_use[out_nodes] = levels + 1
    alive = last_use[1:] > level[1:]  # values that some later level reads
    delta = np.zeros(levels + 3, dtype=np.int64)
    np.add.at(delta, level[1:][alive], 1)
    np.add.at(delta, last_use[1:][alive], -1)
    peak_live = int(np.cumsum(delta).max()) if alive.any() else 0

    size_class = next((label for limit, label in SIZE_CLASSES if ands < limit), "huge")
    mean_width = float(widths.mean()) if levels else 0.0
    return {
        "size_class": size_class,
        "pis": inputs,
        "pos": len(outs),
        "ands": ands,
        "depth": depth,
        "avg_width": round(ands / levels, 2) if levels else 0,
        "max_width": int(widths.max()) if levels else 0,
        "median_width": int(np.median(widths)) if levels else 0,
        "width_cv": round(float(widths.std()) / mean_width, 3) if mean_width else 0,
        "max_width_frac": round(int(widths.max()) / ands, 4) if ands else 0,
        "fanout_mean": round(float(fanout.mean()), 3) if len(fanout) else 0,
        "fanout_max": int(fanout.max()) if len(fanout) else 0,
        "compl_frac": round(float(((f0 & 1).sum() + (f1 & 1).sum()) / (2 * ands)), 3) if ands else 0,
        "edge_span_mean": round(float(span.mean()), 3),
        "edge_span1_frac": round(float((span == 1).mean()), 3),
        "peak_live": peak_live,
        "peak_live_frac": round(peak_live / (inputs + ands), 4) if inputs + ands else 0,
        "const_pos": int((out_nodes == 0).sum()),
        "io_per_and": round((inputs + len(outs)) / ands, 4) if ands else math.inf,
        "value_bytes_per_64": 8 * nodes,
    }


def structure_vector(row):
    """Log-scaled shape features used to compare circuits."""
    return [math.log10(row["ands"]), math.log10(max(row["depth"], 1)), math.log10(max(row["avg_width"], 1)),
            row["peak_live_frac"], math.log10(max(row["edge_span_mean"], 1)),
            math.log10(row["io_per_and"] + 1e-3)]


def select_core(rows):
    """Tag the representative subset in place and return the chosen rows."""
    vectors = np.array([structure_vector(r) for r in rows])
    vectors = (vectors - vectors.mean(axis=0)) / np.maximum(vectors.std(axis=0), 1e-9)
    chosen = set()
    for i, r in enumerate(rows):
        if r["family"] == "epfl" or any(r["name"].startswith(p) for p in CORE_SERIES.get(r["family"], ())):
            chosen.add(i)
    for family in CORE_FAMILIES:
        for size_class, quota in CORE_QUOTA.items():
            bucket = [i for i, r in enumerate(rows) if r["family"] == family and r["size_class"] == size_class]
            quota = min(quota, CORE_REDUCED.get(family, quota), len(bucket))
            if not quota:
                continue
            # Most typical: smallest total distance to the rest of the bucket.
            spread = [np.linalg.norm(vectors[bucket] - vectors[i], axis=1).sum() for i in bucket]
            picks = [bucket[int(np.argmin(spread))]]
            while len(picks) < quota:
                taken = sorted(chosen | set(picks))
                gaps = [np.linalg.norm(vectors[taken] - vectors[i], axis=1).min() for i in bucket]
                picks.append(bucket[int(np.argmax(gaps))])
            chosen.update(picks)
    for i, r in enumerate(rows):
        r["subsets"] = "core" if i in chosen else ""
    return [rows[i] for i in sorted(chosen)]


def job(item):
    family, name, path = item
    try:
        return family, name, path, features(path), None
    except Exception as error:  # report and keep going
        return family, name, path, None, str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="build/aig_bench")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()
    out = Path(args.out)

    latches = {}
    report = out / "conversion.csv"
    if report.exists():
        with open(report, newline="") as f:
            for row in csv.DictReader(f):
                latches[(row["family"], row["name"])] = row["orig_latches"]

    items = [(p.parent.name, p.stem, p) for p in sorted((out / "suite").glob("*/*.aig"))]
    rows, errors = [], 0
    # Big circuits first so the pool does not end on one long job.
    items.sort(key=lambda item: -item[2].stat().st_size)
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for family, name, path, feats, error in pool.map(job, items):
            if error:
                errors += 1
                print(f"error: {path}: {error}", file=sys.stderr)
                continue
            row = {"family": family, "name": name, "path": str(path.relative_to(out)),
                   "orig_latches": latches.get((family, name), 0)}
            row.update(feats)
            rows.append(row)
    rows.sort(key=lambda r: (r["family"], r["ands"], r["name"]))
    core = select_core(rows)
    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'family':<13}{'count':>6}{'ANDs min':>11}{'ANDs max':>11}{'depth min':>10}{'depth max':>10}")
    for family in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == family]
        ands = [r["ands"] for r in group]
        depth = [r["depth"] for r in group]
        print(f"{family:<13}{len(group):>6}{min(ands):>11,}{max(ands):>11,}{min(depth):>10,}{max(depth):>10,}")
    classes = {}
    for r in rows:
        classes[r["size_class"]] = classes.get(r["size_class"], 0) + 1
    print(f"total {len(rows)} circuits, {errors} unreadable; by size: "
          + ", ".join(f"{c} {classes.get(c, 0)}" for _, c in SIZE_CLASSES + [(0, "huge")]))
    core_classes = {}
    for r in core:
        core_classes[r["size_class"]] = core_classes.get(r["size_class"], 0) + 1
    print(f"subset core: {len(core)} circuits, {sum(r['ands'] for r in core):,} ANDs; by size: "
          + ", ".join(f"{c} {core_classes.get(c, 0)}" for _, c in SIZE_CLASSES + [(0, "huge")]))


if __name__ == "__main__":
    main()

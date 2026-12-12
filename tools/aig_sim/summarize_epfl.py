"""Summarize unprofiled EPFL runs and, optionally, plot representative circuits."""

import argparse
import csv
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


TIMINGS = ("h2d_ms", "kernel_ms", "d2h_ms", "device_ms", "host_launch_ms", "host_wait_ms", "tune_ms",
           "wall_ms")
CASE_FIELDS = (
    "circuit", "inputs", "outputs", "ands", "depth", "median_level_width", "max_level_width",
    "patterns", "mode", "launches", "chunks", "words_per_tile", "blocks", "threads", "scratch_slots",
    "shared_scratch", "device_bytes", "setup_ms",
)
BASELINES = ("pattern", "gate")
CPU_BASELINES = ("cpu_v0", "cpu_v1")
GPU_MODES = ("pattern", "gate", "tiled_pinned")


def summarize(*samples_paths):
    grouped = defaultdict(list)
    for samples_path in samples_paths:
        with samples_path.open(newline="") as samples:
            for row in csv.DictReader(samples):
                grouped[row["circuit"], int(row["patterns"]), row["mode"]].append(row)

    summary = []
    for (_, patterns, _), rows in sorted(grouped.items()):
        row = {field: rows[0][field] for field in CASE_FIELDS}
        p25, _, p75 = quantiles([float(r["wall_ms"]) for r in rows], method="inclusive")
        row.update({field: median(float(r[field]) for r in rows) for field in TIMINGS})
        row.update(samples=len(rows), wall_p25_ms=p25, wall_p75_ms=p75,
                   million_patterns_per_s=patterns / (1000 * row["wall_ms"]))
        summary.append(row)
    return summary


def write_summary(path, rows):
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: f"{value:.6f}" if isinstance(value, float) else value
                             for field, value in row.items()})


def summarize_profile(path, launches, chunks):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        sm_count = db.execute("SELECT smCount FROM TARGET_INFO_GPU WHERE id = 0").fetchone()[0]
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            return None

        kernels = db.execute("SELECT start, end, gridX FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
        copies = defaultdict(list)
        for kind, start, end, size in db.execute("""
            SELECT operation.label, copy.start, copy.end, copy.bytes
            FROM CUPTI_ACTIVITY_KIND_MEMCPY AS copy
            JOIN ENUM_CUDA_MEMCPY_OPER AS operation ON operation.id = copy.copyKind
            ORDER BY copy.start
        """):
            copies[kind].append((end - start, size))

        api = db.execute("""
            SELECT SUM(runtime.end - runtime.start), COUNT(*)
            FROM CUPTI_ACTIVITY_KIND_RUNTIME AS runtime
            JOIN StringIds AS name ON name.id = runtime.nameId
            WHERE name.value GLOB 'cudaLaunchKernel*'
        """).fetchone()

    # A pipelined batch makes one H2D copy, kernel launch and D2H copy per chunk.
    h2d = copies["Host-to-Device"]
    d2h = copies["Device-to-Host"]
    batches = len(d2h) // chunks
    if (not batches or len(d2h) != batches * chunks or len(h2d) != batches * chunks or
            len(kernels) != batches * launches or api[1] != len(kernels)):
        raise ValueError(f"Incomplete CUDA activity trace in {path.name}")
    per_batch = lambda copies: [sum(duration for duration, _ in copies[i:i + chunks])
                                for i in range(0, len(copies), chunks)]

    kernel_sums = []
    kernel_gaps = []
    for first in range(0, len(kernels), launches):
        batch = kernels[first:first + launches]
        active = sum(end - start for start, end, _ in batch)
        span = max(end for _, end, _ in batch) - batch[0][0]
        kernel_sums.append(active)
        kernel_gaps.append(max(span - active, 0))  # Pipelined chunk kernels can overlap.

    return dict(profile=path.stem, traced_batches=batches, launches_per_batch=launches, sm_count=sm_count,
                median_grid_blocks=median(grid for _, _, grid in kernels),
                single_block_launch_pct=100 * sum(grid == 1 for _, _, grid in kernels) / len(kernels),
                sub_sm_grid_launch_pct=100 * sum(grid < sm_count for _, _, grid in kernels) / len(kernels),
                median_gpu_kernel_ms=median(kernel_sums) / 1e6, median_inter_kernel_gap_ms=median(kernel_gaps) / 1e6,
                avg_host_launch_api_ms=api[0] / (batches * 1e6),
                median_gpu_h2d_ms=median(per_batch(h2d)) / 1e6, median_gpu_d2h_ms=median(per_batch(d2h)) / 1e6,
                h2d_bytes=sum(size for _, size in h2d[:chunks]), d2h_bytes=sum(size for _, size in d2h[:chunks]))


def speedups(rows):
    """Tiled modes against the faster original kernel of each case, end to end and kernel only."""
    cases = defaultdict(dict)
    for row in rows:
        cases[row["circuit"], int(row["patterns"])][row["mode"]] = row
    table = []
    for (circuit, patterns), modes in sorted(cases.items()):
        if not all(mode in modes for mode in (*BASELINES, "tiled", "tiled_pinned")):
            continue
        base = min((modes[mode] for mode in BASELINES), key=lambda row: row["wall_ms"])
        base_kernel = min(modes[mode]["kernel_ms"] for mode in BASELINES)
        tiled, pinned = modes["tiled"], modes["tiled_pinned"]
        table.append(dict(circuit=circuit, patterns=patterns, ands=base["ands"], depth=base["depth"],
                          baseline_mode=base["mode"], baseline_wall_ms=base["wall_ms"],
                          tiled_wall_ms=tiled["wall_ms"], tiled_pinned_wall_ms=pinned["wall_ms"],
                          tiled_speedup=base["wall_ms"] / tiled["wall_ms"],
                          tiled_pinned_speedup=base["wall_ms"] / pinned["wall_ms"],
                          kernel_speedup=base_kernel / tiled["kernel_ms"],
                          baseline_device_bytes=int(base["device_bytes"]),
                          tiled_device_bytes=int(tiled["device_bytes"])))
    return table


def cpu_speedups(rows):
    """GPU modes against the single-threaded CPU baselines, end to end and kernel only.

    Suite sweeps skip V0 on very large workloads and the levelized GPU kernels when
    their values do not fit on the device; those cells are left empty.
    """
    cases = defaultdict(dict)
    for row in rows:
        cases[row["circuit"], int(row["patterns"])][row["mode"]] = row
    table = []
    for (circuit, patterns), modes in sorted(cases.items()):
        if "tiled_pinned" not in modes or not any(cpu in modes for cpu in CPU_BASELINES):
            continue
        entry = dict(circuit=circuit, patterns=patterns, ands=modes["tiled_pinned"]["ands"],
                     depth=modes["tiled_pinned"]["depth"])
        entry.update({f"{cpu}_ms": modes[cpu]["wall_ms"] if cpu in modes else "" for cpu in CPU_BASELINES})
        for gpu in GPU_MODES:
            entry[f"{gpu}_ms"] = modes[gpu]["wall_ms"] if gpu in modes else ""
            for cpu in CPU_BASELINES:
                both = gpu in modes and cpu in modes
                entry[f"{gpu}_vs_{cpu}"] = modes[cpu]["wall_ms"] / modes[gpu]["wall_ms"] if both else ""
                entry[f"{gpu}_kernel_vs_{cpu}"] = modes[cpu]["wall_ms"] / modes[gpu]["kernel_ms"] if both else ""
        table.append(entry)
    return table


def plot_latency(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullLocator, StrMethodFormatter

    cases = (("bar", "Barrel shifter"), ("div", "Divisor"),
             ("multiplier", "Multiplier"), ("mem_ctrl", "Memory controller"))
    # Categorical slots 1-4 of the dataviz reference palette, in fixed order. Three sit
    # below 3:1 contrast on white, so every panel labels its series directly.
    variants = (("pattern", "Pattern-only", "#257de0", "o"),
                ("gate", "Gate × pattern", "#f47230", "s"),
                ("tiled", "Tiled", "#00b894", "D"),
                ("tiled_pinned", "Tiled, pinned", "#f2a600", "^"))
    present = {row["mode"] for row in rows}
    variants = [variant for variant in variants if variant[0] in present]
    # Suite sweeps name circuits family/name.
    names = {row["circuit"] for row in rows}
    cases = [(name if name in names else f"epfl/{name}", title) for name, title in cases]
    if not all(name in names for name, _ in cases):
        print("latency plot skipped: the representative EPFL circuits are not in these results")
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    for ax, (circuit, title) in zip(axes.flat, cases):
        ends = []
        for mode, label, color, marker in variants:
            series = [row for row in rows if row["circuit"] == circuit and row["mode"] == mode]
            counts = [int(row["patterns"]) for row in series]
            ax.plot(counts, [row["wall_ms"] for row in series], label=label, color=color,
                    marker=marker, linewidth=2, markersize=6)
            ax.fill_between(counts, [row["wall_p25_ms"] for row in series],
                            [row["wall_p75_ms"] for row in series], color=color, alpha=0.13)
            ends.append([series[-1]["wall_ms"], label])
        # Spread end labels apart in log space so close series stay readable.
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] * 1.32)
        for value, label in ends:
            ax.annotate(label, (counts[-1], value), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#444444")
        ax.set_title(title, loc="left", fontweight="bold")
        # Set the log scale first; limits set on the linear scale can start below zero.
        ax.set_xscale("log", base=2)
        ax.set_xlim(counts[0] / 1.6, counts[-1] * 6)
        ax.set_yscale("log")
        ax.set_xticks(counts, [f"{count:,}" for count in counts])
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 3, 5, 7)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(loc="upper left", frameon=False)
    fig.supxlabel("Patterns per batch")
    fig.supylabel("End-to-end time (ms)")
    fig.suptitle("EPFL CUDA simulation latency", fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[2] / "build" / "epfl_gpu")
    parser.add_argument("--plot", action="store_true", help="write a PNG using Matplotlib")
    args = parser.parse_args()
    samples = [args.results / "timings.csv"]
    if (args.results / "cpu_timings.csv").exists():
        samples.append(args.results / "cpu_timings.csv")
    rows = summarize(*samples)
    write_summary(args.results / "summary.csv", rows)
    table = speedups(rows)
    if table:
        write_summary(args.results / "speedup.csv", table)
    cpu_table = cpu_speedups(rows)
    if cpu_table:
        write_summary(args.results / "cpu_speedup.csv", cpu_table)
    shapes = {f'{row["circuit"]}-{row["patterns"]}-{row["mode"]}': (int(row["launches"]), int(row["chunks"]))
              for row in rows}
    traces = []
    for profile in sorted((args.results / "profiles").glob("*.sqlite")):
        if profile.stem in shapes:
            stats = summarize_profile(profile, *shapes[profile.stem])
            if stats is not None:
                traces.append(stats)
    if traces:
        write_summary(args.results / "profile_summary.csv", traces)
    if args.plot:
        plot_latency(rows, args.results / "latency.png")
    print(f"{len(rows)} cases and {len(traces)} traces summarized in {args.results}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the AIG benchmark suite for the CPU/GPU/heterogeneous simulators.

Every circuit ends up as a combinational, normalized binary AIGER file that
tools/aig_sim/benchmark.cpp (MiniAIG reader) accepts:
  * real circuits are read with ABC, strashed, and sequential ones are cut at
    the latches with `comb` (latch outputs become PIs, latch inputs POs);
  * synthetic circuits come from ABC `gen` and from a seeded layered random
    generator whose depth, width and fanin locality are set directly.

Stages (default: all):
  fetch     download archives into OUT/downloads and extract them
  convert   real circuits -> OUT/suite/<family>/<name>.aig
  generate  synthetic and structural-variant circuits
Run characterize.py afterwards to write OUT/manifest.csv.

Run under Linux/WSL with python3 -I from the repository root:
  python3 -I tools/aig_sim/bench/make_suite.py --abc ./abc
"""

import argparse
import concurrent.futures as cf
import csv
import hashlib
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

BERKELEY = "https://people.eecs.berkeley.edu/~alanmi/benchmarks"
OPENABCD = "https://raw.githubusercontent.com/NYU-MLDA/OpenABC/master/bench_openabcd"
EPFL_GIT = "https://github.com/lsils/benchmarks.git"
MTM_URL = "https://zenodo.org/api/records/2572934/files/EPFL_complete.tar.gz/content"

# name -> url; each archive is extracted into OUT/extract/<name>/.
ARCHIVES = {
    "iscas89": f"{BERKELEY}/iscas/iscas85_benchmarks_aiger.zip",  # holds the s* (ISCAS'89) circuits
    "itc99": f"{BERKELEY}/itc/itc00_benchmarks_aiger.zip",
    "iwls2005": f"{BERKELEY}/iwls2005/iwls2005_benchmarks_seq_aigs.zip",
    "iwls2005_large": f"{BERKELEY}/iwls2005_large_blif.zip",
    "mcnc": f"{BERKELEY}/processed/mcnc91_comb.zip",  # also holds ISCAS'85 C*.blif
    "hwmcc11": f"{BERKELEY}/hwmcc/hwmcc11_multi.zip",
    "hwmcc20": "https://fmv.jku.at/hwmcc20/hwmcc20benchmarks.tar.xz",
}

# OpenABC-D IPs (synthesized OpenCores/GitHub RTL, bench format). Designs that
# are already in EPFL, ISCAS'85, MCNC or IWLS 2005 under the same name are left out.
OPENABCD_DESIGNS = [
    "aes", "aes_secworks", "aes_xcrypt", "apex1", "bc0", "bp_be", "des3_area", "dft", "dynamic_node",
    "fir", "fpu", "idft", "iir", "jpeg", "mainpla", "pci", "picosoc", "sha256", "tinyRocket",
]

# Family order is also the priority for de-duplication: a later circuit with
# the same AIGER bytes as an earlier one is dropped.
MIN_ANDS = 100
ABC_TIMEOUT = 1200

# Structural variants of the EPFL originals: same function, different structure.
# (`balance` alone is left out: on these circuits it reproduces the original almost exactly.)
EPFL_SCRIPTS = {
    "resyn2": "balance; rewrite; refactor; balance; rewrite; rewrite -z; balance; refactor -z; rewrite -z; balance",
    "dc2": "dc2",
}
# Width scaling: `double` places k copies side by side, so the depth stays fixed.
DOUBLE_BASES = ["arithmetic/multiplier", "arithmetic/sin", "arithmetic/log2", "random_control/voter",
                "random_control/arbiter", "arithmetic/sqrt"]
DOUBLE_TIMES = [1, 2, 3, 4]
# ABC generators: ripple-carry adder (deep and narrow), array multiplier,
# sorting network and mesh.
ABC_GEN = [("adder", "-a", [64, 256, 1024, 4096, 16384]),
           ("mult", "-m", [16, 32, 64, 128, 256]),
           ("sorter", "-s", [32, 64, 128, 256, 512]),
           ("mesh", "-e", [8])]  # ABC `gen -e` repeats PI names in larger meshes
# Layered random AIGs: total ANDs x depth x fanin locality.
RANDOM_SIZES = [1 << 14, 1 << 17, 1 << 20]
RANDOM_DEPTHS = [8, 32, 128, 512, 2048, 8192]
RANDOM_MIN_WIDTH = 8
RANDOM_MAX_OUTPUTS = 256


def log(*args):
    print(*args, file=sys.stderr, flush=True)


# --------------------------------------------------------------------- fetch

def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return
    log(f"download {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "aig-bench-fetch"})
    with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    tmp.rename(dest)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(archive, dest, member_filter=None):
    if dest.exists():
        return
    tmp = dest.with_name(dest.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)  # zipfile drops absolute paths and ".."
    else:
        with tarfile.open(archive) as t:
            members = [m for m in t.getmembers() if member_filter is None or member_filter(m.name)]
            t.extractall(tmp, members=members, filter="data")
    tmp.rename(dest)


def fetch(out, args):
    downloads, extracted = out / "downloads", out / "extract"
    downloads.mkdir(parents=True, exist_ok=True)
    extracted.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, url in ARCHIVES.items():
        archive = downloads / url.rsplit("/", 1)[1]
        download(url, archive)
        only_aig = (lambda n: n.endswith(".aig")) if name == "hwmcc20" else None
        extract(archive, extracted / name, only_aig)
        rows.append((name, url, archive.name, sha256(archive)))

    bench_dir = extracted / "openabcd"
    bench_dir.mkdir(exist_ok=True)
    for design in OPENABCD_DESIGNS:
        url = f"{OPENABCD}/{design}_orig.bench"
        path = bench_dir / f"{design}.bench"
        download(url, path)
        rows.append(("openabcd", url, path.name, sha256(path)))

    epfl = epfl_dir(out)
    if not (epfl / "arithmetic").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "--no-tags", EPFL_GIT, str(epfl)], check=True,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    commit = subprocess.run(["git", "-C", str(epfl), "rev-parse", "HEAD"], capture_output=True, text=True)
    rows.append(("epfl", EPFL_GIT, str(epfl), commit.stdout.strip()))

    if args.with_mtm:
        archive = downloads / "EPFL_complete.tar.gz"
        download(MTM_URL, archive)
        mtm = re.compile(r"(^|/)(sixteen|twenty|twentythree)\.aig$")
        extract(archive, extracted / "mtm", lambda n: bool(mtm.search(n)))
        rows.append(("mtm", MTM_URL, archive.name, sha256(archive)))

    with open(out / "sources.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "url", "file", "sha256_or_commit"])
        writer.writerows(rows)


def epfl_dir(out):
    # Reuse the clone made by run_epfl.sh when it exists.
    shared = Path("build/epfl_gpu/epfl")
    return shared if (shared / "arithmetic").is_dir() else out / "downloads" / "epfl"


# ------------------------------------------------------------------ convert

READERS = {".aig": "read_aiger", ".blif": "read_blif", ".bench": "read_bench", ".v": "read_verilog"}
STATS = re.compile(r"i/o\s*=\s*(\d+)/\s*(\d+)(?:\(c=\d+\))?\s+lat\s*=\s*(\d+)\s+and\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")


def run_abc(abc, commands, timeout=ABC_TIMEOUT):
    result = subprocess.run([abc, "-c", "; ".join(commands)], capture_output=True, text=True, timeout=timeout)
    return result.stdout + result.stderr


def strip_symbols(src, dest):
    """Copy a binary AIGER file without its symbol table and comments.

    ABC rejects some files whose symbol table repeats a name, and its own
    comment holds a timestamp; neither names nor comments matter here. Handles headers with B and C counts; J and F must be zero.
    """
    data = Path(src).read_bytes()
    pos = data.index(b"\n") + 1
    header = list(map(int, data[:pos].split()[1:]))
    _, _, latches, outputs, ands = header[:5]
    extra = header[5:7]
    if any(header[7:]):
        raise ValueError("justice and fairness sections are not supported")
    for _ in range(latches + outputs + sum(extra)):
        pos = data.index(b"\n", pos) + 1
    for _ in range(2 * ands):
        while data[pos] & 0x80:
            pos += 1
        pos += 1
    Path(dest).write_bytes(data[:pos])


def merge_property_outputs(path):
    """Turn AIGER 1.9 bad-state and constraint outputs into ordinary POs.

    ABC writes the properties of HWMCC circuits as B and C sections. With no
    latches those lines follow the output lines and have the same format, so
    rewriting the header gives a plain AIGER 1.0 file (outputs, then bad
    states, then constraints) that the MiniAIG reader accepts.
    """
    data = Path(path).read_bytes()
    newline = data.index(b"\n")
    header = list(map(int, data[:newline].split()[1:]))
    if len(header) == 5:
        return
    m, i, latches, outputs, ands = header[:5]
    if latches or any(header[7:]):
        raise ValueError(f"unexpected AIGER header {header}")
    outputs += sum(header[5:7])
    Path(path).write_bytes(f"aig {m} {i} 0 {outputs} {ands}".encode() + data[newline:])


def convert_job(job):
    """Run one ABC conversion. Returns (job, status, message, original latches)."""
    abc, family, name, commands, dest = job
    tmp = dest.with_name(dest.name + ".tmp.aig")
    tail = ["print_stats", "comb", "strash", "print_stats", f"write_aiger {tmp}"]
    try:
        output = run_abc(abc, commands + tail)
        stats = STATS.findall(output)
        source = commands[0].split(" ", 1)[1]
        if (len(stats) < 2 or not tmp.exists()) and commands[0].startswith("read_aiger"):
            stripped = dest.with_name(dest.name + ".nosym.aig")
            strip_symbols(source, stripped)
            output = run_abc(abc, [f"read_aiger {stripped}"] + commands[1:] + tail)
            stripped.unlink()
    except subprocess.TimeoutExpired:
        return job, "timeout", "", ""
    except (ValueError, IndexError) as error:
        return job, "failed", f"strip_symbols: {error}", ""
    stats = STATS.findall(output)
    if len(stats) < 2 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        return job, "failed", " ".join(output.split())[-300:], ""
    try:
        merge_property_outputs(tmp)
        strip_symbols(tmp, tmp)  # ABC's comment holds a timestamp; drop it so output bytes are reproducible
    except (ValueError, IndexError) as error:
        tmp.unlink()
        return job, "failed", str(error), ""
    latches, ands = int(stats[0][2]), int(stats[-1][3])
    if ands < MIN_ANDS:
        tmp.unlink()
        return job, "too_small", f"{ands} ANDs", latches
    tmp.rename(dest)
    return job, "ok", "", latches


def read_input(path):
    return f"{READERS[path.suffix]} {path}"


def real_jobs(out, abc, args):
    extracted = out / "extract"
    suite = out / "suite"
    jobs = []
    used = set()

    def add(family, name, commands):
        unique, k = name, 1
        while (family, unique) in used:  # same file name in two source folders
            k += 1
            unique = f"{name}_{k}"
        used.add((family, unique))
        jobs.append((abc, family, unique, commands, suite / family / f"{unique}.aig"))

    epfl = epfl_dir(out)
    for category in ("arithmetic", "random_control"):
        for path in sorted((epfl / category).glob("*.aig")):
            add("epfl", path.stem, [read_input(path), "strash"])
    for kind in ("size", "depth"):
        for path in sorted((epfl / "best_results" / kind).glob("*.blif")):
            add("epfl_best", re.sub(r"_\d{4}$", "", path.stem), [read_input(path), "strash"])

    for path in sorted((extracted / "mcnc").rglob("*.blif")):
        family = "iscas85" if re.fullmatch(r"C\d+", path.stem) else "mcnc"
        add(family, path.stem, [read_input(path), "strash"])

    simple = [("iscas89", "*.aig"), ("itc99", "*.aig"), ("iwls2005", "*.aig"), ("hwmcc11", "*.aig")]
    for family, pattern in simple:
        for path in sorted((extracted / family).rglob(pattern)):
            if not path.name.startswith("_all"):
                add(family, path.stem, [read_input(path), "strash"])
    for path in sorted((extracted / "iwls2005_large").rglob("*.blif")):
        add("iwls2005", path.stem, [read_input(path), "strash"])
    for path in sorted((extracted / "openabcd").glob("*.bench")):
        add("openabcd", path.stem, [read_input(path), "strash"])

    hwmcc20 = extracted / "hwmcc20"
    designs = set()
    for path in sorted(hwmcc20.rglob("*.aig")):
        # e.g. hwmcc20/aig/2019/mann/data-integrity/unsafe/x.aig -> mann_x
        parts = path.relative_to(hwmcc20).parts
        group = parts[3] if len(parts) > 4 else "misc"
        # x-p038, x-p048, ... check different properties of one design; keep one.
        design = f"{group}_{re.sub(r'-p\d+$', '', path.stem)}"
        if design not in designs:
            designs.add(design)
            add("hwmcc20", design, [read_input(path), "strash"])

    if (extracted / "mtm").is_dir():
        for path in sorted((extracted / "mtm").rglob("*.aig")):
            add("mtm", path.stem, [read_input(path), "strash"])
    return jobs


def variant_jobs(out, abc):
    epfl = epfl_dir(out)
    jobs = []
    for category in ("arithmetic", "random_control"):
        for path in sorted((epfl / category).glob("*.aig")):
            for tag, script in EPFL_SCRIPTS.items():
                jobs.append((abc, "epfl_opt", f"{path.stem}_{tag}", [read_input(path), "strash", script],
                             out / "suite" / "epfl_opt" / f"{path.stem}_{tag}.aig"))
    for base in DOUBLE_BASES:
        path = epfl / f"{base}.aig"
        stem = path.stem
        for times in DOUBLE_TIMES:
            name = f"{stem}_x{1 << times}"
            jobs.append((abc, "scaled", name, [read_input(path), "logic"] + ["double"] * times + ["strash"],
                         out / "suite" / "scaled" / f"{name}.aig"))
    return jobs


def gen_jobs(out, abc):
    work = out / "work" / "gen"
    work.mkdir(parents=True, exist_ok=True)
    jobs = []
    for label, flag, sizes in ABC_GEN:
        for n in sizes:
            name = f"{label}{n}"
            blif = work / f"{name}.blif"
            jobs.append((abc, "synth_abc", name, [f"gen {flag} -N {n} {blif}", f"read_blif {blif}", "strash"],
                         out / "suite" / "synth_abc" / f"{name}.aig"))
    return jobs


def run_jobs(out, jobs, workers, report):
    seen = {}  # sha256 of finished files -> path, for de-duplication
    for path in sorted((out / "suite").rglob("*.aig")):
        seen.setdefault(sha256(path), path)
    todo = []
    for job in jobs:
        dest = job[4]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            todo.append(job)
    log(f"{len(todo)} of {len(jobs)} conversions to run")
    results = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for job, status, message, latches in pool.map(convert_job, todo):
            _, family, name, _, dest = job
            if status == "ok":
                digest = sha256(dest)
                if digest in seen and seen[digest] != dest:
                    status, message = "duplicate", str(seen[digest].relative_to(out))
                    dest.unlink()
                else:
                    seen[digest] = dest
            results.append((family, name, status, latches, message))
            if status not in ("ok", "too_small", "duplicate"):
                log(f"{status}: {family}/{name} {message}")
    # The report keeps one row per circuit; a rerun replaces that circuit's row.
    rows = {}
    if report.exists():
        with open(report, newline="") as f:
            for row in csv.reader(f):
                # Drop rows of circuits whose file was removed since.
                if row and row[0] != "family" and (row[2] != "ok" or (out / "suite" / row[0] / f"{row[1]}.aig").exists()):
                    rows[(row[0], row[1])] = row
    for row in results:
        rows[(row[0], row[1])] = list(row)
    with open(report, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["family", "name", "status", "orig_latches", "note"])
        writer.writerows(rows[key] for key in sorted(rows))
    counts = {}
    for _, _, status, _, _ in results:
        counts[status] = counts.get(status, 0) + 1
    log(f"conversion results: {counts}")


# ----------------------------------------------------------- random layered

def encode_varint(x, out):
    while x & ~0x7F:
        out.append((x & 0x7F) | 0x80)
        x >>= 7
    out.append(x)


def write_aiger(path, num_inputs, gates, outputs):
    """gates: list of (rhs0, rhs1) literals in topological order; node of gate i is num_inputs + 1 + i."""
    body = bytearray()
    for i, (a, b) in enumerate(gates):
        lhs = 2 * (num_inputs + 1 + i)
        hi, lo = (a, b) if a >= b else (b, a)
        assert lhs > hi
        encode_varint(lhs - hi, body)
        encode_varint(hi - lo, body)
    header = f"aig {num_inputs + len(gates)} {num_inputs} 0 {len(outputs)} {len(gates)}\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write("".join(f"{o}\n" for o in outputs).encode())
        f.write(body)
        f.write(b"c\nlayered random AIG for aig_sim benchmarks\n")


def layered_random(path, seed, total_ands, depth, locality):
    """Random AIG with `depth` levels of equal width, then a reduction tail.

    Fanin 0 comes from the previous level through a permutation, so every node
    of a level has a fanout and each gate sits exactly one level higher.
    Fanin 1 comes from the last 4 levels (local) or from any earlier node
    (global); global fanins keep values alive longer and hurt locality.
    The reduction tail ANDs pairs until at most RANDOM_MAX_OUTPUTS remain, so
    wide circuits do not end with a very large PO count.
    """
    rng = random.Random(seed)
    width = total_ands // depth
    num_inputs = min(max(width, 32), 1024)
    # Node ids of a level form a contiguous range; starts[l] is the first id of level l.
    starts = [1, num_inputs + 1]
    gates = []

    def lit(node):
        return 2 * node + (rng.random() < 0.5)

    for _ in range(depth):
        prev_lo, cur = starts[-2], starts[-1]
        prev_size = cur - prev_lo
        perm = list(range(prev_size))
        rng.shuffle(perm)
        lo = starts[max(0, len(starts) - 5)] if locality == "local" else 1
        for i in range(width):
            a = prev_lo + perm[i % prev_size]
            b = rng.randrange(lo, cur - 1)
            if b >= a:
                b += 1  # uniform over [lo, cur) without a
            gates.append((lit(a), lit(b)))
        starts.append(cur + width)
    tail = list(range(starts[-2], starts[-1]))
    next_id = starts[-1]
    while len(tail) > RANDOM_MAX_OUTPUTS:
        nxt = []
        for i in range(0, len(tail) - 1, 2):
            gates.append((lit(tail[i]), lit(tail[i + 1])))
            nxt.append(next_id)
            next_id += 1
        if len(tail) % 2:
            nxt.append(tail[-1])
        tail = nxt
    write_aiger(path, num_inputs, gates, [lit(n) for n in tail])


def random_specs():
    for size in RANDOM_SIZES:
        for depth in RANDOM_DEPTHS:
            if size // depth < RANDOM_MIN_WIDTH:
                continue
            for locality in ("local", "global"):
                yield size, depth, locality


def random_job(spec):
    path, seed, size, depth, locality = spec
    layered_random(path, seed, size, depth, locality)
    return path


def generate_random(out, workers):
    dest = out / "suite" / "synth_random"
    dest.mkdir(parents=True, exist_ok=True)
    specs = []
    for size, depth, locality in random_specs():
        name = f"rand_n{size >> 10}k_d{depth}_{locality}"
        path = dest / f"{name}.aig"
        if not path.exists():
            seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
            specs.append((path, seed, size, depth, locality))
    log(f"{len(specs)} random circuits to generate")
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        for path in pool.map(random_job, specs):
            log(f"generated {path.name}")


# --------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="*", help="fetch, convert and/or generate (default: all three)")
    parser.add_argument("--abc", default=os.environ.get("ABC", "./abc"), help="ABC executable (default: $ABC or ./abc)")
    parser.add_argument("--out", default="build/aig_bench", help="output directory (default: build/aig_bench)")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--with-mtm", action="store_true",
                        help="also fetch the EPFL MtM circuits (2 GB download, 10M+ ANDs each)")
    args = parser.parse_args()

    stages = ["fetch", "convert", "generate"]
    if not args.stages:
        args.stages = stages
    elif not set(args.stages) <= set(stages):
        parser.error(f"stages must be among {stages}")
    out = Path(args.out)
    abc = str(Path(args.abc).resolve())
    if "fetch" not in args.stages or "convert" in args.stages or "generate" in args.stages:
        if not os.access(abc, os.X_OK):
            sys.exit(f"ABC executable not found: {abc} (build it with `make` or pass --abc)")
    report = out / "conversion.csv"
    if "fetch" in args.stages:
        fetch(out, args)
    if "convert" in args.stages:
        run_jobs(out, real_jobs(out, abc, args), args.jobs, report)
    if "generate" in args.stages:
        run_jobs(out, variant_jobs(out, abc) + gen_jobs(out, abc), args.jobs, report)
        generate_random(out, args.jobs)


if __name__ == "__main__":
    main()

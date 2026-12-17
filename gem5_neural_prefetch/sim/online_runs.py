"""Fixed-work gem5 runs. Source sim/env.sh on Sacramento first.

    python sim/online_runs.py --tag short --jobs 12
    python sim/online_runs.py --arms fast,step,conventional,neural --windows gap_cc_kron20

IPC uses exactly the M9 commit ROI. gem5 traffic statistics include the
post-ROI drain in configs/run.py and carry their own instruction denominator.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from statistics import geometric_mean

STUDY = Path(__file__).resolve().parents[1]
SIM = STUDY / "sim"
RAW = STUDY / "raw"
REPORT = STUDY / "measurement/online"
CONFIGS = REPORT / "configs"
REGISTRY = json.loads((SIM / "workloads.json").read_text())
CONTROLS = {
    "fast": "m9_fast_d32_h1_w1_b2",
    "conventional": "m9_all_d32_h2_w4_b2",
    "step": "m9_step_d32_h1_w4_b2",
}


def names(raw, choices, aliases):
    if not raw:
        return list(choices)
    chosen = []
    for token in raw.split(","):
        key = aliases.get(token, token)
        if key not in choices:
            raise ValueError(f"Unknown {token!r}. Choose from {', '.join(choices)}")
        if key not in chosen:
            chosen.append(key)
    return chosen


def windows(raw=None):
    later = {
        name: f"{name}__o{offset}"
        for name, s in REGISTRY.items()
        if s["kind"] == "gap"
        for offset in s["offsets"]
        if offset
    }
    return names(raw, later.values(), later)


def arms(raw=None):
    files = sorted(p.stem for p in CONFIGS.glob("*.txt"))
    if set(files).intersection(CONTROLS):
        raise ValueError("Descriptor name conflicts with control")
    return names(raw, [*CONTROLS, *files], {v: k for k, v in CONTROLS.items()})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request(window, arm, warmup, measure, model_dir=None):
    name, offset = window.rsplit("__o", 1)
    spec = REGISTRY[name]
    gem = Path(os.environ["GEM5_BIN"]).resolve()
    binary = STUDY.parent / spec["binary"]
    cpt = RAW / "checkpoints" / name / f"cpt_{offset}"
    argv = shlex.split(spec["args"])
    inputs = []
    if spec["kind"] == "gap":
        graph = argv.index("-f") + 1
        graph_path = STUDY.parent / argv[graph]
        argv[graph] = str(graph_path)
        inputs.append(graph_path)
    mode = CONTROLS.get(arm, CONTROLS["fast"])
    args = [
        "--binary",
        str(binary),
        "--args",
        shlex.join(argv),
        "--checkpoint",
        str(cpt),
        "--arm",
        mode,
        "--warmup",
        str(warmup),
        "--measure",
        str(measure),
    ]
    files = [SIM / "configs" / f for f in ("run.py", "np_machine.py", "m9_config.py")]
    if arm not in CONTROLS:
        config = (model_dir or CONFIGS) / (arm + ".txt")
        args += ["--neural-config", str(config)]
        files.append(config)
        for token in shlex.split(config.read_text(), comments=True):
            ref = STUDY / token
            if ref.is_file():
                files.append(ref)
    # Bind model bytes, simulator revision and restored memory to cached results.
    large = [gem, binary, *inputs, cpt / "m5.cpt", *sorted(cpt.glob("*.pmem"))]
    stamps = {}
    for p in large:
        s = p.stat()
        stamps[str(p)] = [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]
    return {
        "window": window,
        "arm": arm,
        "mode": mode,
        "warmup": warmup,
        "measure": measure,
        "gem5": str(gem),
        "args": args,
        "inputs": stamps,
        "sha256": {str(p): digest(p) for p in files},
    }


def command(job, path):
    return [
        job["gem5"],
        f"--outdir={path / 'm5out'}",
        str(SIM / "configs/run.py"),
        *job["args"],
        "--stdout",
        str(path / "stdout.txt"),
    ]


def stats(path, measure):
    """Use one complete ROI dump. Never sum a repeated shutdown dump."""
    for block in path.read_text().split("Begin Simulation Statistics")[1:]:
        body, end, _ = block.partition("End Simulation Statistics")
        if not end:
            continue
        values = {}
        for line in body.splitlines():
            tokens = line.partition("#")[0].split()
            if len(tokens) < 2:
                continue
            value = float(tokens[1])
            if math.isfinite(value):
                values[tokens[0]] = value
        if values.get("simInsts", 0) >= measure:
            break
    else:
        raise ValueError(f"{path} lacks a complete ROI dump")
    mem = "board.memory.mem_ctrl."
    out = {
        "stats_instructions": int(values["simInsts"]),
        "stats_ticks": int(values["simTicks"]),
        "stats_extra_insts": int(values["simInsts"]) - measure,
    }
    for key, metric in {
        "dram_read_bytes": "dram.dramBytesRead",
        "dram_write_bytes": "dram.dramBytesWritten",
        "dram_read_bursts": "dram.readBursts",
        "dram_write_bursts": "dram.writeBursts",
        "controller_read_requests": "readReqs",
        "controller_write_requests": "writeReqs",
        "controller_avg_read_queue": "avgRdQLen",
        "controller_avg_write_queue": "avgWrQLen",
        "controller_read_retries": "numRdRetry",
        "controller_write_retries": "numWrRetry",
    }.items():
        out[key] = values.get(mem + metric)
    out["dram_bytes"] = int(out["dram_read_bytes"] + out["dram_write_bytes"])
    ki = out["stats_instructions"] / 1000
    out["dram_bytes_per_ki"] = out["dram_bytes"] / ki
    for level in ("l1d", "l2", "l3"):
        path = f"board.cache_hierarchy.{level}."
        for key, metric in {
            "demand_accesses": "demandAccesses::total",
            "demand_misses": "demandMisses::total",
            "mshr_hits": "demandMshrHits::total",
            "mshr_misses": "demandMshrMisses::total",
            "mshr_blocked_cycles": "blockedCycles::no_mshrs",
        }.items():
            v = values.get(path + metric)
            out[level + "_" + key] = v
            if key in ("demand_misses", "mshr_blocked_cycles"):
                out[level + "_" + key + "_per_ki"] = v / ki if v is not None else None
        if level != "l3":
            for k in ("pfIssued", "pfUseful", "pfUnused", "pfHitInMSHR"):
                out[level + "_" + k] = values.get(path + "prefetcher." + k)
    for key in ("rdAccesses", "rdMisses", "wrAccesses", "wrMisses"):
        out["dtb_" + key] = values.get("board.processor.cores.core.mmu.dtb." + key)
    return out


def read_run(job, path):
    d = path / "m5out"
    info = json.loads((d / "run_info.json").read_text())
    m9 = json.loads((d / "m9.json").read_text())
    # Archived simulator images emit one obsolete diagnostic.
    m9.pop("learned_rank_changed", None)
    measured = job["measure"]
    if (
        info["arm"] != job["mode"]
        or info["warmup_instructions"] != job["warmup"]
        or info["measured_instructions"] != measured
        or m9["roi_insts"] != measured
    ):
        raise ValueError(f"{path} has a different arm or instruction window")
    period = info["clock_period_ticks"]
    cycles = m9["online_ticks"] / period
    if cycles <= 0:
        raise ValueError(f"Empty ROI in {path}")
    row = dict(
        window=job["window"],
        arm=job["arm"],
        mode=job["mode"],
        warmup=job["warmup"],
        period=period,
        cycles=cycles,
        ipc=measured / cycles,
        **m9,
    )
    row.update(stats(d / "stats.txt", measured))
    row["run"] = str(path.relative_to(STUDY))
    return row


def run(job, tag, summary_only=False):
    manifest = json.dumps(job, sort_keys=True, indent=2) + "\n"
    key = hashlib.sha256(manifest.encode()).hexdigest()[:16]
    label = job["window"] + "__" + job["arm"]
    path = RAW / "online" / tag / label / key
    if (path / "complete.json").exists() and (path / "complete.json").read_text() == manifest:
        return read_run(job, path)
    if summary_only:
        raise FileNotFoundError(f"No completed matching run at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # A failed attempt keeps its log and can never supply counters to a retry.
    attempt = path.with_name(key + f".running-{os.getpid()}")
    attempt.mkdir()
    (attempt / "request.json").write_text(manifest)
    streams = nullcontext()
    if job.get("log_codec") == "zstd":
        from trace_io import compressed_logs

        streams = compressed_logs(attempt / "m5out", include_hold="hold" in job)
    env = {**os.environ, "NP_HOLD": job["hold"]} if "hold" in job else None
    if job.get("pressure_samples"):
        env = {**(env or os.environ), "NP_PRESSURE_LOG": str(attempt / "m5out/pressure.csv")}
    with (attempt / "gem5.log").open("w") as log, streams:
        code = subprocess.call(
            ["nice", "-n", "19", *command(job, attempt)],
            cwd=STUDY,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if code:
        raise RuntimeError(f"gem5 exited {code}, see {attempt / 'gem5.log'}")
    row = read_run(job, attempt)
    (attempt / "complete.json").write_text(manifest)
    attempt.rename(path)
    row["run"] = str(path.relative_to(STUDY))
    return row


def summarize(rows):
    lookup = {(r["window"], r["arm"]): r for r in rows}
    for row in rows:
        for arm in CONTROLS:
            control = lookup.get((row["window"], arm))
            if control:
                row[f"ipc_vs_{arm}_pct"] = 100 * (row["ipc"] / control["ipc"] - 1)
                if control["dram_bytes_per_ki"]:
                    row[f"traffic_vs_{arm}_pct"] = 100 * (
                        row["dram_bytes_per_ki"] / control["dram_bytes_per_ki"] - 1
                    )
    for scope in ("all", "no_pr"):
        for arm in sorted({r["arm"] for r in rows}):
            group = [
                r
                for r in rows
                if r["arm"] == arm and (scope == "all" or not r["window"].startswith("gap_pr_"))
            ]
            if not group:
                continue
            record = {
                "arm": arm,
                "scope": scope,
                "windows": len(group),
                "ipc_geomean": geometric_mean(r["ipc"] for r in group),
                "cycles": sum(r["cycles"] for r in group),
                "dram_bytes": sum(r["dram_bytes"] for r in group),
            }
            for base in CONTROLS:
                for metric in ("ipc", "traffic"):
                    k = f"{metric}_vs_{base}_pct"
                    if all(k in r for r in group):
                        record[k] = 100 * (geometric_mean(1 + r[k] / 100 for r in group) - 1)
                        if metric == "ipc":
                            record["wins_vs_" + base] = sum(r[k] > 0 for r in group)
            yield record


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="short")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument(
        "--replicate",
        type=int,
        help="Additional model seed. Reuse the fixed controls under the same tag.",
    )
    p.add_argument("--arms", help="comma-separated controls and descriptor stems")
    p.add_argument("--windows", help="comma-separated registered later windows or workload names")
    p.add_argument("--warmup", type=int, default=250000)
    p.add_argument("--measure", type=int, default=1000000)
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    opt = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", opt.tag) or opt.tag == "configs":
        p.error("Choose a tag for this run")
    models = CONFIGS / str(opt.replicate) if opt.replicate else CONFIGS
    tasks = [
        request(w, a, opt.warmup, opt.measure, models)
        for w in windows(opt.windows)
        for a in arms(opt.arms)
    ]
    if opt.dry_run:
        for t in tasks:
            print(t["window"], t["arm"], shlex.join(t["args"]))
        return
    rows = []
    destination = opt.tag + ("_" + str(opt.replicate) if opt.replicate else "")
    with ThreadPoolExecutor(opt.jobs) as pool:
        futures = [
            pool.submit(run, t, opt.tag if t["arm"] in CONTROLS else destination, opt.summary_only)
            for t in tasks
        ]
        for f in as_completed(futures):
            r = f.result()
            print(r["window"], r["arm"], "IPC", round(r["ipc"], 5), flush=True)
            rows.append(r)
    rows.sort(key=lambda r: (r["window"], r["arm"]))
    summary = list(summarize(rows))
    write(RAW / "online" / destination / "windows.csv", rows)
    write(RAW / "online" / destination / "summary.csv", summary)
    for r in summary:
        if r["scope"] == "all":
            print(r)


if __name__ == "__main__":
    main()

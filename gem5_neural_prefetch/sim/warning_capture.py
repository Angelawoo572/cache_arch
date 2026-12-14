"""Trace native Stride decisions and same-execution architectural data on Fast B2."""

import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import traversal_matrix as matrix
import np_runs

ROOT = matrix.RAW / "m10"
ARM = matrix.arm("fast", b=2)


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def measure(win):
    ref = matrix.Job(win, ARM)
    spec = matrix.REGISTRY[win.name]
    out = ROOT / win.key
    if not out.exists():
        out.mkdir()
        command = [
            np_runs.GEM5,
            f"--outdir={out / 'm5out'}",
            matrix.SIM / "configs/run.py",
            "--binary",
            np_runs.CACHE / spec["binary"],
            "--args",
            spec["args"],
            "--checkpoint",
            win.checkpoint,
            "--arm",
            ARM,
            "--warmup",
            win.warmup,
            "--measure",
            win.measure,
            "--stdout",
            out / "stdout.txt",
            "--capture",
            out / "capture",
            "--trace-stride",
        ]
        code, elapsed = np_runs.launch(command, out / "gem5.log", limit=True)
        if code:
            raise RuntimeError(f"{win.key}: gem5 exited {code}, see {out}/gem5.log")
        print(f"{win.key} finished in {elapsed:.1f}s", flush=True)
    matrix.check(ref, out)
    matrix.check(ref, ref.path)
    old, new = [matrix.read(p / "capture/capture_counts.json") for p in (ref.path, out)]
    checks = [
        "enable_tick",
        "finish_tick",
        "v1_address_hash",
        "committed_loads",
        "load_value_hash",
        "committed_uops",
    ]
    for field in checks:
        matrix.require(new[field] == old[field], (win.key, field, new[field], old[field]))
    row = dict(window=win.key, **{k: new[k] for k in checks})
    for s in ["load_time", "cache", "fill_content", "s7", "s10", "stride", "load", "uop"]:
        f = Path("m5out" if s in ("s7", "s10", "stride") else "capture") / (s + ".u64le.gz")
        digest = fingerprint(out / f)
        if s not in ("stride", "load", "uop"):
            matrix.require(digest == fingerprint(ref.path / f), f"{win.key} {s} changed")
        row[s + "_sha256"] = digest
    with (out / "m5out/stride.index.csv").open() as f:
        row["decisions"] = sum(int(r["rows"]) for r in csv.DictReader(f))
    matrix.require(row["decisions"] > 0, win.key)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--micro", action="store_true")
    options = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    profile = "smoke" if options.micro else "sweep"
    windows = [w for w in matrix.windows(profile) if w.micro == options.micro]
    rows = []
    with ProcessPoolExecutor(options.jobs) as pool:
        for job in as_completed([pool.submit(measure, w) for w in windows]):
            rows.append(job.result())
            print("verified", rows[-1]["window"], rows[-1]["decisions"], flush=True)
    folder = matrix.STUDY / "measurement/warnings"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ("micro.csv" if options.micro else "captures.csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["window"]))

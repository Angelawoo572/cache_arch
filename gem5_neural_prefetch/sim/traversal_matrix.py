#!/usr/bin/env python3
"""Read-only plan by default. See measurement/traversal/sweep.md for the matrix."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import itertools
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from configs.m9_config import parameters

SIM = Path(__file__).resolve().parent
STUDY = SIM.parent
RAW = STUDY / "raw"
# Keep the invalid pre-PCID pilot intact. No M9 pilot can be a control.
CONTROLS = RAW / "runs"
RUNS = RAW / "m9" / "pcid_v1" / "runs"
REGISTRY = json.loads((SIM / "workloads.json").read_text())
DISTANCES = (1, 2, 4, 8, 16, 32, 64, 128)
DEPTHS = (1, 2, 3)
WIDTHS = (1, 2, 4, 8, 16)
BUDGETS = (2, 1, 4, 8, 0)
GIB = 1 << 30


def arm(start, d=64, h=2, w=4, b=2):
    return f"m9_{start}_d{d}_h{h}_w{w}_b{b}"


def groups(profile):
    """Each group has its own conventional-only control at the same cap."""
    for b in BUDGETS if profile in ("sweep", "grid") else (2,):
        cases = [arm("all", b=b)]
        if b == 2 and profile != "smoke":
            cases.extend(arm(s) for s in ("step", "line", "fill", "return", "plus"))
            cases.append(arm("step", h=1))
        if profile in ("sweep", "grid"):
            # The one-link stepped baseline gets a distance and a budget curve.
            for d in DISTANCES if b == 2 or profile == "grid" else (64,):
                cases.append(arm("step", d=d, h=1, b=b))
            if profile == "grid":
                cases.extend(arm("all", d, h, w, b) for d, h, w in
                             itertools.product(DISTANCES, DEPTHS, WIDTHS))
            elif b == 2:
                cases.extend(arm("all", d=d) for d in DISTANCES)
                cases.extend(arm("all", h=h) for h in DEPTHS)
                cases.extend(arm("all", w=w) for w in WIDTHS)
            elif b in (1, 4):
                # Charge interaction costs at both a tight and a loose cap.
                cases.extend(arm("all", d, h, w, b) for d, h, w in
                             itertools.product((8, 64), (1, 3), (1, 8)))
        yield b, [arm("fast", b=b), *dict.fromkeys(cases)]


@dataclass(frozen=True)
class Window:
    name: str
    offset: int

    @property
    def key(self):
        return f"{self.name}__o{self.offset}"

    @property
    def micro(self):
        return self.name.startswith("micro_")

    @property
    def warmup(self):
        return 500_000 if self.micro else 5_000_000

    @property
    def measure(self):
        return 2_000_000 if self.micro else 20_000_000

    @property
    def checkpoint(self):
        return RAW / "checkpoints" / self.name / f"cpt_{self.offset}"

    @property
    def conventional(self):
        return ["nopf", "fast", "stride"] + ([] if self.micro else ["bop", "ampm"])


@dataclass(frozen=True)
class Job:
    win: Window
    name: str
    capture: bool = True

    @property
    def path(self):
        suffix = "" if self.capture else "__nocapture"
        return RUNS / f"{self.win.key}__{self.name}{suffix}"


def windows(profile, only=None):
    for name, spec in REGISTRY.items():
        if profile == "smoke":
            if name not in ("micro_csr", "micro_stride"):
                continue
        elif name == "micro_stride":
            continue
        for offset in spec["offsets"]:
            w = Window(name, offset)
            if only is None or only in (w.name, w.key):
                yield w


def jobs(profile, selected, budget=None):
    for w in selected:
        for b, names in groups(profile):
            if budget is not None and b != budget:
                continue
            for name in names:
                yield Job(w, name)
                # V2 on paired micro runs for the anchor and each ablation.
                if w.micro and b == 2 and name in dict(groups("anchor"))[2]:
                    yield Job(w, name, False)


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def check(job, path):
    """Never let an early process exit with a truncated ROI count as success."""
    out = path / "m5out"
    win = job.win
    meta = read(out / "run_info.json")
    require((meta["arm"], meta["warmup_instructions"], meta["measured_instructions"])
            == (job.name, win.warmup, win.measure), f"configuration mismatch at {path}")
    require(Path(meta["checkpoint"]).resolve() == win.checkpoint.resolve(),
            f"wrong checkpoint at {path}")
    require("Begin Simulation Statistics" in (out / "stats.txt").read_text(),
            f"no statistics at {path}")
    if job.capture:
        cap = path / "capture"
        counts = read(cap / "capture_counts.json")
        require(counts["instructions_before_window"] == win.warmup and
                counts["instructions_at_finish"] == win.warmup + win.measure and
                counts["finish_tick"] > counts["enable_tick"] and
                counts["committed_loads"] == counts["rows"]["load_time"] > 0,
                f"incomplete ROI at {path}")
        for s in ["load_time", "cache", "fill_content"]:
            require(s in counts["rows"] and (cap / f"{s}.u64le.gz").is_file()
                    and (cap / f"{s}.index.csv").is_file(), f"missing {s} at {path}")
    if not job.name.startswith("m9_"):
        return
    require(meta["prefetchers"]["m9"] == parameters(job.name) and meta["clock_period_ticks"] > 0,
            f"actual M9 parameters differ from arm name at {path}")
    summary = read(out / "m9.json")
    require(summary["roi_insts"] == win.measure, f"incomplete M9 window at {path}")
    require((out / "m9_relations.csv").stat().st_size > 0, f"missing relations at {path}")
    for s in ("s7", "s10"):
        if job.capture:
            require((out / f"{s}.u64le.gz").is_file() and
                    (out / f"{s}.index.csv").is_file() and summary[s + "_rows"] >= 0,
                    f"missing {s} at {path}")
        else:
            require(summary[s + "_rows"] == 0, f"capture active at {path}")


def digest(files):
    result = hashlib.sha256()
    for f in sorted(files):
        result.update(str(f.relative_to(STUDY.parent)).encode() + b"\0")
        with f.open("rb") as src:
            result.update(hashlib.file_digest(src, "sha256").digest())
    return result.hexdigest()


def identity(win, simulator):
    spec = REGISTRY[win.name]
    inputs = [STUDY.parent / spec["binary"]]
    if not win.micro:
        inputs.append(STUDY.parent / spec["args"].split()[1])
    inputs.extend(p for p in win.checkpoint.rglob("*") if p.is_file())
    require((win.checkpoint / "m5.cpt").is_file(), f"missing {win.checkpoint}")
    return dict(simulator=simulator, inputs=digest(inputs), window=win.key)


def pending(queue, identities):
    for job in queue:
        if os.path.lexists(job.path):
            check(job, job.path)
            require(read(job.path / "m9_provenance.json") == identities[job.win],
                    f"mismatched build or inputs, preserved {job.path}")
        else:
            yield job


def launch_one(args):
    # Reuse np_runs.launch, including nice 19, cwd and the 4 GiB RLIMIT_AS.
    # A process pool avoids using its preexec_fn in multithreaded workers.
    import np_runs
    job, provenance = args
    win = job.win
    spec = REGISTRY[win.name]
    stage = Path(tempfile.mkdtemp(prefix=job.path.name + ".", dir=RAW / "m9"))
    (stage / "m9_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    command = [
        np_runs.GEM5, f"--outdir={stage / 'm5out'}", SIM / "configs/run.py",
        "--binary", np_runs.CACHE / spec["binary"], "--args", spec["args"],
        "--checkpoint", win.checkpoint, "--arm", job.name, "--warmup", win.warmup,
        "--measure", win.measure, "--stdout", stage / "stdout.txt",
    ]
    if job.capture:
        command.extend(["--capture", stage / "capture", "--no-uops"])
    code, seconds = np_runs.launch(command, stage / "gem5.log", limit=True)
    require(code == 0, f"gem5 exited {code}, preserved {stage}")
    check(job, stage)
    require(not os.path.lexists(job.path), f"refusing to replace {job.path}")
    stage.rename(job.path)
    return f"{job.path.name} {seconds:.1f}s"


def resources(workers):
    # Sacramento runs Linux. Keep at least 8 GiB free for other users.
    fields = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(s.split()[1]) * 1024 for s in fields if s.startswith("MemAvailable:"))
    require(available >= (8 + workers * 4) * GIB, "insufficient available RAM, resume later")
    require(shutil.disk_usage(RAW).free >= (10 + workers * 2) * GIB,
            "low disk space, resume later")


def execute(queue, selected, parallel, limit):
    require(Path(os.environ["GEM5_STUDY"]).resolve() == STUDY and
            Path(os.environ["CACHE_ROOT"]).resolve() == STUDY.parent,
            "source sim/env.sh from the Sacramento checkout")
    binary = Path(os.environ["GEM5_BIN"]).resolve()
    sources = [SIM / "workloads.json", SIM / "np_runs.py"]
    for folder in ("configs", "np_ext"):
        sources.extend(f for f in (SIM / folder).glob("*") if f.is_file()
                       and (f.suffix in (".py", ".hh", ".cc") or f.name == "SConscript"))
    simulator = digest([binary, *sources])
    identities = {w: identity(w, simulator) for w in selected}
    todo = list(pending(queue, identities))[:limit]
    print(f"running {len(todo)} jobs", flush=True)
    # Refill a free slot even when another window is much slower.
    resources(parallel)
    remaining = iter(todo)
    with ProcessPoolExecutor(max_workers=parallel) as pool:
        active = set()
        while True:
            while len(active) < parallel:
                job = next(remaining, None)
                if job is None:
                    break
                resources(1)
                active.add(pool.submit(launch_one, (job, identities[job.win])))
            if not active:
                break
            completed, active = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                print(future.result(), flush=True)


def references(selected):
    RUNS.mkdir(parents=True, exist_ok=True)
    for w in selected:
        for name in w.conventional:
            j = Job(w, name)
            source = CONTROLS / j.path.name
            check(j, source)
            if not os.path.lexists(j.path):
                j.path.symlink_to(os.path.relpath(source, RUNS), target_is_directory=True)
            require(j.path.resolve() == source.resolve(), f"unexpected control at {j.path}")


def order_campaign(queue):
    """Test several kernels early, finish anchor before sensitivity runs."""
    anchor = dict(groups("anchor"))[2]
    def priority(j):
        if j.name in anchor:
            i = anchor.index(j.name)
            return (0 if i < 2 else 1, 0 if j.win.micro else 1, j.win.offset != 0,
                    j.win.name, i)
        return (2, 0 if j.win.micro else 1, j.win.offset != 0, j.win.name, 0)
    return sorted(queue, key=priority)


def verify_stream(out, stream, width, expected, frame_ticks=1, budget=0):
    """V5 on the additional NpStreams in m5out, including contiguous indices."""
    end = rows = 0
    issued = Counter()
    frame, used = -1, 0
    with (out / f"{stream}.index.csv").open(newline="") as index, \
            (out / f"{stream}.u64le.gz").open("rb") as data:
        for rec in csv.DictReader(index):
            count, size = int(rec["rows"]), int(rec["compressed_bytes"])
            require((int(rec["first_row"]), int(rec["byte_offset"])) == (rows, end)
                    and 0 < count <= 32768 and size > 0, f"bad {stream} index at {out}")
            block = data.read(size)
            raw = gzip.decompress(block)
            require(len(block) == size and len(raw) == count * width * 8,
                    f"bad {stream} block at {out}")
            if stream == "s7":
                # tick, code, request, trigger_seq, line, consumer_seq.
                # Only low 16 bits encode unit and stage, regardless of reason.
                for tick, unit, stage in struct.iter_unpack("<QBB38x", raw):
                    if stage != 4:
                        continue
                    issued[unit] += 1
                    now = tick // frame_ticks
                    if now != frame:
                        if now < frame:
                            raise ValueError(f"out-of-order issue frames at {out}")
                        frame, used = now, 0
                    used += 1
                    if budget and used > budget:
                        raise ValueError(f"V4 shared budget exceeded in frame {frame} at {out}")
            rows += count
            end += size
        require(not data.read(1) and rows == expected, f"bad {stream} totals at {out}")
    return issued


def reconcile_extra(out, summary):
    info = read(out / "run_info.json")
    issued = verify_stream(out, "s7", 6, summary["s7_rows"],
                           16 * info["clock_period_ticks"], info["prefetchers"]["m9"]["budget"])
    counters = Counter({1: summary["issued_stride"], 2: summary["issued_spp"],
                        16: summary["issued_btu"]})
    require(issued == counters, f"V4 S7 issue discrepancy at {out}: {issued} vs {counters}")
    verify_stream(out, "s10", 2, summary["s10_rows"])
    require(summary["s10_rows"] == summary["pressure_samples"],
            f"V4 S10 sample discrepancy at {out}")


def analysis(script, *args):
    command = ["nice", "-n", "19", sys.executable, str(STUDY / "analysis" / script)]
    subprocess.run(command + [str(a) for a in args], cwd=STUDY, check=True)


def validate(queue, selected):
    """V1, V2, V4 and V5. Recheck old references read-only."""
    build = set()
    for w in selected:
        items = [j for j in queue if j.win == w]
        paths = [Job(w, n).path for n in w.conventional]
        inputs, hashes = set(), set()
        for j in items:
            check(j, j.path)
            manifest = read(j.path / "m9_provenance.json")
            build.add(manifest["simulator"])
            inputs.add(manifest["inputs"])
            require(manifest["window"] == w.key and len(inputs) == len(build) == 1,
                    f"mixed provenance at {j.path}")
            if j.capture:
                paths.append(j.path)
        resources(2)
        for path in paths:
            counts = read(path / "capture/capture_counts.json")
            if "v1_address_hash" in counts:
                hashes.add(counts["v1_address_hash"])
        require(len(hashes) == 1, f"V1 PC and VA hash mismatch for {w.key}")
        analysis("np_validate.py", "same", *paths)
        for j in items:
            print(j.path.name, flush=True)
            out = j.path / "m5out"
            summary = read(out / "m9.json")
            if not j.capture:
                other = Job(w, j.name).path
                analysis("np_validate.py", "intrusion", other, j.path)
                paired = read(other / "m5out/m9.json")
                for d in (summary, paired):
                    d.pop("s7_rows")
                    d.pop("s10_rows")
                require(summary == paired, f"V2 M9 counters differ at {j.path}")
                continue
            resources(2)
            analysis("np_validate.py", "reconcile", j.path)
            analysis("np_validate.py", "storage", j.path)
            reconcile_extra(out, summary)
            print("V4 and V5 S7 and S10 PASS", flush=True)


def score(queue, selected, output):
    output.mkdir(parents=True, exist_ok=False)
    for w in selected:
        for b in BUDGETS:
            names = [j.name for j in queue if j.win == w and j.capture and j.name.endswith(f"_b{b}")]
            if not names:
                continue
            resources(3)
            analysis("traversal_score.py", "--fast", names[0],
                     "--arms", ",".join([*w.conventional[1:], *names[1:]]),
                     "--only", w.key, "--runs", RUNS,
                     "--out", output / f"{w.key}__b{b}")

    # Keep raw per-window tables and combine like columns without averaging
    # percentages or mixing denominators across workloads and budgets.
    for filename in ("windows.csv", "mechanisms.csv", "relations.csv", "sites.csv"):
        files = sorted(output.glob("*/" + filename))
        if not files:
            continue
        columns = {}
        for src in files:
            with src.open(newline="") as f:
                columns.update(dict.fromkeys(csv.DictReader(f).fieldnames))
        with (output / filename).open("x", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=list(columns))
            writer.writeheader()
            for src in files:
                with src.open(newline="") as f:
                    writer.writerows(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", nargs="?", choices=("plan", "run", "validate", "score"), default="plan")
    p.add_argument("--profile", choices=("smoke", "anchor", "sweep", "grid"), default="smoke")
    p.add_argument("--only", help="one exact workload or workload__oOFFSET")
    p.add_argument("--budget", type=int, choices=BUDGETS)
    p.add_argument("-j", "--jobs", type=int, default=4, choices=range(1, 15))
    p.add_argument("--limit", type=int, help="at most this many pending simulations per invocation")
    p.add_argument("--list", action="store_true", help="also print each run directory")
    p.add_argument("--report", help="fresh subdirectory name inside measurement/traversal, required for score")
    args = p.parse_args()
    selected = list(windows(args.profile, args.only))
    queue = list(jobs(args.profile, selected, args.budget))
    if not queue or (args.limit is not None and (args.limit < 1 or args.action != "run")):
        p.error("empty selection or invalid run limit")
    if args.action == "score" and not (args.report and args.report.replace("-", "").replace("_", "").isalnum()):
        p.error("give --report a fresh name with letters, digits, hyphens or underscores")
    captures = sum(j.capture for j in queue)
    minutes = sum(0.1 if j.win.micro else 1 for j in queue)
    print(f"{len(selected)} windows, {captures} captures, {len(queue)-captures} V2 repeats, "
          f"{sum(os.path.lexists(j.path) for j in queue)} paths already present (unchecked)")
    parallel = min(args.jobs, len(queue))
    print(f"Full selection at Stage 1 rates, {minutes*10/60:.1f}–{minutes*25/60:.1f} CPU h, "
          f"{minutes*10/60/parallel:.2f}–{minutes*25/60/parallel:.2f} h ideal at -j{args.jobs}. "
          f"Planning allowance {2*captures} GiB at 2 GiB/capture. M9 overhead unknown.")
    if args.list:
        for j in queue:
            print(j.path.name)
    if args.action == "plan":
        return
    state = RAW / "m9"
    state.mkdir(exist_ok=True)
    with (state / "matrix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        references(selected)
        if args.action == "run":
            execute(order_campaign(queue), selected, args.jobs, args.limit)
        else:
            validate(queue, selected)
            if args.action == "score":
                score(queue, selected, STUDY / "measurement/traversal" / args.report)


if __name__ == "__main__":
    main()

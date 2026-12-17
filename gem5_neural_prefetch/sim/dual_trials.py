"""Test calibrated neural forecasts against the same early producer policy."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import geometric_mean

from dual_data import EARLY, LATER, LEADS, OUT, RAW, SEEDS
from dual_fit import FAMILY, IMAGES, cost
from group_trials import BASE, PREVIOUS, STUDY, load, policy, read, request, run, write
from group_trials import OUT as GROUPS
from list_trials import freeze

PHASES = ("early", "probe", "later")


def variants(stage="early"):
    decoders = json.loads((OUT / "policy.json").read_text())
    # Pick the attention control for two reads on the early validation
    # evidence. The simple scorer stays in the primary comparison too.
    screen = read(OUT / "screen.csv")
    top = next(r["family"] for r in screen if int(r["heads"]) > 0)
    matrix = {
        "control": {},
        "exposed_gate": {"gate": True},
        **{f: {"decoder": r} for f, r in decoders.items()},
        "split": {"decoder": decoders[top], "split": True},
        "joint": {"decoder": decoders[top], "gate": True},
    }
    if stage == "later":
        matrix["constant"] = json.loads((OUT / "constant.json").read_text())
    if stage in ("probe", "later"):
        reference = load("advance.json")
        lead = reference["arms"][reference["overall"]]["scaled"]
        assert lead in LEADS
        tests = {
            "charged": {"decoder": decoders["two"], "lead": lead},
            "uniform": {"decoder": decoders["two"], "mean": True},
        }
        if stage == "probe":
            return tests
        # Borrow only the lead with the highest early geometric mean IPC.
        # Keep the current spacing, two-head timing and reuse, as in charged.
        short = reference["arms"][reference["geometric"]]["scaled"]
        assert short in LEADS
        tests["short"] = {"decoder": decoders["two"], "lead": short}
        prices = json.loads((OUT / "root_prices.json").read_text())
        for point in ("elbow", "broad"):
            tests["root_" + point] = {"price": prices[point]}
        matrix.update(tests)
    return matrix


def build(stage, w, s, arm, spec):
    # Inherit the full descriptor including the root threshold, prefetch
    # degree and issue spacing. Only the head under study may change.
    early = stage != "later"
    folder = policy("profile" if early else "head", "fixed", s, w)
    tokens = (folder / "fixed.txt").read_text().split()
    assert tokens[-1] == "return1"
    dest = RAW / "configs" / str(s) / w
    dest.mkdir(exist_ok=True, parents=True)
    if "price" in spec:
        (chosen,) = [
            t
            for t in read(OUT / "root_screen.csv")
            if int(t["seed"]) == s and float(t["price"]) == spec["price"]
        ]
        root = (STUDY / tokens[3]).read_text().splitlines()
        params = root[1].split()
        assert int(chosen["cut"]) <= int(params[5])
        params[5] = chosen["cut"]
        root[1] = " ".join(params)
        image = dest / (arm + "_gate.txt")
        image.write_text("\n".join(root) + "\n")
        tokens[3] = str(image.relative_to(STUDY))
    if spec.get("gate"):
        (line,) = [r for r in read(OUT / "gate/selected.csv") if int(r["seed"]) == s]
        path = OUT / "gate" / f"local_{s}.txt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == line["sha256"]
        i = tokens.index("route1")
        tokens[i + 5 : i + 7] = [str(path.relative_to(STUDY)), line["cut"]]
    if r := spec.get("decoder"):
        path = IMAGES / f"{r['family']}_{s}.txt"
        (stamp,) = [
            v
            for v in read(OUT / "early_images.csv")
            if v["family"] == r["family"] and int(v["seed"]) == s
        ]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == stamp["sha256"]
        if spec.get("mean"):
            path = IMAGES / f"mean_{s}.txt"
            stamps = {t["sha256"] for t in read(OUT / "uniform.csv") if int(t["seed"]) == s}
            assert stamps == {hashlib.sha256(path.read_bytes()).hexdigest()}
        tokens += [
            "dual1",
            str(path.relative_to(STUDY)),
            "split" if spec.get("split") else r["mode"],
            str(int(r["pairs_only"])),
            # Hold the computed scores, reservations and reuse path fixed.
            # In the constant control every index names the same lead.
            *map(str, [spec["lead"]] * len(LEADS) if "lead" in spec else LEADS),
        ]
        for n in (1, 2):
            c = cost(r["heads"], r["width"], n)
            tokens += [str(c[k]) for k in ("macs", "ii", "latency")]
    (dest / (arm + ".txt")).write_text(" ".join(tokens) + "\n")
    job = request(w, arm, BASE["warmup"], BASE["measure"], dest)
    job["args"] += ["--ml-dest", "L2"]
    job["outcomes"] = "head_wait_and_private"
    job["rob_and_fills"] = True
    if stage != "early" and (GROUPS / "compression.csv").is_file():
        job["log_codec"] = "zstd"
    return job


def matrix(stage, options):
    for s in SEEDS[:1] if stage != "later" else SEEDS:
        for w in EARLY if stage != "later" else LATER:
            for arm, r in options.items():
                if arm != "control" or s == SEEDS[0]:
                    yield s, build(stage, w, s, arm, r)


def check(stage, rows):
    if stage == "probe":
        return
    early = stage == "early"
    parent = load("advance.json")["overall"]
    previous = {
        r["window"]: r
        for r in read(PREVIOUS / ("advance_early.csv" if early else "advance.csv"))
        if r["arm"] == parent and int(r["seed"]) == SEEDS[0]
    }
    controls = [r for r in rows if r["arm"] == "control"]
    assert len(controls) == len(previous)
    for r in controls:
        prev = previous[r["window"]]
        for k in ("online_ticks", "dram_bytes", "issued_btu", "used_btu", "load_wait_ticks"):
            assert int(r[k]) == int(prev[k]), (r["window"], k)
    if not early:
        return
    ranked = []
    for a in variants():
        pair = [(r, previous[r["window"]]) for r in rows if r["arm"] == a]
        ratios = [float(x["ipc"]) / float(y["ipc"]) for x, y in pair]
        traffic = [float(x["dram_bytes_per_ki"]) / float(y["dram_bytes_per_ki"]) for x, y in pair]
        ranked.append(
            {
                "arm": a,
                "windows": len(pair),
                "wins": sum(x > 1 for x in ratios),
                "ipc": 100 * (geometric_mean(ratios) - 1),
                "worst": 100 * (min(ratios) - 1),
                "dram": 100 * (geometric_mean(traffic) - 1),
            }
        )
    ranked.sort(key=lambda r: (-r["ipc"], -r["worst"], r["dram"]))
    write(OUT / "early_rank.csv", ranked)
    freeze(OUT / "choice.json", {"winner": ranked[0]["arm"], "variants": variants()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=PHASES)
    cli.add_argument("--jobs", type=int, default=6)
    cli.add_argument("--summary-only", action="store_true")
    opt = cli.parse_args()
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    p = opt.phase
    options = variants("probe") if p == "probe" else variants()
    if p == "later":
        assert json.loads((OUT / "choice.json").read_text())["variants"] == options
        options = variants(p)
    assert p == "probe" or set(FAMILY) <= options.keys()
    jobs = list(matrix(p, options))
    print(p, len(jobs), flush=True)
    rows = []
    with ThreadPoolExecutor(opt.jobs) as pool:
        futures = {pool.submit(run, j, "dual_" + p, opt.summary_only): s for s, j in jobs}
        for f in as_completed(futures):
            row = f.result()
            row.update(seed=futures[f], placement="L2")
            rows.append(row)
            print(
                len(rows),
                len(jobs),
                row["seed"],
                row["window"],
                row["arm"],
                round(row["ipc"], 6),
                flush=True,
            )
    rows.sort(key=lambda r: (r["arm"], r["seed"], r["window"]))
    write(OUT / (p + ".csv"), rows)
    check(p, rows)


if __name__ == "__main__":
    main()

"""Dev-only screening, replicated selection and locked joint comparisons."""

import argparse
import csv
import io
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from statistics import mean, stdev

from plan_io import (
    EARLY,
    FROZEN,
    RAW,
    ROOT,
    SEEDS,
    STEPS,
    compile_source,
    read,
    write,
)
from rebook import args as parameters


@lru_cache(None)
def weights(name, seed, omit):
    def keep(r):
        return int(r["seed"]) == int(seed) and (not omit or r.get("omitted", r.get("omit")) == omit)

    return next(r for r in read(name) if keep(r))


def task(
    w,
    name,
    seed,
    a="selected",
    b="joint",
    c="selected",
    d="learned",
    bypass=0,
    ways=4,
    fanout=1,
    slow=1,
    srv=100,
    delay=0,
    du=0,
    dr=0,
    holdout=False,
    free=False,
    force=False,
    fixed=0,
    limit=0,
):
    omit = w.split("_")[1] if holdout else ""

    def row(module, style):
        key = style
        if omit:
            key = "omit" if style == "selected" else style + "_omit"
        return weights(module + "/" + key, seed, omit)

    def blob(x, cut, mac=None):
        if x is None:
            return ["-", 0, 0, 0, 0]
        return [x["file"], cut, x["latency"], x["ii"], x["macs"] if mac is None else mac]

    aa = row("a", a if a not in ("rule", "off", "old") else "selected")
    shape = [aa[k] for k in ("bins", "width", "step", "depth", "decay")]
    an = blob(aa, aa["cut"], int(aa["read_mac"]) + int(aa["update_mac"]))
    if a == "off":
        an = blob(None, 0)
    if a in ("rule", "old"):
        an = ["rule", 0, 1, 0, 0]
        if a == "old":
            ref = json.loads((ROOT / "measurement/feedback/policy.json").read_text())
            shape = [ref["spec"][k] for k in ("bins", "width", "step", "depth", "decay")]
            an[1] = ref["rule_cut"]
    if b == "off":
        tag = "-"
    elif b in ("counter", "memory", "matched", "minimum"):
        tag = b
    elif b == "independent":
        tag = str(seed)
    else:
        tag = f"{'blind' if omit else b}_{seed}"
    mode = int(d == "learned" and b != "off")
    if mode:
        adv = row("advance", "selected")
        bn = blob(adv, -2147483647 if force else adv["cut"])
    else:
        bn = blob(None, 0)
    k = STEPS.index(int(d)) if d != "learned" else 0
    if c == "off":
        cn = blob(None, 0)
        risk = 0
    else:
        state = row("c", c)
        cn = blob(state, -512 if du == "off" else int(state["utility"]) + du)
        risk = -512 if dr == "off" else int(state["risk"]) + dr
    if free:
        for arr in (an, bn, cn):
            arr[2:] = [0, 0, 0]
    return [
        name,
        seed,
        tag,
        *an,
        *bn,
        *cn,
        *shape,
        FROZEN["state"]["slots"],
        FROZEN["horizon"],
        mode,
        k,
        int(c != "off"),
        risk,
        bypass,
        ways,
        fanout,
        slow,
        srv,
        delay,
        fixed,
        limit,
    ]


def execute(label, cases, wins, seeds, workers, dev, audit=False, stored=False, peak=False,make_task=task,binary=None):
    def batch(args):
        w, ss = args
        tasks = [make_task(w, name, s, **spec) for s in ss for name, spec in cases.items()]
        tasks.sort(key=lambda t: t[2])
        g = json.loads((ROOT / "sim/workloads.json").read_text())[w.split("__")[0]]["args"].split()
        cmd = [
            RAW / (binary or ("plan_peak" if peak else "plan_audit" if audit else "plan_replay")),
            *parameters(w, dev),
            ROOT.parent / g[g.index("-f") + 1],
            FROZEN["state"]["delay"],
            FROZEN["horizon"],
        ]
        if stored:
            cmd = cmd[:-3]
        text = "".join(" ".join(map(str, t)) + "\n" for t in tasks)
        res = subprocess.run(
            list(map(str, cmd)), input=text, capture_output=True, text=True, check=False
        )
        if res.returncode:
            raise RuntimeError((w, res.returncode, res.stderr[-1200:]))
        rows = [dict(window=w, **r) for r in csv.DictReader(io.StringIO(res.stdout))]
        if peak:
            for record, stats in zip(rows, res.stderr.splitlines(), strict=True):
                key, seed, staged = stats.split(",")
                assert key == record["variant"] and seed == record["seed"]
                record["staged"] = staged
        assert len(rows) == len(tasks)
        for r in rows:
            assert int(r["net"]) == int(r["hit"]) - int(r["baseline"])
        print(label, w, ss, len(tasks), flush=True)
        return rows

    chunks = [seeds] if len(seeds) == 1 else [seeds[:2], seeds[2:]]
    with ThreadPoolExecutor(workers) as pool:
        rows = [
            r for result in pool.map(batch, [(w, s) for s in chunks for w in wins]) for r in result
        ]
    write(label, rows)
    return summarize(label, rows)


def summarize(label, rows):
    nums = list(rows[0])[4:]
    out = []
    for scope in ("all", "no_pr"):
        groups = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if scope == "all" or not r["window"].startswith("gap_pr_"):
                groups[r["variant"]][r["seed"]].append(r)
        for key, ss in sorted(groups.items()):
            totals = [
                {
                    k: (max if k in ("peak_returns", "q_peak", "mac_peak", "staged") else sum)(
                        int(r[k]) for r in rr
                    )
                    for k in nums
                }
                for rr in ss.values()
            ]
            vv = {k: mean(t[k] for t in totals) for k in nums}
            sd = stdev(t["net"] for t in totals) if len(totals) > 1 else 0
            out.append(
                dict(
                    variant=key,
                    scope=scope,
                    seeds=len(totals),
                    sd=sd,
                    lines=vv["roots"] + vv["children"] + vv["a_lines"],
                    **vv,
                )
            )
    write(label + "_summary", out)
    for r in sorted(out, key=lambda r: -r["net"]):
        if r["scope"] == "all":
            print(r["variant"], r["net"], r["lost"], r["lines"], flush=True)
    return [r for r in out if r["scope"] == "all"]


def base():
    return {"a": "selected", "b": "joint", "c": "selected", "d": "learned"}


def broad():
    cases = {
        "all": base(),
        "pf": {"a": "off", "b": "off", "c": "off"},
        "no_gate": {"c": "off"},
        "no_A": {"a": "off"},
        "no_B": {"b": "off"},
        "root_only": {"bypass": 5},
        "child_only": {"bypass": 3},
        "no_A_gate": {"bypass": 1},
        "no_root_gate": {"bypass": 2},
        "no_child_gate": {"bypass": 4},
        "risk_only": {"du": "off"},
        "utility_only": {"dr": "off"},
        "loose": {"du": -8},
        "tight": {"du": 8},
        "force": {"force": True},
    }
    cases.update({f"d_{step}": {"d": step} for step in STEPS})
    cases.update({f"A_{k}": {"a": k} for k in ("residual", "compact", "scalar", "rule", "old")})
    cases.update({f"C_{k}": {"c": k} for k in ("compact", "small")})
    cases.update({f"B_{k}": {"b": k} for k in ("matched", "counter")})
    return cases


def smoke():
    a = execute(
        "smoke",
        {
            "pf": {"a": "off", "b": "off", "c": "off"},
            "count": {"a": "rule", "b": "counter", "d": 8},
            "direct": {"b": "counter", "d": 8},
        },
        [EARLY[1]],
        SEEDS[:1],
        1,
        True,
    )
    assert len(a) == 3


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["smoke", "pilot"])
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--build", action="store_true")
    p.add_argument("--stored", action="store_true")
    args = p.parse_args()
    if args.build:
        compile_source("plan_replay")
    if args.stage == "smoke":
        smoke()
    if args.stage == "pilot":
        execute("pilot", broad(), EARLY, SEEDS[:1], args.jobs, True, stored=args.stored)

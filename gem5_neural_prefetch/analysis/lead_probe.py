"""Measure query lookahead without changing gate inference cost or B."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import geometric_mean, mean, stdev
from itertools import product
import argparse

from query_runs import (ROOT, TRAIN, SEEDS, OUT as QUERY, read, setup, publish,
                        online, previous, length)

OUT = ROOT / "measurement/brain/lead_probe"
RAW = ROOT / "raw/brain/lead_probe"
BRANCH = ("key_new4", "key_new2", "radix4", "radix_base")
LEADS = (0, 1, 2, 4, 8, 16, 32, 64)
QSTATS = ("eligible gate_macs full keys keys_returned skip nodes shortcut terminal busy "
          "field_macs scored lead_0 lead_1 lead_2 lead_4 lead_8 lead_16 lead_32 lead_64").split()


def lead_job(name, seed, lead, early):
    arm = lead if isinstance(lead, str) else ("neural" if lead < 0 else f"lead{lead}")
    window = f"micro_{name}__o0"
    warm, measure = length(window)
    if early:
        measure //= 2
    folder = RAW / "plans" / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    plan = (QUERY / "plans" / str(seed) / "q_joint.txt").read_text().split()
    assert plan[0] == "queryA" and plan[-1] == "-1"
    if isinstance(lead, str):
        assert lead in ("wide2", "wide4", "wide8")
        plan[2] = str((OUT/"models"/str(seed)/f"w{lead[4:]}.txt").relative_to(ROOT))
        plan[-1] = "-2"
    else:
        plan[-1] = str(lead)
    config = previous(seed).read_text().rstrip() + "\n" + " ".join(plan) + "\n"
    image = folder / (arm + ".txt")
    publish(image, config)
    job = online.request(window, arm, warm, measure, folder)
    job["args"] += ["--ml-dest", "L2"]
    job.update(outcomes="head_wait_and_private", rob_and_fills=True, log_codec="zstd", hold="observe")
    for path in (image, ROOT / plan[1], ROOT / plan[2]):
        assert job["sha256"][str(path)] == online.digest(path)
    return job, arm, online.digest(image)


def run(name, seed, lead, early, summary=False):
    job, arm, sha = lead_job(name, seed, lead, early)
    row = online.run(job, "lead_probe_train" if early else "lead_probe_test", summary)
    row.update(name=name, seed=seed, arm=arm, model_sha256=sha, lead=lead)
    return row


def record(row):
    result = {k: row[k] for k in ("name seed arm lead run model_sha256 cycles ipc roi_insts "
              "load_commits dram_bytes_per_ki rob_pending controller_avg_read_queue xlat_misses "
              "l1d_mshr_blocked_cycles_per_ki l2_mshr_blocked_cycles_per_ki "
              "l3_mshr_blocked_cycles_per_ki issue_full jobs_full").split()}
    for k in QSTATS:
        result[k] = row.get("learned_query_" + k, 0)
    for k in ("macs", "mac_wait", "mac_drops"):
        result[k] = row.get("learned_" + k, 0)
    for metric in ("issued", "used", "late"):
        result[metric] = sum(row[metric + "_" + p] for p in ("stride", "spp", "btu"))
    return result


def execute(tasks, jobs):
    data = {}
    with ThreadPoolExecutor(jobs) as pool:
        futures = {pool.submit(run, *t): t for t in tasks}
        for i, f in enumerate(as_completed(futures), 1):
            name, seed, lead, early = futures[f]
            row = f.result()
            print(i, "/", len(tasks), name, seed, lead, row["cycles"], flush=True)
            data[name, seed, lead] = row
    return data


def screen(jobs):
    arms = (-1, *LEADS)
    tasks = [(n, s, k, True) for s, n, k in product(SEEDS, TRAIN, arms)]
    runs = execute(tasks, jobs)
    data = {k: record(v) for k, v in runs.items()}
    for n, s in product(TRAIN, SEEDS):
        for key in ("load_commits", "roi_insts"):
            assert len({data[n, s, k][key] for k in arms}) == 1
    rows = []
    for k in arms:
        batch = [data[n, s, k] for s, n in product(SEEDS, TRAIN)]
        fit = [geometric_mean(data[n, s, -1]["cycles"] / data[n, s, k]["cycles"]
                              for n in TRAIN) for s in SEEDS]
        r = dict(lead=k, ipc_vs_neural_pct=100 * (geometric_mean(fit) - 1),
                 sd_pp=100 * stdev(fit))
        for n in TRAIN:
            g = geometric_mean(data[n, s, -1]["cycles"] / data[n, s, k]["cycles"] for s in SEEDS)
            r[n + "_pct"] = 100 * (g - 1)
        for key in ("cycles", "full", "keys", "busy", "issued", "used", "late", "macs", "mac_wait",
                    "rob_pending", "dram_bytes_per_ki"):
            r[key] = mean(d[key] for d in batch)
        rows.append(r)
    winner = max((r for r in rows if r["lead"] >= 0),
                 key=lambda r: (r["ipc_vs_neural_pct"], -r["lead"]))
    for r in rows:
        r["best_fixed"] = int(r == winner)
    online.write(OUT / "screen_live.csv", [data[k] for k in sorted(data)])
    online.write(OUT / "screen.csv", rows)
    print("Highest early fixed lead", winner, flush=True)


def transfer(jobs):
    best, = [int(r["lead"]) for r in read(OUT / "screen.csv") if int(r["best_fixed"])]
    keys = sorted(set((-1, best, 16)))
    runs = execute([(n, s, k, False) for k, s, n in product(keys, SEEDS, BRANCH)], jobs)
    online.write(OUT / "test.csv", [record(runs[k]) for k in sorted(runs)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["screen", "transfer"])
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    {"screen": screen, "transfer": transfer}[args.mode](args.jobs)

"""Collect a later shadow stream for the offline joint Indicator comparison."""

import os

from route_audit import sample
from route_trials import BASE, OUT, SEEDS, choices, model, request, run, windows, write


def main():
    os.environ["NP_LOG_OUTCOMES"] = "1"
    seed = SEEDS[0]
    rows = []
    audits = []
    for w in windows():
        config = model(seed, w, "probe", choices("probe")["probe"])
        job = request(w, "probe", BASE["warmup"], BASE["measure"], config)
        job["args"] += ["--ml-dest", "L2"]
        job["outcomes"] = "head_wait_and_private"
        r = run(job, "routing_joint_probe")
        r.update(seed=seed, placement="L2")
        rows.append(r)
        audits.append(sample(r))
        print(w, len(rows), len(windows()), flush=True)
    write(OUT / "joint_probe.csv", rows)
    write(OUT / "joint_probe_audit.csv", audits)


if __name__ == "__main__":
    main()

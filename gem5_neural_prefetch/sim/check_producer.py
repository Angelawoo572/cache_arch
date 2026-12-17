"""Smoke-test each live descriptor before the long paired trials."""

import os

from producer_results import check_counters
from producer_trials import ARMS, EARLY, SEEDS, build, run


def main():
    os.environ.update(NP_LOG_ROB="1", NP_LOG_OUTCOMES="1")
    for arm in ARMS:
        job = build("early", arm, SEEDS[0], EARLY[0])
        for k, n in [("warmup", 25000), ("measure", 100000)]:
            job[k] = n
            job["args"][job["args"].index("--" + k) + 1] = str(n)
        row = run(job, "producer_check")
        check_counters(row)
        print(
            arm,
            row["online_ticks"],
            row.get("learned_macs", 0),
            row.get("learned_mac_indicator", 0),
            flush=True,
        )


if __name__ == "__main__":
    main()

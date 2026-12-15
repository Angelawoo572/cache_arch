"""Confirm the locked profile under quantization-aware training (same starting seeds)."""

import argparse
import json

from address_data import SEEDS
from stream_a_controls import summarize, trials
from stream_a_data import OUT, WORK, read, save
from stream_a_fit import model, run
from stream_a_select import config, export, replay


def confirm(jobs):
    ref = json.loads((WORK / "direct.json").read_text())[0]
    method = read("selected")[0]["method"]
    tasks = [(model(ref), seed, ref["lr"], [ref["epoch"]], None, "direct", True) for seed in SEEDS]
    rows = run(tasks, jobs, "qat")
    settings = []
    for r in rows:
        path = export(r, OUT / "models" / f"qat_{r['seed']}.txt")
        settings.append(config(r, path, method))
    save("qat", settings)
    results = replay(trials({"qat": settings}, include_controls=False), "qat_later", jobs, False)
    summarize(results, "qat_later")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    confirm(p.parse_args().jobs)

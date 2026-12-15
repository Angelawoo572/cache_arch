"""Paired ablations after freezing the deployment choice. No model reselection."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from address_data import CFG
from bitmap_a_data import WORK, read, save
from bitmap_a_fit import INPUTS, export, screen
from bitmap_a_select import replay, summary


def refit(task):
    locked, tag, inputs, lr, label = task
    INPUTS.update(no_reward=(1, 2), no_step=(0, 2), no_service=(0, 1))
    rows = screen(
        (
            int(locked["width"]),
            int(locked["kernel"]),
            inputs,
            label,
            int(locked["seed"]),
            "full",
            [int(locked["epoch"])],
            lr,
        )
    )
    (r,) = [
        x
        for x in rows
        if x["degree"] == int(locked["degree"]) and x["budget"] == float(locked["budget"])
    ]
    # Keep deployment timing even if one input is absent.
    r["ii"] = int(locked["ii"])
    r["latency"] = int(locked["latency"])
    path = WORK / (tag + "_" + locked["seed"] + ".txt")
    export(r, path)
    return {**r, "tag": tag, "model": path}


def run(jobs):
    tasks = []
    for r in read("selected"):
        assert r["inputs"] == "full"
        lr = float(r["lr"])
        for key in ("no_reward", "no_step", "no_service", "mass"):
            tasks.append((r, key, key, lr, r["label"]))
        tasks.append(
            (r, "other_label", r["inputs"], lr, "timely" if r["label"] == "onset" else "onset")
        )
        for rate in CFG["lr"]:
            if rate != lr:
                tasks.append((r, "lr" + str(rate), r["inputs"], rate, r["label"]))
    with ProcessPoolExecutor(jobs) as pool:
        variants = list(pool.map(refit, tasks))
    save("sensitivity", variants)
    late = replay(variants, False, jobs)
    save("sensitivity_windows", late)
    save("sensitivity_summary", list(summary(late)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    run(ap.parse_args().jobs)

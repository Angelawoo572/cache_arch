"""An after-the-fact constant-output control with the original timing costs."""

import json

import numpy as np
from dual_data import LEADS, OUT
from dual_fit import evaluate, samples
from list_trials import freeze
from route_trials import write


def main():
    spec = json.loads((OUT / "policy.json").read_text())["shared"]
    data = samples(1)
    rows = []
    for j, step in enumerate(LEADS):
        logits = np.zeros(data["fast"].shape, "i4")
        logits[:, :, j] = 1
        rows.append(dict(lead=int(step), **evaluate(data, logits, spec)))
    rows.sort(key=lambda r: (-r["fast_cycles"], -r["fast_targets"], r["lead"]))
    write(OUT / "constant_screen.csv", rows)
    freeze(OUT / "constant.json", {"lead": rows[0]["lead"], "decoder": spec})


if __name__ == "__main__":
    main()

"""Check every selected later integer output against the exported weights in Python."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from address_data import LATER, SEEDS
from distance_select import records
from rebook import OUT, WORK, write


def compare(spec, meta, window):
    b = int(spec["spec"]["bins"])
    for seed in SEEDS:
        p = WORK / window / f"run_{seed}.bin"
        model = json.loads((OUT / "models" / f"feedback_{seed}.json").read_text())
        raw = p.read_bytes()
        trace = np.frombuffer(raw, "i1").reshape(-1, b + 5)
        assert len(trace) == int(meta["admitted_c"])
        for start in range(0, len(trace), 16384):
            part = trace[start : start + 16384]
            z = part[:, : b + 3].astype("i")
            for i, layer in enumerate(model):
                value = z @ np.array(layer["w"], "i") + np.array(layer["b"], "i")
                z = np.rint(value * 32.0 / layer["scale"]).astype("i")
                if i == 0:
                    z = z.clip(0, 127)
            margin = z[:, :-1].max(1) - z[:, -1]
            actual = np.where(margin >= spec["cut"][str(seed)], z[:, :-1].argmax(1), b)
            assert np.array_equal(actual, part[:, -2])
            d = part[:, -1]
            lo = 1 + actual * int(spec["spec"]["step"])
            assert (
                (d == 0) | ((actual < b) & (d >= lo) & (d < lo + int(spec["spec"]["width"])))
            ).all()
        yield {
            "window": window,
            "seed": seed,
            "verified": len(trace),
            "proposals": int((trace[:, -1] != 0).sum()),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }


def main():
    policy = json.loads((OUT / "policy.json").read_text())
    meta = {r["window"]: r for r in records("third_audit")}
    assert all(int(v["mismatches"]) == 0 for v in meta.values())

    def run(w):
        return list(compare(policy, meta[w], w))

    with ThreadPoolExecutor(6) as pool:
        rows = [r for batch in pool.map(run, LATER) for r in batch]
    expected = {
        (r["window"], int(r["seed"])): int(r["proposals"])
        for r in records("later")
        if r["model"] == "mlp" and r["retry"] == "0" and r["service"] == "-1"
    }
    assert all(expected[r["window"], r["seed"]] == r["proposals"] for r in rows)
    write("verification", rows)
    print(sum(int(r["verified"]) for r in rows), "predictions verified")


if __name__ == "__main__":
    main()

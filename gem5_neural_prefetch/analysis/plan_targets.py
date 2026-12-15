"""Root range targets on the logging relation stream, before issuer contention."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from plan_io import EARLY, FROZEN, LATER, OFFER, RAW, REPLY, STEPS, read, write
from rebook import args


def windows(w, at):
    _, _, _, last, *_, lo, hi, _ = args(w, w in EARLY)
    h = FROZEN["horizon"]
    if w in EARLY:
        return at + h < lo, (at >= lo) & (at < hi)
    return at < 0, at + h < last


def records(w, tag="counter"):
    def binary(name, dtype):
        p = RAW / w / f"{name}_{tag}.bin"
        return np.memmap(p, dtype, mode="r") if p.stat().st_size else np.zeros(0, dtype)

    e = binary("offers", OFFER)
    y = binary("labels", REPLY).reshape(-1, len(STEPS))
    # The policy that logs the training data has fixed latency. Sweep the
    # inference costs, queues and timing with the actual learned models later.
    ready = e["at"] + e["x"][:, 21].astype("u4") + 2 + 6 + 1 + 4 + 8 + 4
    due = ready[:, None] + e["service"][:, None] * (np.arange(len(STEPS)) > 0)
    return e, y, (y["due"] >= due) & (y["id"] != 0xFFFFFFFF)


def scan(w):
    e, y, good = records(w)
    train, _ = windows(w, e["at"])
    return [
        {"window": w, "step": s, "unique": len(np.unique(y["id"][train & good[:, i], i]))}
        for i, s in enumerate(STEPS)
    ]


def teacher():
    with ThreadPoolExecutor(6) as pool:
        rows = [r for block in pool.map(scan, EARLY) for r in block]
        write("logging_prefix", rows)
        k = max(
            range(len(STEPS)), key=lambda j: sum(r["unique"] for r in rows if r["step"] == STEPS[j])
        )
        counts = {r["window"]: int(r["gaps"]) for r in read("images_counter")}

        def mark(w):
            _, y, good = records(w)
            mask = np.zeros(counts[w], "u1")
            ids = y["id"][good[:, k], k]
            np.bitwise_or.at(mask, ids // 2, (1 << (ids % 2)).astype("u1"))
            mask.tofile(RAW / w / "supplement.u8")
            return {"window": w, "index": k, "distance": STEPS[k], "fragments": len(np.unique(ids))}

        write("logging", pool.map(mark, EARLY + LATER))


if __name__ == "__main__":
    teacher()

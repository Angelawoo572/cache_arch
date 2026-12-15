"""Remove B-covered fragments from early shared-credit labels, never from A's online inputs."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from address_data import EARLY, FROZEN, WINDOWS, boundary, labels, target_edges
from address_history import read_history
from indicator_data import arrays
from stream_a_data import BANKS, WORK, read, save


def accumulate(take, y, rev, b, d, credit):
    mass = np.zeros_like(y)
    np.add.at(mass, (rev[b[take]], d[take]), credit[take])
    return mass


def prepare(w):
    path = WORK.parent / w / "supplement.u8"
    masks = np.fromfile(path, "u1")
    digest = hashlib.sha256(masks.tobytes()).hexdigest()
    records, edges, gaps, source = labels(w)
    assert len(masks) == len(gaps) and (masks <= 3).all()
    tick = read_history(w)[0]["tick"]
    end = int(arrays(w)["tick"][-1])
    split = boundary(w)
    span = FROZEN["horizon"] * WINDOWS[w]["period"]
    ref = read("selected")[0]
    bank = next(b for b in BANKS if all(int(ref[k]) == v for k, v in vars(b).items()))
    rows = []
    for phase, keep in [
        ("train", tick + span < split),
        ("dev", (tick >= split) & (tick + span < end)),
    ]:
        with np.load("raw/feedback/" + w + "/" + phase + "_direct.npz") as f:
            ids = f["ids"]
            y = f["y"]
        b, d, credit = target_edges("credit", edges, gaps, source, keep)
        fragments = edges["id"][keep[source] & ((edges["flags"] & 1) != 0)]
        covered = ((masks[fragments // 2] >> (fragments & 1)) & 1) != 0
        rev = np.full(len(records), -1, "i")
        rev[ids] = np.arange(len(ids))
        sampled = (rev[b] >= 0) & (d < 64)

        if not np.array_equal(accumulate(sampled, y, rev, b, d, credit), y):
            raise ValueError(f"{w} {phase} direct shared credit mismatch")
        remain = accumulate(sampled & ~covered, y, rev, b, d, credit)
        np.save(WORK / w / (phase + "_residual.npy"), remain)
        direct = y @ bank.matrix()
        residual = remain @ bank.matrix()
        rows.append(
            {
                "window": w,
                "split": phase,
                "events": len(ids),
                "direct_positive": int((direct.sum(1) > 0).sum()),
                "residual_positive": int((residual.sum(1) > 0).sum()),
                "direct_credit": direct.sum(dtype="d"),
                "residual_credit": residual.sum(dtype="d"),
                "mask_sha256": digest,
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    with ThreadPoolExecutor(p.parse_args().jobs) as pool:
        save("residual_targets", [row for part in pool.map(prepare, EARLY) for row in part])

"""Export producer-lead models after checking live C++ choices on early suffixes."""

import hashlib
import json
import os
import subprocess
from itertools import product

import numpy as np
from route_field_data import EARLY, LEADS, RAW, RESULT, SEEDS, features, orig
from route_field_model import HEADS, cost, parse, predict
from route_trials import OUT, read, write

DEST = OUT / "positions"
CHECK = RAW / "position_check"
RECORD = np.dtype([("x", "i1", 16), ("offset", "u1"), ("stride", "<i2")])


def samples():
    # The C++ adapter constructs both query and keys from each raw event.
    # Python sees the same events in the same order, with no model-specific filter.
    parts = [np.load(RAW / f"{w}_1.npy") for w in EARLY]
    rows = np.concatenate(parts)
    if not len(rows) or not (rows["split"] == 1).all():
        raise ValueError("Expected a nonempty early calibration sample")
    records = np.empty(len(rows), RECORD)
    for name in RECORD.names:
        records[name] = rows[name]
    assert RECORD.itemsize == 19
    return records, np.cumsum([len(part) for part in parts])


def images(choice, records):
    fixed = int(choice["fixed"])
    if choice["leads"] != LEADS.tolist() or fixed not in LEADS or LEADS.max() > 255:
        raise ValueError("The frozen grid and position features disagree")
    grid = ["positions1", len(LEADS), orig, *LEADS]
    prefix = " ".join(map(str, grid))
    rows = read(RESULT / "selected.csv")
    selected = {(r["kind"], int(r["seed"])): r for r in rows}
    expected = list(product(HEADS, SEEDS))
    if len(selected) != len(rows) or set(selected) != set(expected):
        raise ValueError("Expected exactly one selected model per family and seed")
    x, keys = features(records)
    for kind, seed in expected:
        row = selected[kind, seed]
        name = f"{kind}_{seed}.txt"
        cfg = choice["families"][kind]
        if row["path"] != "models/" + name or any(
            row[k] != str(cfg[k]) for k in ("kind", "label", "lr", "epoch")
        ):
            raise ValueError(f"{name} differs from the frozen selection")
        text = (RESULT / row["path"]).read_text().strip()
        model = parse(text)
        resource = cost(model, k=len(LEADS))
        schedule = {k: resource[k] for k in ("macs", "ii", "latency")}
        if model.kind != kind or any(int(row[k]) != v for k, v in schedule.items()):
            raise ValueError(f"{name} model or timing mismatch")
        # The caller adds feature construction delay separately.
        header = prefix + " " + " ".join(map(str, schedule.values()))
        pick = predict(model, x, keys).argmax(axis=1)
        yield kind, seed, name, schedule, header + "\n" + text + "\n", LEADS[pick]
    yield (
        "fixed",
        0,
        "fixed.txt",
        {"macs": 0, "ii": 0, "latency": 0},
        f"{prefix} 0 0 0\nfixed1 {fixed}\n",
        np.full(len(records), fixed),
    )


def main():
    choice = json.loads((RESULT / "choice.json").read_text())
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "analysis/route_position_check.cc",
            "-o",
            CHECK,
        ],
        check=True,
        env={**os.environ, "TMPDIR": str(RAW)},
    )
    records, ends = samples()
    raw = records.tobytes()
    input_hash = hashlib.sha256(raw).hexdigest()
    verified = {}
    ledger = []
    for kind, seed, name, schedule, text, expected in images(choice, records):
        path = RAW / ("check_" + name)
        payload = text.encode()
        path.write_bytes(payload)
        data = subprocess.check_output([CHECK, path], input=raw)
        actual = np.frombuffer(data, dtype="u1")
        if len(actual) != len(records):
            raise ValueError(f"{name} returned {len(actual)} of {len(records)} leads")
        bad = np.flatnonzero(actual != expected)
        if len(bad):
            i = int(bad[0])
            w = int(np.searchsorted(ends, i, side="right"))
            index = i - (ends[w - 1] if w else 0)
            raise ValueError(
                f"{name} disagrees on {len(bad)} rows. First mismatch at {EARLY[w]} "
                f"row {index}, Python chose {expected[i]} and C++ chose {actual[i]}"
            )
        verified[name] = payload
        ledger.append(
            {
                "kind": kind,
                "seed": seed,
                "path": name,
                **schedule,
                "rows": len(actual),
                "mismatches": len(bad),
                "image_sha256": hashlib.sha256(payload).hexdigest(),
                "input_sha256": input_hash,
                "output_sha256": hashlib.sha256(data).hexdigest(),
                **{f"d{d}": int((actual == d).sum()) for d in LEADS},
            }
        )
        print(name, len(actual), "matched", flush=True)

    DEST.mkdir(exist_ok=True)
    for name, payload in verified.items():
        (DEST / name).write_bytes(payload)
    write(DEST / "check.csv", ledger)


if __name__ == "__main__":
    main()

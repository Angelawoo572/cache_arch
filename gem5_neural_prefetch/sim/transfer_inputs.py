"""Two unseen numerical kernels. Keep the historical workload registry unchanged."""

from pathlib import Path

import online_runs as online

ROOT = online.STUDY
OUT = ROOT / "measurement/brain/transfer"
RAW = ROOT / "raw/brain/transfer"
ADDED = {
    "micro_spmv": "524288 4194304 12",
    "micro_stencil": "2048 4096 4",
}
MICRO = ("list", "tree", "hash", "csr", "stride")
for name, args in ADDED.items():
    online.REGISTRY[name] = {
        "binary": str(Path(ROOT.name) / "raw/workloads/micro" / name.removeprefix("micro_")),
        "kind": "numerical",
        "offsets": [0],
        "args": args,
    }


def length(w):
    # Match each suite's existing no-prefetch measurement contract.
    if w.startswith("gap_") or w.split("__")[0] in ADDED:
        return 5_000_000, 20_000_000
    return 500_000, 2_000_000


def create():
    import np_runs

    np_runs.REGISTRY.update({n: online.REGISTRY[n] for n in ADDED})
    for n in ADDED:
        if np_runs.report([np_runs.take_checkpoints(n, False)]):
            raise RuntimeError(f"Missing checkpoint for {n}")
    for n in ADDED:
        if np_runs.report([np_runs.run_arm(n, 0, "nopf", *length(n), True, False)]):
            raise RuntimeError(f"Missing reference for {n}")


if __name__ == "__main__":
    create()

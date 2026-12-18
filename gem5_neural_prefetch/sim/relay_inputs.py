"""Independent tree shapes and an unseen shuffled first traversal."""
from concurrent.futures import ThreadPoolExecutor

import np_runs
import online_runs as online
from path_inputs import ROOT, observe, setup, TRACES

OUT = ROOT / "measurement/brain/relay"
RAW = ROOT / "raw/brain/relay"
NEW = {
    "branch_train": ("tree", "tree_shape", "262144 4194304 281659 872783"),
    "branch_test": ("tree", "tree_shape", "524288 4194304 453953 275827"),
    "cold_test": ("list", "shuffle", "786432 64 939737"),
}
for name, (source, binary, args) in NEW.items():
    spec = dict(online.REGISTRY["micro_"+source], args=args,
                binary="gem5_neural_prefetch/raw/workloads/micro/"+binary)
    online.REGISTRY["micro_"+name] = np_runs.REGISTRY["micro_"+name] = spec

if __name__ == "__main__":
    from temporal_inputs import extract
    setup()
    with ThreadPoolExecutor(len(NEW)) as pool:
        rows = list(pool.map(observe, NEW))
    online.write(OUT/"inputs.csv", [extract(n) for n in NEW])
    online.write(OUT/"controls.csv", [r for group in rows for r in group])

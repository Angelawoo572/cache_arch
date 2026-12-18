"""Two out-of-sample permutations. Build with -DNP_SHUFFLE_SEED."""
from concurrent.futures import ThreadPoolExecutor
import np_runs
import online_runs as online
from temporal_trials import ROOT, observe, setup, RAW as TRACES

OUT = ROOT / "measurement/brain/paths"
RAW = ROOT / "raw/brain/paths"
FRESH = {"walk64": "65536 64 519817", "walk128": "131072 64 703933"}
for name, args in FRESH.items():
    spec = dict(online.REGISTRY["micro_list"], args=args,
                binary="gem5_neural_prefetch/raw/workloads/micro/shuffle")
    online.REGISTRY["micro_"+name] = np_runs.REGISTRY["micro_"+name] = spec


if __name__ == "__main__":
    from temporal_inputs import extract
    setup()
    with ThreadPoolExecutor(len(FRESH)) as pool:
        controls = list(pool.map(observe, FRESH))
    online.write(OUT / "fresh_controls.csv", [r for group in controls for r in group])
    online.write(OUT / "fresh_inputs.csv", [extract(name) for name in FRESH])

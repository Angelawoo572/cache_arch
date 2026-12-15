"""Change the root latency and supplemental issue allowance without refitting."""

import json

from plan_io import LATER, OUT, SEEDS, compile_source
from plan_run import execute

if __name__ == "__main__":
    lock = json.loads((OUT / "lock.json").read_text())
    plan = lock["joint"]["options"]
    cases = {"repeat": plan}
    for t in (32, 64, 128, 256):
        cases[f"service_{t}"] = dict(**plan, fixed=t)
    for n in (4, 8, 16, 32):
        for path in ("joint", "minimum"):
            cases[f"{path}_{n}"] = dict(**plan, b=path, limit=n)
    compile_source("plan_replay")
    execute("stress", cases, LATER, SEEDS, 12, False)

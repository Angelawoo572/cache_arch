"""Change the root latency and supplemental issue allowance without refitting."""

from plan_io import LATER, SEEDS, compile_source
from plan_run import execute
from plan_select import selection

if __name__ == "__main__":
    plan = selection()["joint"]["options"]
    cases = {"repeat": plan}
    for t in (32, 64, 128, 256):
        cases[f"service_{t}"] = dict(**plan, fixed=t)
    for n in (4, 8, 16, 32):
        for path in ("joint", "minimum"):
            cases[f"{path}_{n}"] = dict(**plan, b=path, limit=n)
    compile_source("plan_replay")
    execute("stress", cases, LATER, SEEDS, 12, False)

"""Recreate the pilot's on-disk observations in memory and match every tally."""

from plan_io import EARLY, SEEDS, read, write
from plan_run import broad, execute


def compare():
    names = ["all", "force", "d_8", "no_gate"]
    cases = {k: v for k, v in broad().items() if k in names}
    execute("in_memory", cases, EARLY, SEEDS[:1], 8, True)
    ref = {(r["window"], r["variant"]): r for r in read("pilot")}
    rows = []
    for r in read("in_memory"):
        orig = ref[r["window"], r["variant"]]
        keys = [k for k, v in r.items() if v != orig[k]]
        assert not keys, (keys, r["window"], r["variant"])
        rows.append(
            {
                "window": r["window"],
                "variant": r["variant"],
                "fields": len(r),
                "different": len(keys),
            }
        )
    write("parity", rows)


if __name__ == "__main__":
    compare()

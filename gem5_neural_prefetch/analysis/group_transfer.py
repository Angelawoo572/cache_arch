"""Separate a new load PC from an unseen context at a known PC."""

import json

import numpy as np
from brain_coverage import DATA, source
from group_profile import GROUPS, NAMES
from group_repeat import DISCOVERY
from group_trials import OUT, windows, write


def transfer(w, suffix_bits):
    early = w.split("__")[0] + "__o0"
    n = (DATA / (early + ".u8")).stat().st_size
    seen = np.unique(source(early, n)[:, 0])
    with np.load(GROUPS / (early + ".npz")) as model:
        valid = np.unique(model["keys"] >> suffix_bits)
    assert np.isin(valid, seen).all()
    discovery = np.fromfile(DISCOVERY / (w + ".u8"), "u1")
    group = np.fromfile(GROUPS / (w + ".u8"), "u1")
    pc = source(w, len(discovery))[:, 0]
    sites, ordinal = np.unique(pc, return_inverse=True)
    present = np.isin(sites, seen)[ordinal.reshape(-1)]
    voted = np.isin(sites, valid)[ordinal.reshape(-1)]
    assert np.all(voted[group < 4])
    reason = np.where(~present, 0, np.where(~voted, 1, np.where(group == 4, 2, 3)))
    tab = np.bincount(4 * discovery + reason, minlength=4 * len(NAMES)).reshape(-1, 4)
    for name, (fresh, no_vote, unknown, known) in zip(NAMES, tab, strict=True):
        yield {
            "window": w,
            "group": name if name != "Unseen" else "Remaining",
            "early_pcs": len(seen),
            "voting_pcs": len(valid),
            "later_pcs": len(sites),
            "common_pcs": int(np.isin(sites, seen).sum()),
            "new_pc": fresh,
            "pc_without_vote": no_vote,
            "new_context": unknown,
            "known": known,
        }


def main():
    kind = json.loads((OUT / "profile_choice.json").read_text())["kind"]
    shifts = {"pc": 0, "pc_step": 8, "pc_offset": 6, "pc_step_line": 14, "pc_step_offset": 14}
    rows = [r for w in windows() for r in transfer(w, shifts[kind])]
    write(OUT / "key_overlap.csv", rows)


if __name__ == "__main__":
    main()

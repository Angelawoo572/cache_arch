"""Keep all learned projections but replace the two-key softmax by a mean."""

import hashlib

import numpy as np
from dual_data import OUT, SEEDS
from dual_fit import IMAGES, check, samples
from dual_model import LUT
from route_trials import write


def main():
    rows = []
    for seed in SEEDS:
        original = IMAGES / f"two_{seed}.txt"
        dest = IMAGES / f"mean_{seed}.txt"
        lines = original.read_text().splitlines()
        assert lines[0].startswith("dual1 2 ") and list(map(int, lines[4].split())) == LUT.tolist()
        assert 2 * int(LUT[0]) == 256
        lines[4] = " ".join([str(LUT[0])] * len(LUT))
        dest.write_text("\n".join(lines) + "\n")
        for split in (1, 2):
            data = samples(split)
            both = data["mask"][:, 1]
            before, after = (check(data, path) for path in (original, dest))
            assert np.array_equal(before[~both], after[~both])
            rows.append(
                {
                    "seed": seed,
                    "split": split,
                    "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    "singles": int((~both).sum()),
                    "pairs": int(both.sum()),
                    "changed_logits": int((before != after).any(axis=(1, 2)).sum()),
                    "changed_max": int(
                        (before[both].max(1).argmax(1) != after[both].max(1).argmax(1)).sum()
                    ),
                }
            )
    write(OUT / "uniform.csv", rows)


if __name__ == "__main__":
    main()

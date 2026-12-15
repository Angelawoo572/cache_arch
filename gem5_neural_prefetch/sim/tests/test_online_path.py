"""Exercise the production commit, inference and issue path with a mock cache."""

import subprocess
import tempfile
import unittest
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]


def fixtures(d):
    # A one-channel positional fixture chooses the latest producer on ties.
    # It still needs two verified producer-consumer pairs to publish an edge.
    (d / "keys.txt").write_text("4 1 0\n" + "0 " * (8 + 8 + 5) + "\n")
    # Two distance bins, two history steps, one channel and a fixed +1 logit.
    # Two convolution MACs and six output MACs are charged after admission.
    (d / "a.txt").write_text(
        "2 2 1 0 0 32 8 3 811 1 1\n0 0\n0 0 1 0\n0 0 0 0 0 0 0 32 0 0\n"
    )
    weights = STUDY / "measurement/neural/frozen/weights.txt"
    for tag, local, keys, cuts in [
        ("allow", "off", "keys.txt", "0 0 0 0"),
        ("deny_utility", "off", "keys.txt", "0 0 256 0"),
        ("deny_risk", "off", "keys.txt", "0 0 0 256"),
        ("allow_a", "a.txt", "off", "0 0 0 0"),
        ("deny_a", "a.txt", "off", "256 0 0 0"),
        ("feedback", "counts", "off", "0 0 0 0"),
    ]:
        if local.endswith(".txt"):
            local = d / local
        if keys.endswith(".txt"):
            keys = d / keys
        path = d / (tag + ".txt")
        path.write_text(
            f"online1 {weights} {local} {keys}\n"
            "2 1 1 4 4 32 1024\n"
            "0 3 2 8 4 2 0 2 3\n"
            "92 4 6 8 0\n"
            f"{cuts}\n"
        )
        yield path


class OnlinePath(unittest.TestCase):
    def test_learned_dispatch(self):
        with tempfile.TemporaryDirectory(dir=STUDY / "raw") as tmp:
            d = Path(tmp)
            program = d / "online_path"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-O2",
                    "-fsanitize=undefined",
                    "-fsanitize-undefined-trap-on-error",
                    str(Path(__file__).with_suffix(".cc").resolve()),
                    "-o",
                    program,
                ],
                cwd=d,
                check=True,
            )
            # The descriptor paths resolve from the study root in gem5. Resolve
            # the two synthetic images within their temporary directory.
            configs = sorted((STUDY / "measurement/online/configs").glob("*.txt"))
            subprocess.run([program, *fixtures(d), *configs], cwd=STUDY, check=True)


if __name__ == "__main__":
    unittest.main()

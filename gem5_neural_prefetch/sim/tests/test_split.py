"""Paths A and C issue through one engine. Check who owns each request.

    python3 -m unittest sim/tests/test_split.py
    SPLIT_BASE=4840ca4 python3 -m unittest sim/tests/test_split.py

With SPLIT_BASE the same event streams also run on that revision's sources.
Every request and every counter that existed there must be unchanged. Use it
for a change that only moves code. Drop it once A or C change on purpose.
"""

import csv
import hashlib
import os
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]
BRAIN = STUDY / "measurement/brain"
SEED = "811"
A_WORDS = ("queryA", "compactA")
C_WORDS = ("rankPath", "retainRows", "relay1", "admitField", "memoField", "timelineA")
BOTH = ("walkPriority",)
MIXES = ("coarse", "fine", "list")
FLAGS = ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
         "-fsanitize=undefined", "-fsanitize-undefined-trap-on-error"]
# Counters that the split adds. mac_c was part of mac_a before it.
ADDED = {"a_sent", "c_sent", "use_a", "use_c", "mac_c", "jump_gate_macs"}


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def selected():
    """The committed complete plan of one fit, byte for byte."""
    base, = [r for r in rows(BRAIN / "compact/plans.csv")
             if r["arm"] == "winner" and r["seed"] == SEED]
    text = base["text"].replace(" | ", "\n") + "\n"
    assert hashlib.sha256(text.encode()).hexdigest() == base["sha256"]
    kind, = [r["kind"] for r in rows(BRAIN / "timeline/screen.csv") if int(r["chosen"])]
    more, = [r for r in rows(BRAIN / "timeline/plans.csv")
             if r["kind"] == kind and r["seed"] == SEED]
    text += more["extension"] + "\n"
    assert hashlib.sha256(text.encode()).hexdigest() == more["sha256"]
    level, = [r["threshold"] for r in rows(BRAIN / "timeline/priority_screen.csv")
              if int(r["chosen"])]
    text += f"walkPriority {level}\n"
    final, = [r for r in rows(BRAIN / "timeline/priority_plans.csv")
              if r["threshold"] == level and r["seed"] == SEED]
    assert hashlib.sha256(text.encode()).hexdigest() == final["sha256"]
    return text.splitlines()


def variants(folder):
    """The two raw images are not in Git. Use the tracked B and Indicator."""
    lines = selected()
    head = lines[0].split()
    head[2] = f"measurement/brain/b/models/full_{SEED}.txt"
    head[3] = f"measurement/brain/c/models/full_{SEED}.txt"
    lines[0] = " ".join(head)
    lines = [x.replace("/home/qianruw/cache/gem5_neural_prefetch", str(STUDY)) for x in lines]

    def keep(drop, source=lines):
        return "\n".join(x for x in source if x.split()[0] not in drop) + "\n"

    # The trained gates decline most of the synthetic list. A second image
    # admits every remembered visit so the scorer and the hints also run.
    strict = BRAIN / f"retain/models/{SEED}/mlp.txt"
    image = strict.read_text()
    assert image.count("4 879\n") == 1 and image.count("mlp 2 -40 ") == 1
    (folder / "admit.txt").write_text(
        image.replace("4 879\n", "4 -1000000\n").replace("mlp 2 -40 ", "mlp 2 -1000000 "))
    loose = [x.replace(str(strict), str(folder / "admit.txt")).replace(" -860 4", " -100000 4")
             for x in lines]
    assert loose != lines
    plans = {
        "full": keep(()),
        "tree": keep(C_WORDS + BOTH),
        "chase": keep(A_WORDS + BOTH),
        "neither": keep(A_WORDS + C_WORDS + BOTH),
        "eager": keep(()).replace("walkPriority 4", "walkPriority 1"),
        "open": keep(BOTH),
        "loose": keep((), loose),
        "loose_chase": keep(A_WORDS + BOTH, loose),
    }
    for name, text in plans.items():
        (folder / f"{name}.txt").write_text(text)
    return list(plans)


def build(source, binary, owners):
    subprocess.run([*FLAGS, *(["-DSPLIT_OWNER"] if owners else []), str(source), "-o", str(binary)],
                   check=True)


def trace(binary, folder, plan, mix, tag):
    log = folder / f"{tag}_{plan}_{mix}.log"
    own = log.with_suffix(".own")
    subprocess.run([str(binary), str(folder / f"{plan}.txt"), mix, str(log), str(own)],
                   check=True, cwd=STUDY)
    requests, counters, totals = [], {}, []
    for line in log.read_text().splitlines():
        if line.startswith("R "):
            requests.append(line)
        elif line.startswith("C "):
            _, key, value = line.split()
            counters[key.removeprefix("learned_")] = int(value)
        else:
            totals.append(line)
    owned = [tuple(map(int, x.split()[1:])) for x in own.read_text().splitlines()]
    return requests, counters, totals, owned


class Split(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (STUDY / "raw").mkdir(exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=STUDY / "raw")
        cls.dir = Path(cls.tmp.name)
        cls.plans = variants(cls.dir)
        build(STUDY / "sim/tests/split_trace.cc", cls.dir / "now", True)
        cases = [(p, m) for p in cls.plans for m in MIXES]
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            done = pool.map(lambda c: trace(cls.dir / "now", cls.dir, *c, "now"), cases)
        cls.now = dict(zip(cases, done))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_owners(self):
        reached = {k: 0 for k in ("a_sent", "c_sent", "use_a", "use_c", "tl_deferred",
                                  "jump_proposed", "relay_proposals", "relay_continued",
                                  "tl_proposed", "query_nodes", "cmp_nodes", "mac_drops",
                                  "decision_drops")}
        for (plan, mix), (requests, c, _, owned) in self.now.items():
            get = lambda k: c.get(k, 0)
            # Every local request has exactly one owner. B has none.
            self.assertEqual(len(owned), len(requests))
            for source, owner in owned:
                self.assertEqual(source == 16, owner != 0, (plan, mix))
            self.assertEqual(get("a_sent") + get("c_sent"), get("local_sent"), (plan, mix))
            self.assertEqual(get("use_a") + get("use_c"), get("use_local"), (plan, mix))
            a_on = plan not in ("chase", "loose_chase", "neither")
            c_on = plan not in ("tree", "neither")
            if not a_on:
                self.assertEqual((get("a_sent"), get("mac_a"), get("query_gate_macs")), (0, 0, 0))
                self.assertFalse(any(owner == 1 for _, owner in owned))
            if not c_on:
                self.assertEqual((get("c_sent"), get("mac_c"), get("jump_gate_macs")), (0, 0, 0))
                self.assertFalse(any(owner == 2 for _, owner in owned))
            # Each path's MACs are the sum of what its own units report.
            self.assertEqual(get("mac_a"), get("query_field_macs") + get("cmp_macs"), (plan, mix))
            for k in reached:
                reached[k] = max(reached[k], get(k))
        # The streams must actually exercise both paths and their contention.
        self.assertTrue(all(reached.values()), reached)
        # Removing one path leaves the other one working.
        for mix in ("coarse", "fine"):
            self.assertGreater(self.now["tree", mix][1]["a_sent"], 0)
            self.assertGreater(self.now["chase", mix][1]["c_sent"], 0)
        # The priority word is the only coupling. It must change the outcome.
        self.assertNotEqual(self.now["eager", "fine"][0], self.now["open", "fine"][0])

    @unittest.skipUnless(os.environ.get("SPLIT_BASE"), "set SPLIT_BASE to a revision")
    def test_matches_base(self):
        base = os.environ["SPLIT_BASE"]
        old = self.dir / "base"
        old.mkdir()
        archive = subprocess.run(["git", "archive", base, "sim/np_ext", "analysis"],
                                 check=True, cwd=STUDY, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(old)], input=archive, check=True)
        (old / "sim/tests").mkdir()
        driver = old / "sim/tests/split_trace.cc"
        driver.write_text((STUDY / "sim/tests/split_trace.cc").read_text())
        divided = (old / "sim/np_ext/chase_path.hh").exists()
        build(driver, self.dir / "then", divided)
        for (plan, mix), (requests, now, totals, _) in self.now.items():
            before, then, prior, _ = trace(self.dir / "then", self.dir, plan, mix, "then")
            self.assertEqual(before, requests, (plan, mix))
            self.assertEqual(prior, totals, (plan, mix))
            if not divided:
                now = dict(now)
                now["mac_a"] = now.get("mac_a", 0) + now.pop("mac_c", 0)
                now = {k: v for k, v in now.items() if k not in ADDED}
                then = {k: v for k, v in then.items() if k != "mac_a" or v}
                now = {k: v for k, v in now.items() if k != "mac_a" or v}
            self.assertEqual(then, now, (plan, mix))


if __name__ == "__main__":
    unittest.main()

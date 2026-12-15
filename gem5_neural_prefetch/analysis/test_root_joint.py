"""Cross-check the independent A-only traces and the paired root replay."""

import unittest

from distance_report import data
from root_edges import read


class RootComparison(unittest.TestCase):
    def test_selection(self):
        rows = read("shared_choice")
        self.assertEqual(len(rows), 16)
        selected = [r for r in rows if int(r["selected"])]
        self.assertEqual(len(selected), 1)
        self.assertEqual(float(selected[0]["net"]), max(float(r["net"]) for r in rows))
        self.assertEqual(len(read("shared_dev")), len(rows) * 8 * 4 + 4)

    def test_accounting(self):
        for tag in ["shared_later", "joint"]:
            for r in read(tag):

                def n(k, r=r):
                    return int(r[k])

                self.assertEqual(n("hit") - n("base"), n("net"))
                self.assertEqual(n("gained") - n("lost"), n("net"))
                self.assertLessEqual(n("fresh_b"), n("unique_b"))
                self.assertLessEqual(n("unique_b"), n("matches"))
                self.assertLessEqual(n("matches"), n("children"))
                self.assertLessEqual(n("peak"), 8)
                self.assertLessEqual(n("selected"), n("allowed"))
                self.assertLessEqual(n("allowed"), n("triggers"))
                if tag == "shared_later" and n("distance"):
                    self.assertEqual(
                        n("selected"),
                        sum(n(k) for k in ("roots", "reuses", "root_blocked", "full")),
                    )
                    self.assertEqual(
                        n("roots") + n("reuses"),
                        sum(n(k) for k in ("invalid", "duplicates", "child_blocked", "children")),
                    )

    def test_joint(self):
        base = {
            r["method"]: float(r["net"])
            for r in data("summary")
            if r["service"] == "-1" and r["scope"] == "all"
        }
        joint = {(r["policy"], r["case"]): r for r in read("joint_summary")}
        for k, ctrl in [
            ("off", "none"),
            ("tree", "hold_tree"),
            ("mlp_hold", "hold_0"),
            ("mlp_release", "mlp"),
        ]:
            self.assertAlmostEqual(float(joint[k, "base"]["all_net"]), base[ctrl])
        policy = next(
            r
            for r in read("totals_later")
            if r["mode"] == "chosen" and r["latency"] == "8" and r["service"] == "0"
        )
        for k in ("base", "hit", "gained", "lost", "roots", "children", "net"):
            self.assertEqual(policy[k], joint["compact", "s0_3"][k])
        for (name, case), row in joint.items():
            self.assertAlmostEqual(
                float(row["all_net"]), float(joint[name, "base"]["all_net"]) + float(row["net"])
            )


if __name__ == "__main__":
    unittest.main()

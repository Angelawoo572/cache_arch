"""Synthetic counter examples exercise the schedule audit without simulation."""

import unittest

from schedule_results import (
    COUNTERS,
    SOURCES,
    check_logic,
    check_schedule,
    launch_metrics,
    settings,
)


def counters():
    row = {f"learned_sched_{src}_{k}": 0 for src in SOURCES for k in COUNTERS}
    row.update(jobs_full=1, issue_full=2, expired=2)
    # First visits: one immediate launch, one busy and one denied.
    # The busy job retries twice. Its first retry is busy again.
    child = {
        "link_first": 3,
        "link_retry": 2,
        "link_busy": 2,
        "link_busy_first": 1,
        "link_denied": 1,
        "link_launch": 2,
        "link_launch_retry": 1,
        "link_wait_cycles": 7,
        "link_at_deadline": 1,
        "jobs_full": 1,
        "jobs_full_translate": 1,
        "busy_expired_translate": 1,
    }
    row.update({"learned_sched_child_" + k: v for k, v in child.items()})
    row["learned_sched_root_issue_full"] = 2
    return row


def config():
    parent = [
        "joint1",
        "a",
        "b",
        "c",
        "neural",
        "fixed",
        "0",
        "2",
        "0",
        "0",
        "0",
        "4",
        "list1",
        "2",
        "2",
        "1",
        "0",
        "route1",
        "1",
        "0",
        "1",
        "0",
        "local",
        "77",
        "off",
        "0",
        "off",
        "0",
        "return1",
    ]
    trial = parent + [
        "schedule1",
        "64",
        "2",
        "0",
        "stream1",
        "2",
        "1",
        "1",
        "pressure1",
        "4",
        "model.txt",
    ]
    trial[11] = "1"
    return parent, trial


class ScheduleAudit(unittest.TestCase):
    def test_busy_visits_are_not_individual_jobs(self):
        result = launch_metrics(check_schedule(counters()))
        self.assertEqual(result["link_visits"], 5)
        self.assertEqual(result["link_busy_pct"], 40.0)
        self.assertAlmostEqual(result["link_busy_first_pct"], 100 / 3)
        self.assertEqual(result["link_wait_per_launch"], 3.5)
        self.assertEqual(result["link_wait_per_retry_launch"], 7.0)
        self.assertEqual(result["link_past_or_at_deadline"], 1)

    def test_inherited_busy_job_launches_after_reset(self):
        row = counters()
        row.update(
            learned_sched_local_link_retry=1,
            learned_sched_local_link_launch=1,
            learned_sched_local_link_launch_retry=1,
            learned_sched_local_link_wait_cycles=5,
            learned_sched_local_link_expired_launch=1,
            learned_sched_local_link_expired_retry=1,
        )
        result = launch_metrics(check_schedule(row))
        self.assertEqual(result["link_past_or_at_deadline"], 2)
        self.assertEqual(result["link_wait_per_launch"], 4)

    def test_inconsistent_sources_and_visits_fail(self):
        for k in (
            "jobs_full",
            "issue_full",
            "learned_sched_child_jobs_full_probe",
            "learned_sched_child_link_retry_full",
            "learned_sched_child_link_retry",
            "learned_sched_child_link_expired_retry",
            "learned_sched_root_link_at_deadline",
        ):
            with self.subTest(counter=k):
                row = counters()
                row[k] += 1
                with self.assertRaises(AssertionError):
                    check_schedule(row)

    def test_only_launch_controls_change(self):
        parent, trial = config()
        cfg = settings(trial, parent)
        self.assertEqual(cfg["scaled_steps"], 64)
        self.assertEqual(cfg["pressure_period"], 4)
        self.assertEqual(cfg["remove_pre_meter"], 1)
        self.assertEqual(cfg["launch_spacing"], 0)
        for k in (1, 2, 9, 11, 22):
            bad = trial.copy()
            bad[k] = "4" if k == 11 else "99"
            with self.assertRaises(AssertionError):
                settings(bad, parent)

    def test_pressure_cost_is_in_the_indicator_total(self):
        parent, trial = config()
        cfg = dict(
            settings(trial, parent), local_macs=104, root_macs=144, pressure_cost=36, open_cut=0
        )
        row = {
            "load_commits": 2048,
            "learned_pressure_queries": 2,
            "learned_pressure_ready": 1,
            "learned_pressure_open": 1,
            "learned_pressure_busy": 1,
            "learned_pressure_macs": 36,
            "learned_evaluated": 2,
            "learned_local_queries": 1,
            "learned_local_scored": 1,
            "learned_local_gate_macs": 104,
            "learned_mac_indicator": 428,
            "learned_root_plans": 3,
            "learned_list_plans": 2,
            "learned_authorized_links": 5,
            "learned_sched_pair": 3,
            "learned_sched_reversed": 3,
        }
        check_logic(row, cfg)
        for k in ("learned_mac_indicator", "learned_pressure_open", "learned_authorized_links"):
            with self.assertRaises(AssertionError):
                check_logic({**row, k: row[k] + 1}, cfg)


if __name__ == "__main__":
    unittest.main()

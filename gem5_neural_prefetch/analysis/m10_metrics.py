"""Score warnings at trigger time and again by unique dynamic target."""

import numpy as np


def known(data, h):
    # A transition terminating a run resolves the label even if it happens
    # near the end of the capture. Runs still open at the boundary are censored.
    return data["ended"] | (data["available"] >= h)


def event(data, h):
    return (data["steps"] > 0) & (data["steps"] <= h)


def priority_order(score, random):
    # A fixed random tie key is independent of address, time and label.
    return np.lexsort((random, -score))


def precision_area(y, score, order):
    """Non-interpolated average precision. Equal scores share a threshold."""
    if not np.any(y):
        return 0.0
    s = score[order]
    end = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    hits = np.cumsum(y[order])[end]
    return float(np.dot(np.diff(np.r_[0, hits]), hits / (end + 1)) / hits[-1])


def first(warn, data):
    """Rows in decision time order, retaining the earliest warning per demand."""
    i = np.flatnonzero(warn)
    return i[np.unique(data["target_id"][i], return_index=True)[1]]


def count(data, h, selected, period):
    change = event(data, h)
    early = change & (data["lead"] > 0)
    first_hit = first(selected & early, data)
    gap = first_hit[data["gap"][first_hit]]
    lead = data["lead"][gap]
    stall = data["stall"][gap]
    # One deployed threshold is calibrated before test. Budget-matched ranking
    # has no on-line interpretation. The caller labels the two separately.
    stats = {
        "queries": len(selected),
        "warnings": int(selected.sum()),
        "positives": int(early.sum()),
        "gap_rows": int((early & data["gap"]).sum()),
        "reachable": len(first(early & data["gap"], data)),
        "hits": int((selected & early).sum()),
        "distinct": len(first_hit),
        "useful": len(gap),
        "joint_rows": int((selected & early & data["gap"]).sum()),
        "table_gap": int(data["table_gap"][gap].sum()),
        "stall": float(stall.sum()),
        "service_room": int((lead >= 16 + data["service"][gap]).sum()),
    }
    for delay in (0, 4, 8, 16, 32, 64):
        for service in (64, 128, 256):
            cost = service + delay
            stats[f"room{cost}"] = int((lead >= cost).sum())
            stats[f"stall{cost}"] = float(stall[lead >= cost].sum())
    # L1 can react only after the native mismatch, never before this demand.
    if len(gap):
        assert np.all(data["tick"][gap] < data["issue"][gap])
        assert np.allclose((data["issue"][gap] - data["tick"][gap]) / period, lead)
    return stats, gap


def sum_stats(rows):
    total = {k: sum(r[k] for r in rows) for k in rows[0]}
    total["precision"] = total["hits"] / max(1, total["warnings"])
    total["joint_precision"] = total["joint_rows"] / max(1, total["warnings"])
    total["reachable_recall"] = total["useful"] / max(1, total["reachable"])
    total["window_joint_ap"] = total.pop("joint_ap_sum") / len(rows)
    total["activation"] = total["warnings"] / max(1, total["queries"])
    total["row_recall"] = total["hits"] / max(1, total["positives"])
    total["unique_recall"] = total["distinct"] / max(1, total["breaks"])
    total["warnings_per_kload"] = total["warnings"] * 1000 / total["loads"]
    total["false_per_kload"] = (total["warnings"] - total["hits"]) * 1000 / total["loads"]
    total["stall_share"] = total["stall"] / max(1, total["fast_stall"])
    total["room144_share"] = total["stall144"] / max(1, total["fast_stall"])
    total["window_ap"] = total.pop("ap_sum") / len(rows)
    return total

#!/usr/bin/env python3
"""M4. Does the content of an arriving L2 line name a later residual line?

Offline diagnostic only. See measurement/traversal/fields.md for the split, denominator
and caveats. Reads existing captures and slices without modifying either.
"""
import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from np_join import Arm, aligned, fast_outcome
from np_relations import MIN_SUPPORT, NONE, fit, transform
from np_streams import EV_FILL

STUDY = Path(os.environ.get("GEM5_STUDY", Path(__file__).resolve().parents[1]))
LABELS = ("named", "lead")
# Structural content bins. Do not use the target address or future load PC as a feature.
BINS = np.array([1, 2, 1 << 8, 1 << 16, 1 << 24, 1 << 32, 1 << 48], dtype="<u8")


@dataclass(frozen=True)
class Relation:
    producer_pc: int
    consumer_pc: int
    depth: int
    shift: int
    base: int
    width: int
    support: int


def profile(load, edges, count, limit):
    """Freeze a bank learned only from the committed prefix of the S2 profile."""
    edges = edges[:count]
    if len(edges) != count or not np.array_equal(edges[:, 0], np.arange(count)):
        raise ValueError("slicer rows are missing or out of order")
    prod = edges[:, 2::2]
    if np.any((prod != NONE) & (prod >= edges[:, :1])):
        raise ValueError("slicer edge points to current or future load")
    prefix = {k: v[:count] for k, v in load.items()}
    result = fit(prefix, edges)
    valid = result["derived"]
    size_flags = prefix["size_flags"][result["producer"][valid]]
    rel = result["relation"][valid]
    table = result["relations"]
    bank = []
    for width in (1, 2, 4, 8):
        # Ignore no-data, split and truncated producers.
        counts = np.bincount(rel[(size_flags & 0x7ff) == width])
        for i in np.flatnonzero(counts >= MIN_SUPPORT):
            bank.append(Relation(*(int(table[k][i]) for k in
                                   ("producer_pc", "consumer_pc", "depth", "shift", "base")),
                                 width, int(counts[i])))
    return sorted(bank, key=lambda r: -r.support)[:limit]


class ResidualIndex:
    """Next strictly later residual issue per virtual line, irrespective of PC."""

    def __init__(self, lines, issue, commit, start, finish):
        self.start = start
        self.bits = (finish - start).bit_length()
        valid = (issue >= start) & (issue <= commit) & (commit <= finish)
        self.lines, dense = np.unique(lines[valid], return_inverse=True)
        if len(self.lines).bit_length() + self.bits > 64:
            raise ValueError("window too long to pack a lossless line/time key")
        key = (dense.reshape(-1).astype(np.uint64) << self.bits) | (
            issue[valid] - start).astype(np.uint64)
        order = np.lexsort((commit[valid], key))
        self.keys = key[order]
        self.commit = commit[valid][order]

    def label(self, lines, ticks, horizon, delay):
        """0 no match, 1 named, 2 named with enough issue lead. All times in ticks."""
        y = np.zeros(lines.shape, dtype=np.uint8)
        if not len(self.lines):
            return y
        idx = np.searchsorted(self.lines, lines)
        np.minimum(idx, len(self.lines) - 1, out=idx)
        match = self.lines[idx] == lines
        if not match.any():
            return y
        t = np.broadcast_to(ticks[:, None], lines.shape)[match].astype(np.int64)
        group = idx[match].astype(np.uint64)
        key = (group << self.bits) | (t - self.start).astype(np.uint64)
        pos = np.searchsorted(self.keys, key, side="right")
        np.minimum(pos, len(self.keys) - 1, out=pos)
        nxt = self.keys[pos]
        named = ((nxt >> self.bits) == group) & (nxt > key) & (self.commit[pos] <= t + horizon)
        ready = named & ((nxt - key) >= delay)
        y[match] = named.astype(np.uint8) + ready
        return y


def field_values(rows, width):
    """S8 is little endian. Row columns 0..2 hold tick, physical and virtual line."""
    return np.ascontiguousarray(rows[:, 3:11], dtype="<u8").view(f"<u{width}").astype(np.uint64)


def count(rows, page_ids, n_pages, rel, targets, horizon, delay, batch):
    """Accumulate sufficient statistics without keeping a decision trace."""
    f = 64 // rel.width
    if len(rows) >= 2**32:
        raise ValueError("field counter exceeds uint32 range")
    fields = np.zeros((2, n_pages, f), dtype=np.uint32)
    shapes = np.zeros((3, f, len(BINS) + 1), dtype=np.int64)
    for lo in range(0, len(rows), batch):
        part = rows[lo:lo + batch]
        values = field_values(part, rel.width)
        lines = (transform(values, rel.shift) + np.uint64(rel.base)) >> 6
        labels = targets.label(lines, part[:, 0], horizon, delay)
        shape = np.searchsorted(BINS, values, side="right")
        shape += np.arange(f) * (len(BINS) + 1)
        shapes[0] += np.bincount(shape.ravel(), minlength=shapes[0].size).reshape(shapes[0].shape)
        for k in range(2):
            rr, cc = np.nonzero(labels > k)
            np.add.at(fields[k], (page_ids[lo + rr], cc), 1)
            shapes[k + 1] += np.bincount(shape[rr, cc], minlength=shapes[0].size).reshape(shapes[0].shape)
    return fields, shapes


def loss(y, n, p):
    """Binary code length in bits, before dividing by the number of trials."""
    # At very large counts, backing off a pure group can round to exactly 1.
    eps = np.finfo(float).eps
    p = np.clip(p, eps, 1.0 - eps)
    return float(-(y * np.log2(p) + (n - y) * np.log2(1 - p)).sum())


def compare(fit_pages, test_pages, train, test, k):
    """Freeze all counters before the scoring interval. Back off one observation."""
    tr, tr_shape = train
    te, te_shape = test
    f = tr.shape[-1]
    n_train = int(fit_pages.sum())
    n_test = int(test_pages.sum())
    y_train = tr[k].sum(axis=0, dtype=np.int64)
    y_test = te[k].sum(axis=0, dtype=np.int64)
    p_rel = (y_train.sum() + 1.0) / (n_train * f + 2.0)
    p_offset = (y_train + p_rel) / (n_train + 1.0)
    p_page = (tr[k].sum(axis=1) + p_rel) / (fit_pages * f + 1.0)
    p_shape = (tr_shape[k + 1] + p_offset[:, None]) / (tr_shape[0] + 1.0)
    joint = 0.0
    for lo in range(0, len(fit_pages), 8192):
        s = slice(lo, lo + 8192)
        p = (tr[k, s] + p_offset) / (fit_pages[s, None] + 1.0)
        joint += loss(te[k, s], test_pages[s, None], p)
    return {
        "fit_fields": n_train * f, "test_fields": n_test * f,
        "fit_positive": int(y_train.sum()), "test_positive": int(y_test.sum()),
        "fit_positive_by_offset": y_train.tolist(), "test_positive_by_offset": y_test.tolist(),
        "bits": {
            "relation": loss(y_test, n_test, p_rel),
            "relation_offset": loss(y_test, n_test, p_offset),
            "relation_page": loss(te[k].sum(axis=1), test_pages * f, p_page),
            "relation_offset_page": joint,
            "relation_offset_value_bin": loss(te_shape[k + 1], te_shape[0], p_shape),
        },
    }


def score(rows, bank, targets, split, test_start, finish, horizon, delay, batch=8192):
    """Score every aligned field of every eligible captured fill for every relation."""
    tick = rows[:, 0].astype(np.int64)
    train_mask = (tick >= split) & (tick + horizon < test_start)
    test_mask = (tick >= test_start) & (tick + horizon <= finish)
    train, test = rows[train_mask], rows[test_mask]
    if not len(train) or not len(test):
        raise ValueError("no complete count-fit or test horizons in this window")
    # Page IDs index counters only. The union includes empty buckets for unseen test pages.
    pages, ids = np.unique(np.r_[train[:, 1], test[:, 1]] >> 6, return_inverse=True)
    a, b = np.split(ids.reshape(-1), [len(train)])
    fit_pages = np.bincount(a, minlength=len(pages))
    test_pages = np.bincount(b, minlength=len(pages))
    report = {
        "s8_fills": len(rows), "prefix_fills": int((tick < split).sum()),
        "fit_fills": len(train), "test_fills": len(test),
        "embargo_and_tail_fills": int((~train_mask & ~test_mask & (tick >= split)).sum()),
        "fit_pages": int((fit_pages > 0).sum()),
        "test_fills_unseen_page": int(test_pages[fit_pages == 0].sum()),
        "bank": [], "scores": {},
    }
    for rel in bank:
        tr = count(train, a, len(pages), rel, targets, horizon, delay, batch)
        te = count(test, b, len(pages), rel, targets, horizon, delay, batch)
        item = {"relation": asdict(rel)}
        for k, label in enumerate(LABELS):
            item[label] = compare(fit_pages, test_pages, tr, te, k)
        report["bank"].append(item)
        del tr, te
    for label in LABELS:
        if not bank:
            break
        parts = [r[label] for r in report["bank"]]
        row = {key: sum(r[key] for r in parts) for key in
               ("fit_fields", "test_fields", "fit_positive", "test_positive")}
        n = row["test_fields"]
        p = (row["fit_positive"] + 1.0) / (row["fit_fields"] + 2.0)
        row["bits_prior"] = loss(row["test_positive"], n, p) / n
        for key in parts[0]["bits"]:
            row["bits_" + key] = sum(r["bits"][key] for r in parts) / n
        report["scores"][label] = row
    return report


def check_s8(arm, rows):
    """S8 may omit fills lacking a complete response packet. Validate the subsequence."""
    f = arm.fields
    r = (f["level"] == 2) & (f["event"] == EV_FILL) & ~f["inst"]
    ticks, lines = arm.events["tick"][r], arm.events["paddr_line"][r]
    if len(ticks) == len(rows) and np.array_equal(ticks, rows[:, 0]) and np.array_equal(lines, rows[:, 1]):
        return len(ticks)
    i = 0
    for t, line in zip(ticks, lines):
        if i < len(rows) and rows[i, 0] == t and rows[i, 1] == line:
            i += 1
    if i != len(rows):
        raise ValueError("S8 is not a subsequence of L2 data fills")
    return len(ticks)


def analyze(nopf_dir, fast_dir, args):
    base = Arm(nopf_dir)
    ref = SimpleNamespace(n=base.n, paddr=base.paddr.copy(), counts=base.counts)
    original = base.miss[2]
    load = base.capture.table("load")
    if len(load["pc"]) != base.n:
        raise ValueError("S2 and S4 row counts differ")
    del base
    arm = Arm(fast_dir)
    if not aligned(ref, arm):
        raise ValueError("V1 failed")
    if "v1_address_hash" in ref.counts and "v1_address_hash" in arm.counts:
        if ref.counts["v1_address_hash"] != arm.counts["v1_address_hash"]:
            raise ValueError("V1 address hash mismatch")
    value_hashes = [c.get("load_value_hash") for c in (ref.counts, arm.counts)]
    same_values = None if None in value_hashes else value_hashes[0] == value_hashes[1]
    start = int(arm.counts["enable_tick"])
    finish = int(arm.counts["finish_tick"])
    if arm.n < 4 or (np.diff(arm.t_commit) < 0).any():
        raise ValueError("invalid commit trace")
    split = int(arm.t_commit[arm.n // 4])
    test_start = int(arm.t_commit[arm.n // 2])
    count_prefix = int(np.searchsorted(arm.t_commit, split, side="left"))
    outcome = fast_outcome(arm, 2)
    residual = original & ((outcome == 1) | (outcome == 2))
    targets = ResidualIndex(load["vaddr"][residual] >> 6, arm.t_issue[residual],
                            arm.t_commit[residual], start, finish)
    rows = arm.capture.stream("fill_content").read()
    s6 = check_s8(arm, rows)
    period = int(arm.period)
    del arm, ref
    edges_path = nopf_dir / "capture" / "edges.u64le"
    if edges_path.stat().st_size != 80 * len(load["pc"]):
        raise ValueError("slicer length mismatch")
    edges = np.memmap(edges_path, mode="r", dtype="<u8", shape=(len(load["pc"]), 10))
    bank = profile(load, edges, count_prefix, args.bank)
    del edges, load
    report = score(rows, bank, targets, split, test_start, finish,
                   args.horizon * period, (args.tap + args.lead) * period)
    report.update({
        "nopf": nopf_dir.name, "reference": fast_dir.name, "period_ticks": period,
        "same_load_values_as_nopf": same_values,
        "profile_loads": count_prefix, "profile_end_tick": split, "test_start_tick": test_start,
        "finish_tick": finish, "s6_l2_data_fills": s6, "residual_loads": int(residual.sum()),
        "residual_with_in_window_timing": len(targets.keys), "status": "ok" if bank else "no_relation",
        "parameters": vars(args),
    })
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="gap_", help="workload prefix")
    ap.add_argument("--offset", type=int)
    ap.add_argument("--arm", default="fast")
    ap.add_argument("--bank", type=int, default=8)
    ap.add_argument("--tap", type=int, default=4, help="fill transport and decision cycles")
    ap.add_argument("--lead", type=int, default=128, help="remaining issue lead in cycles")
    ap.add_argument("--horizon", type=int, default=4096, help="cycles until label matures")
    ap.add_argument("--name", default="m4_s8", help="new output subdirectory in measurement/traversal")
    args = ap.parse_args()
    if args.tap < 0 or args.lead < 0 or args.bank < 1 or args.horizon <= args.tap + args.lead:
        ap.error("require bank > 0 and 0 <= tap + lead < horizon")
    if Path(args.name).name != args.name or args.name in ("", ".", "..") or "/" in args.arm:
        ap.error("expected a directory name and arm name")
    out = STUDY / "measurement" / "traversal" / args.name
    runs = STUDY / "raw" / "runs"
    selected = []
    for counts in sorted(runs.glob("*__nopf/capture/capture_counts.json")):
        nopf = counts.parents[1]
        workload, offset, _ = nopf.name.rsplit("__", 2)
        if workload.startswith(args.only) and args.offset in (None, int(offset[1:])):
            selected.append((nopf, runs / f"{workload}__{offset}__{args.arm}"))
    if not selected:
        ap.error(f"no matching nopf captures in {runs}")
    if out.exists():
        ap.error(f"{out} exists; choose a fresh --name")
    summary = []
    for nopf, fast in selected:
        report = analyze(nopf, fast, args)
        out.mkdir(parents=True, exist_ok=True)
        with (out / (fast.name + ".json")).open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        for label in report["scores"] or ["unavailable"]:
            summary.append({"reference": fast.name, "status": report["status"], "label": label,
                            **report["scores"].get(label, {})})
        print(fast.name, report["status"], flush=True)
    keys = dict.fromkeys(key for row in summary for key in row)
    with (out / "summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()

"""Paired whole-load scoring under the original gate and per-event handoffs."""

import numpy as np
from address_data import DATA, EARLY, FROZEN, WINDOWS, boundary, labels
from address_history import NAMES, SCALE, read_history
from address_runtime import capacity, choose, clocks, ranked
from indicator_data import arrays


class Outcome:
    def __init__(self, e, g, a, keep, service):
        flag = 1 if service == -1 else 2
        use = keep[a] & ((e["flags"] & flag) != 0)
        z = e[use]
        self.a = a[use]
        self.delta = z["delta"].astype("i1")
        self.service = service
        self.gid, idx = np.unique(z["id"] // 2, return_inverse=True)
        self.idx = idx.astype("i")
        self.bit = (1 << (z["id"] & 1)).astype("u1")
        self.need = g["need"][self.gid]
        self.ticks = g["ticks"][self.gid].astype("i8")
        self.d32 = g["d32"][self.gid]
        self.onset = g["onset"][self.gid]
        pf = g["observed" if service == -1 else "fixed"]
        self.pf = pf[self.gid]
        self.pf_n = int((pf == g["need"]).sum())
        self.full_ticks = int(g["ticks"][pf == g["need"]].sum())
        self.base = self.hit((z["flags"] & 4) != 0)
        self.fixed = int(np.sum(self.base & (self.pf != self.need))) + self.pf_n
        self.events = np.unique(self.a)
        self.gaps = len(g)
        self.stall = int(g["ticks"].sum())

    def hit(self, match):
        mask = self.pf.copy()
        np.bitwise_or.at(mask, self.idx[match], self.bit[match])
        return mask == self.need

    def measure(self, match, detail=False):
        mask = self.hit(match)
        gained = mask & ~self.base
        lost = self.base & ~mask
        change = int(gained.sum()) - int(lost.sum())
        extra = int(self.ticks[gained].sum()) - int(self.ticks[lost].sum())
        row = {
            "service": self.service,
            "gained": int(gained.sum()),
            "lost": int(lost.sum()),
            "net": change,
            "net_ticks": extra,
            "edges": int(match.sum()),
            "opportunities": len(self.gid),
        }
        if detail:
            new = mask & (self.need != self.pf)
            row.update(
                gaps=self.gaps,
                pf=self.pf_n,
                fixed=self.fixed,
                hit=self.fixed + change,
                ticks=int(self.ticks[new].sum()) + self.full_ticks,
                stall=self.stall,
                onset=int(self.onset[new].sum()),
                d32=int(self.d32[new].sum()),
                contributing=len(self.events),
                success=len(np.unique(self.a[match])),
            )
        return row

    def evaluate(self, pred, detail=False):
        return self.measure(pred[self.a] == self.delta, detail)

    def upper(self):
        # The unconstrained union counts any timely candidate before the C width.
        return self.measure(np.ones(len(self.a), dtype=bool), True)


class Window:
    def __init__(self, w):
        self.w = w
        r, e, g, a = labels(w)
        meta, x, _ = read_history(w)
        assert np.array_equal(meta["event"], r["event"])
        self.line = meta["line"]
        self.x = x
        self.dev = w in EARLY
        self.clock, self.used = clocks(w, r["event"])
        assert np.array_equal(self.clock[self.used], r["at"])
        self.at = r["at"].copy()
        self.slot = r["slot"].copy()
        self.keep = np.ones(len(r), bool)
        if self.dev:
            end = int(arrays(w)["tick"][-1])
            self.keep = (meta["tick"] >= boundary(w)) & (
                meta["tick"] + FROZEN["horizon"] * WINDOWS[w]["period"] < end
            )
        self.outcomes = [Outcome(e, g, a, self.keep, s) for s in (-1, 128)]
        self.positive = np.union1d(*[s.events for s in self.outcomes])
        self.count = len(r)
        self.cache = {}
        self.tables = {j: np.fromfile(DATA / w / f"table{j}.bin", "i1") for j in [4, 16, 32]}
        assert all(len(x) == len(r) for x in self.tables.values())

    def port(self, ii, serial):
        key = (ii, serial)
        if key not in self.cache:
            self.cache[key] = (
                capacity(self.at, ii) if serial else capacity(self.clock, ii)[self.used]
            )
        return self.cache[key]

    def ready(self, ii, lat, mode="parallel"):
        gate = FROZEN["gate"]["decision"]
        if mode == "matched":
            return np.ones(len(self.at), bool)
        serial = mode == "serial"
        # 2-cycle lookup, address adder, 3-cycle translation and handoff.
        delay = gate + lat if serial else max(gate, lat)
        return self.port(ii, serial) & (self.slot - self.at >= 2 + delay + 1 + 3 + 1)

    def predict(self, m, k=1, verify=False, sparse=False):
        c = [NAMES.index(k) for k in m["names"]]
        ids = self.positive if sparse else slice(None)
        x = np.ascontiguousarray(self.x[ids][:, c], dtype="f") / SCALE[c]
        proposals = ranked(x, m, k, verify)
        if not sparse:
            return proposals
        a = np.zeros((self.count, proposals.shape[1]), "i1")
        a[ids] = proposals
        return a

    def result(self, pred, detail=False):
        for s in self.outcomes:
            yield s.evaluate(pred, detail)

    def issue(self, proposals, ii, lat, mode, k=1, depth=0):
        ready = self.ready(ii, lat, mode)
        pred = choose(self.line, proposals[:, :k], ready, depth)
        send = (pred != 0) & self.keep
        return pred, {
            "events": int(self.keep.sum()),
            "ready": int((self.keep & ready).sum()),
            "proposed": int(send.sum()),
            "cross_page": int(
                (
                    ((self.line.astype("i8") + pred.astype("i8")) // 64 != self.line // 64) & send
                ).sum()
            ),
        }

"""Integer scoring and port reservations, independent of future addresses."""

import ctypes as ct
import subprocess
from functools import lru_cache

import numpy as np
from address_data import DATA, KEY, ROOT, WINDOWS
from address_model import integer, logits
from frozen_indicator import CACHE
from indicator_data import arrays


def build():
    DATA.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            ROOT / "analysis/address_runtime.cc",
            "-o",
            DATA / "addr.so",
        ],
        check=True,
    )


@lru_cache(maxsize=1)
def runtime():
    lib = ct.CDLL(str(DATA / "addr.so"))
    a = ct.c_uint32
    p = ct.c_void_p
    lib.admit.argtypes = [a, p, a, p]
    lib.predict.argtypes = [a, a, a, a, p, p, p, ct.c_double, p, p, p]
    lib.distinct.argtypes = [a, p, p, a, a, p, p]
    for f in (lib.admit, lib.predict, lib.distinct):
        f.restype = None
    return lib


def pointer(x):
    assert x.flags.c_contiguous
    return x.ctypes.data


def clocks(w, events):
    h = arrays(w)
    marks = np.fromfile(CACHE / KEY / w / "gate.u8", "u1")
    queried = np.flatnonzero((marks != 0) & (h["tap"] == 0))
    used = np.flatnonzero(marks[queried] == 7)
    assert np.array_equal(queried[used], events)
    row = WINDOWS[w]
    period = row["period"]
    base = 16 * (row["enable_tick"] // period // 16)
    t = ((h["tick"][queried] + period - 1) // period - base).astype("u4")
    return t, used


def capacity(clock, ii):
    a = np.ascontiguousarray(clock, "u4")
    open_ = np.empty(len(a), "u1")
    runtime().admit(len(a), pointer(a), ii, pointer(open_))
    return open_.astype(bool)


def choose(line, options, ready, depth):
    base = np.ascontiguousarray(line, "u8")
    rank = np.ascontiguousarray(options, "i1")
    mask = np.ascontiguousarray(ready, "u1")
    assert len(base) == len(rank) == len(mask) and 0 <= depth <= 64
    result = np.empty(len(base), "i1")
    runtime().distinct(
        len(base),
        pointer(base),
        pointer(rank),
        rank.shape[1],
        depth,
        pointer(mask),
        pointer(result),
    )
    return result


def score(x, m, verify=False):
    if not verify:
        z = integer(x, m)
    else:
        q = np.ascontiguousarray(np.rint(x * 64), "i1")
        a, b, c, d = [
            np.array(m[k], dtype=t)
            for k, t in [("w0", "i1"), ("b0", "i4"), ("w1", "i1"), ("b1", "i4")]
        ]
        z = np.empty((len(x), len(d)), "i4")
        assert q.shape[1] == a.shape[0] and c.shape == (len(b), len(d))
        runtime().predict(
            len(x),
            q.shape[1],
            len(b),
            len(d),
            pointer(q),
            pointer(a),
            pointer(b),
            m["s0"],
            pointer(c),
            pointer(d),
            pointer(z),
        )
        assert np.array_equal(z, integer(x, m))
    return logits(z, m["spec"]["output"])


def ranked(x, m, k=1, verify=False):
    delta = np.asarray(m["delta"], "i1")
    out = np.empty((len(x), min(k, len(delta))), "i1")
    for i in range(0, len(x), 32768):
        z = score(x[i : i + 32768], m, verify)
        rank = (
            np.argmax(z, axis=1)[:, None]
            if k == 1
            else np.argsort(-z, axis=1, kind="stable")[:, :k]
        )
        out[i : i + len(z)] = delta[rank]
    return out

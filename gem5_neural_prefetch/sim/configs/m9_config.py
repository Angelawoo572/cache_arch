"""No m5 imports so the experiment matrix can be checked without gem5."""
import re

_STARTS = {"fast": 0, "step": 1, "line": 2, "fill": 4, "all": 7,
           "return": 8, "plus": 15}


def parameters(arm):
    match = re.fullmatch(r"m9_([a-z]+)_d([0-9]+)_h([0-9]+)_w([0-9]+)_b([0-9]+)", arm)
    if not match or match[1] not in _STARTS:
        raise ValueError(f"Invalid M9 arm {arm}")
    d, h, w, b = map(int, match.groups()[1:])
    if not (1 <= d <= 128 and 1 <= h <= 3 and 1 <= w <= 16 and 0 <= b <= 16):
        raise ValueError(f"Out-of-range M9 arm {arm}")
    return dict(starts=_STARTS[match[1]], distance=d, depth=h, width=w, budget=b)

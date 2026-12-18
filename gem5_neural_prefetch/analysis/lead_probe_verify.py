"""Check exported Gate A weights against the live C++ scoring path."""
from io import StringIO
import subprocess

from lead_probe_fit import (np, ROOT, RAW, OUT, TRAIN, read, q, online, events,
                            training_scale, table, expand, ACTIONS, resources)


if __name__ == "__main__":
    path = RAW/"gate_check"
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra",
                    ROOT/"analysis/lead_probe_check.cc", "-o", path], check=True)
    f = table([events(n) for n in TRAIN], training_scale()[0], True)[0]
    cases = []
    for r in read(OUT/"chosen.csv"):
        h, seed = int(r["width"]), int(r["seed"])
        image = OUT/"models"/str(seed)/f"w{h}.txt"
        w = np.loadtxt(image, skiprows=1, dtype=int, ndmin=2)
        cut = int(r["cut"])
        net = w[:, 2:].T, w[:, 0], w[:, 1]
        assert q.pack(net, cut) == image.read_text()
        extras = np.random.default_rng(seed).integers(16, size=(1024,11))
        x = np.vstack([f, extras, np.zeros((1,11)), np.full((1,11),15)]).astype(np.int8)
        logits = q.score(net, expand(x)).reshape(len(x), -1)
        chosen = np.where(logits.max(axis=1) >= cut, ACTIONS[logits.argmax(axis=1)], -1)
        signal = StringIO()
        cost = resources(h)
        print(cost["macs"], cost["cycles"], len(x), file=signal)
        np.savetxt(signal, np.c_[x, np.zeros(len(x)), logits, chosen], fmt="%d")
        subprocess.run([path, image], text=True, input=signal.getvalue(), check=True)
        cases.append(dict(width=h, seed=seed, validation=len(f), extra=len(x)-len(f),
                          scores=len(x)*len(ACTIONS), mismatches=0))
    online.write(OUT/"parity.csv", cases)

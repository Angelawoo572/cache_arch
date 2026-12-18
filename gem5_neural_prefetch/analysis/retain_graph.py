"""Pack and evaluate the integer GNN and recurrent encoder-decoder scorers.

The path uses four-bit tokens, signed byte weights and Q10 bias and output
units. A zero tail is padding. See retain_graph.hh for the gem5 counterpart.
"""
import numpy as np
from retain_export import D, Q, PAD, SIG, TANH, _dot, _div

KINDS = ("gnn", "encdec")


def cost(kind, h, t):
    """Full reservation on 32 MAC and eight activation lanes.

    Five two-byte scale factors, one 256-byte nonlinearity table and the
    common six-byte image header are included. Scratch allows the whole
    projected path to remain live through decoding or message exchange.
    """
    if kind not in KINDS or not 1 <= h <= 8:
        raise ValueError((kind, h))

    def unit(n):
        return (n+31)//32

    cycles = unit(t*h)+2
    if kind == "encdec":
        params = (2*(D+h)+3)*h+1
        biases = 2*h+1
        macs = t*h*(2*(D+h)+1)
        cycles += unit(2*t*D*h)+1 + 2*t*(unit(h*h)+1+(h+7)//8)
        # Two Q10 projections per hop, decoder outputs and recurrent state.
        scratch = 5*t*h+h
    else:
        edges = max(t-1, 0)
        params = (D+2)*h+2+2*D+2*h*h
        biases = h+2
        macs = t*h*(D+1) + edges*(2*D+2*h*h+2*h)
        cycles += unit(t*D*h)+1+(t*h+7)//8
        if edges:
            cycles += unit(2*edges*D)+1+(edges+7)//8
            cycles += unit(2*edges*h*h)+1+unit(2*edges*h)+1+(t*h+7)//8
        # Store both Q10 messages per edge and one gate. A pipelined
        # accumulator can combine the two neighbors into the output vector.
        scratch = 2*t*h + edges*(1+4*h)
    return dict(macs=macs, cycles=cycles, rounds=cycles, image_bytes=params+biases+10+256+6,
                state_bytes=scratch, parameters=params)


def _image(model):
    cost(model.kind, model.hidden, 1)
    src = dict(w=15, out=127 if model.kind == "encdec" else 30,
               decoder=15, recur=127, transition=127, connect=15, forward=30, reverse=30)
    p = {}
    for name, a in model.params.items():
        x = np.asarray(a, dtype=np.float64)
        if name in ("b", "b1", "bias"):
            p[name] = np.rint(1024*x).clip(-32768, 32767).astype(np.int64)
        else:
            scale = max(1.e-8, float(np.abs(x).max()))/127
            p[name] = np.rint(x/scale).astype(np.int64)
            p["s"+name] = int(np.clip(round(scale*1024*4096/src[name]), 1, 65535))
    return p


def export(model, cut):
    p = _image(model)
    fields = [f"{model.kind} {model.hidden} {int(cut)} {p['sw']} {p['sout']}"]
    names, lookup = (("connect", "forward", "reverse"), SIG) if model.kind == "gnn" else (
        ("decoder", "recur", "transition"), TANH)
    parts = [p["w"], p["b"], p["out"], p["bias"], [p["s"+k] for k in names],
             p[names[0]], p["b1"], p[names[1]], p[names[2]], lookup]
    for v in parts:
        fields.append(" ".join(str(int(i)) for i in np.asarray(v).flat))
    return "\n".join(fields)+"\n"


def _address(u):
    return _div(u, 64).clip(-128, 127)+128


def _gnn(p, x, valid, u):
    v = _div(u*30, 1024).clip(0, 127)
    edge = valid[:, :-1] & valid[:, 1:] & (np.diff(x[:, :, 6], axis=1) == 1)
    pair = np.concatenate((x[:, :-1], x[:, 1:]), axis=-1)
    affine = (_dot(pair, p, "connect")+p["b1"]).clip(-32768, 32767)
    gate = SIG[_address(affine)]*edge
    send = _dot(v[:, :-1], p, "forward").clip(-32768, 32767)
    back = _dot(v[:, 1:], p, "reverse").clip(-32768, 32767)
    total = np.zeros_like(v)
    total[:, 1:] += gate[..., None]*send
    total[:, :-1] += gate[..., None]*back
    return _div(v*(127*1024)+30*total, 127*1024).clip(0, 127)


def _encdec(p, x, valid, u):
    decoder = (_dot(x, p, "decoder")+p["b1"]).clip(-32768, 32767)
    v = np.empty_like(u)
    hidden = np.zeros((len(u), u.shape[-1]), dtype=np.int64)
    for proj, matrix in ((u, "recur"), (decoder, "transition")):
        for i in range(x.shape[1]):
            r = _dot(hidden, p, matrix).clip(-32768, 32767)
            new = TANH[_address(proj[:, i]+r)]
            hidden = np.where(valid[:, i, None], new, hidden)
            if matrix == "transition":
                v[:, i] = hidden
    return v


def scores(model, x):
    x = np.asarray(x, dtype=np.int64)
    valid = np.any(x != 0, axis=-1)
    if np.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("path contains an internal hole")
    p = _image(model)
    u = (_dot(x, p, "w")+p["b"]).clip(-32768, 32767)
    fn = _gnn if model.kind == "gnn" else _encdec
    s = fn(p, x, valid, u)
    return np.where(valid, _dot(s, p, "out")+p["bias"], PAD).astype(np.int32)


def check(executable):
    """Exercise connected and disconnected edges, empty paths and padding."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import subprocess
    from retain_nets import train

    exe = Path(executable).resolve()
    rng = np.random.default_rng(811)
    total = 0
    with TemporaryDirectory(dir=exe.parent) as tmp:
        model_path = Path(tmp)/"image.txt"
        input_path = Path(tmp)/"paths.u8"
        for kind in KINDS:
            for h in (2, 4, 8):
                for t in (1, 4, 8):
                    x = rng.integers(0, 16, (512, t, D), dtype=np.uint8)
                    x[::2, :, 6] = np.arange(1, t+1)
                    x[:, 1:, :Q] = x[:, :1, :Q]
                    n = rng.integers(t+1, size=len(x))
                    n[:3] = t
                    x[0] = 15
                    x[1] = 1
                    x[np.arange(t)[None, :] >= n[:, None]] = 0
                    y = rng.integers(0, 2, x.shape[:2])
                    model = train(kind, h, x, y, np.ones_like(y), 811, 3, .01)
                    model_path.write_text(export(model, -123))
                    x.tofile(input_path)
                    run = subprocess.run([exe, model_path, input_path, str(t)],
                                         check=True, capture_output=True)
                    c = cost(kind, h, t)
                    assert c["parameters"] == sum(w.size for w in model.params.values())
                    assert list(map(int, run.stderr.split())) == [
                        c["macs"], c["cycles"], c["rounds"], -123]
                    cpp = np.frombuffer(run.stdout, "<i4").reshape(len(x), t)
                    np.testing.assert_array_equal(cpp, scores(model, x), err_msg=f"{kind} {h} {t}")
                    total += cpp.size
    print(total, "graph and encoder-decoder integer scores checked, including padding")


if __name__ == "__main__":
    import sys
    check(sys.argv[1])

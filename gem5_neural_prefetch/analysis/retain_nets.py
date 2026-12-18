"""Train hop scorers on a published, variable-length path.

The public interface takes four-bit features [queries, hops, 14]. All-zero
rows are padding. The estimator for each path starts fresh. Persistent state
lives in temporal memory. No label or following traversal enters inference.

Run this module to check directional derivatives on the new architectures.
"""
from math import ceil, sqrt

import numpy as np
import path_encoders as enc

D = enc.D
Q = 6
HEADS = {"cross": 1, "cross2": 2}
ADDED = (*HEADS, "tcn", "gnn", "encdec")
KINDS = (*enc.KINDS, *ADDED)
FIXED = ("mlp", "gru", *HEADS)


def _shapes(kind, h):
    p = dict(w=(D, h), b=(h,), out=(h,), bias=(1,))
    if kind in HEADS:
        if h % HEADS[kind]:
            raise ValueError("Hidden width must be divisible by the number of heads")
        p.update(query=(Q, h), key=(h, h))
    elif kind == "tcn":
        p.update(w=(2*D, h), second=(2*h, h), b1=(h,))
    elif kind == "gnn":
        p.update(connect=(2*D,), b1=(1,), forward=(h, h), reverse=(h, h))
    elif kind == "encdec":
        p.update(recur=(h, h), decoder=(D, h), b1=(h,), transition=(h, h))
    else:
        raise ValueError(kind)
    return p


def cost(kind, h, t):
    """Per invocation, same 32 MAC lanes and eight nonlinear lanes as path_encoders."""
    if kind in FIXED:
        from retain_export import cost as integer_cost
        c = integer_cost(kind, h, t)
        return {key: c[key] for key in ("macs", "parameters", "image_bytes", "state_bytes", "cycles")}
    if kind in enc.KINDS:
        return enc.cost(kind, h, t)
    shapes = _shapes(kind, h)
    params = sum(int(np.prod(v)) for v in shapes.values())
    biases = sum(v[0] for k, v in shapes.items() if k.startswith("b"))
    scales = 2*sum(not k.startswith("b") for k in shapes)
    tables = 0

    def dots(n):
        return ceil(n/32)

    def act(n):
        return ceil(n/8)

    # Every valid position produces one score.
    macs = t*h
    cycles = dots(t*h)+2
    if kind == "tcn":
        macs += 2*t*h*(D+h)
        cycles += dots(2*t*D*h) + dots(2*t*h*h) + 2*act(t*h)
        state = 2*t*h
    elif kind == "gnn":
        edges = t-1
        # Edge sigmoid, two vector messages and their weighted sums.
        macs += t*D*h + edges*(2*D + 2*h*h + 2*h)
        cycles += dots(t*D*h)+act(t*h) + dots(edges*2*D)+act(edges)
        cycles += dots(2*edges*h*h) + dots(2*edges*h) + act(t*h)
        state = 2*t*h + edges*(1 + 4*h)
        tables = 256
    else:
        # Both input projections can be computed before the first recurrent step.
        macs += 2*t*(D*h+h*h)
        cycles += dots(2*t*D*h) + 2*t*(dots(h*h)+act(h))
        state = 4*t*h+h
        tables = 256
    return dict(macs=macs, parameters=params, image_bytes=params+biases+scales+tables,
                state_bytes=state, cycles=cycles)


def _cross(p, x, v, valid, heads, quant):
    """One shared source query attends to the valid downstream hops.

    Context modulates each candidate independently. A common additive scalar
    would only shift the gate threshold and leave their order unchanged.
    """
    n, t, h = v.shape
    width = h//heads
    q = x[:, 0, :Q] @ p["query"]
    k = v @ p["key"]
    if quant:
        q, k = [enc._round(np.clip(a, -4, 127/32), 32, True) for a in (q, k)]
    q = q.reshape(n, 1, heads, width)
    k = k.reshape(n, t, heads, width)
    raw = (q*k).sum(-1)/sqrt(width)
    mask = valid[:, :, None]
    raw = np.where(mask, raw, -1e9)
    z = raw-raw.max(1, keepdims=True)
    if quant:
        z = enc._round(np.clip(z, -255/16, 0), 16, True)
    mass = enc._round(np.exp(z), 255, quant)*mask
    prob = enc._round(mass/np.maximum(1, mass.sum(1, keepdims=True)), 255, quant)
    parts = v.reshape(n, t, heads, width)
    context = enc._relu((prob[..., None]*parts).sum(1).reshape(n, 1, h), quant)
    state = enc._relu(v*(1+context), quant)
    return state, (q, k, prob, context)


def _cross_back(p, x, v, state, ds, tape, grad):
    n, t, h = v.shape
    q, k, prob, context = tape
    width = q.shape[-1]
    dy = ds*enc._slope(state)
    dc = (dy*v).sum(1, keepdims=True).reshape(q.shape)
    da = (dc*v.reshape(k.shape)).sum(-1)
    dz = prob*(da-(da*prob).sum(1, keepdims=True))/sqrt(width)
    dq = (dz[..., None]*k).sum(1).reshape(n, h)
    dk = (dz[..., None]*q).reshape(n*t, h)
    grad["query"] = x[:, 0, :Q].T @ dq
    grad["key"] = v.reshape(n*t, h).T @ dk
    values = (prob[..., None]*dc).reshape(n, t, h)
    return dy*(1+context) + values + (dk @ p["key"].T).reshape(n, t, h)


def _messages(p, x, v, valid, quant):
    # Only consecutive hops in the verified chain can exchange messages.
    # Feature 6 contains the one-based hop index, scaled like other inputs.
    adjacent = np.rint(15*np.diff(x[:, :, 6], axis=1)) == 1
    edges = adjacent & valid[:, :-1] & valid[:, 1:]
    pair = np.concatenate((x[:, :-1], x[:, 1:]), axis=2)
    strength = enc._lookup(pair @ p["connect"] + p["b1"], False, quant)*edges
    forward = v[:, :-1] @ p["forward"]
    reverse = v[:, 1:] @ p["reverse"]
    if quant:
        forward, reverse = [enc._round(np.clip(a, -32, 32767/1024), 1024, True)
                            for a in (forward, reverse)]
    total = v.copy()
    total[:, 1:] += strength[..., None]*forward
    total[:, :-1] += strength[..., None]*reverse
    return enc._relu(total, quant), (pair, strength, forward, reverse)


def _message_back(p, v, state, ds, tape, grad):
    h = v.shape[-1]
    pair, strength, forward, reverse = tape
    dy = ds*enc._slope(state)
    dsig = (dy[:, 1:]*forward + dy[:, :-1]*reverse).sum(-1)*strength*(1-strength)
    grad["connect"] = pair.reshape(-1, 2*D).T @ dsig.ravel()
    grad["b1"] = dsig.sum().reshape(1)
    dv = dy.copy()
    for name, src, dst in (("forward", slice(None, -1), slice(1, None)),
                           ("reverse", slice(1, None), slice(None, -1))):
        d = dy[:, dst]*strength[..., None]
        grad[name] = v[:, src].reshape(-1, h).T @ d.reshape(-1, h)
        dv[:, src] += d @ p[name].T
    return dv


def _lagged(x, lag):
    y = np.zeros_like(x)
    y[:, lag:] = x[:, :-lag]
    return np.concatenate((x, y), axis=2)


def _decode(p, x, valid, quant):
    # A full pass reads only the already-published path. A second RNN with
    # distinct parameters starts at its final state and predicts each hop.
    encoded, tape = enc._recurrent("rnn", p, x, valid, quant)
    state = np.empty_like(encoded)
    prev = encoded[:, -1]
    u = x @ p["decoder"] + p["b1"]
    for i in range(x.shape[1]):
        new = enc._lookup(u[:, i] + prev @ p["transition"], True, quant)
        prev = state[:, i] = np.where(valid[:, i, None], new, prev)
    return state, (encoded, tape)


def _decoder_back(p, x, valid, state, ds, tape, grad):
    encoded, hist = tape
    carry = np.zeros_like(state[:, 0])
    grad["transition"] = np.zeros_like(p["transition"])
    du = np.empty_like(state)
    for i in range(state.shape[1]-1, -1, -1):
        keep = valid[:, i, None]
        prior = state[:, i-1] if i else encoded[:, -1]
        total = ds[:, i]+carry
        d = du[:, i] = total*keep*(1-state[:, i]**2)
        grad["transition"] += prior.T @ d
        carry = total*(~keep)+d @ p["transition"].T
    grad["decoder"] = x.reshape(-1, D).T @ du.reshape(-1, state.shape[-1])
    grad["b1"] = du.sum((0, 1))
    seed = np.zeros_like(encoded)
    seed[:, -1] = carry
    result, grad["recur"] = enc._recurrent_backward("rnn", p, seed, valid, hist)
    return result

def _pass(kind, p, x, valid, quant=False, labels=None, weight=None):
    h = p["out"].size
    data = x
    if kind == "encdec":
        state, tape = _decode(p, x, valid, quant)
    else:
        if kind == "tcn":
            data = _lagged(x, 1)
        v = enc._relu(enc._project(p, data, quant), quant)*valid[..., None]
        if kind in HEADS:
            state, tape = _cross(p, x, v, valid, HEADS[kind], quant)
        elif kind == "gnn":
            state, tape = _messages(p, x, v, valid, quant)
        else:
            # Kernel size two at dilations one and two, zero left padding.
            tape = _lagged(v, 2)
            state = enc._relu(tape @ p["second"] + p["b1"], quant)

    z = state @ p["out"] + p["bias"]
    if labels is None:
        return np.where(valid, z, -np.inf)
    dz = (enc._lookup(z, False, False)-labels)*weight
    grad = dict(out=state.reshape(-1, h).T @ dz.ravel(), bias=dz.sum().reshape(1))
    ds = dz[..., None]*p["out"]
    if kind == "encdec":
        du = _decoder_back(p, x, valid, state, ds, tape, grad)
    else:
        if kind in HEADS:
            dv = _cross_back(p, x, v, state, ds, tape, grad)
        elif kind == "gnn":
            dv = _message_back(p, v, state, ds, tape, grad)
        else:
            dy = ds*enc._slope(state)
            grad["second"] = tape.reshape(-1, 2*h).T @ dy.reshape(-1, h)
            grad["b1"] = dy.sum((0, 1))
            prev = dy @ p["second"].T
            dv = prev[:, :, :h].copy()
            dv[:, :-2] += prev[:, 2:, h:]
        du = dv*enc._slope(v)
    grad["w"] = data.reshape(-1, data.shape[-1]).T @ du.reshape(-1, h)
    grad["b"] = du.sum((0, 1))
    return grad


def train(kind, h, x, y, weights, seed, steps, lr):
    """Full-batch Adam with the same loss normalization as the eight earlier models."""
    data = np.asarray(x, dtype=np.float32)/15
    if kind in enc.KINDS:
        return enc.fit(kind, h, data, y, weights, seed, steps, lr)
    valid = np.any(data != 0, axis=2)
    wt = np.asarray(weights, dtype=np.float32)*valid
    if wt.sum() <= 0:
        raise ValueError("No weighted training positions")
    wt /= wt.sum()
    target = np.asarray(y, dtype=np.float32)
    rng = np.random.default_rng(seed)
    p = {}
    for key, shape in _shapes(kind, h).items():
        if key.startswith("b"):
            p[key] = np.zeros(shape, dtype=np.float32)
        else:
            gain = 2 if key == "w" and kind != "encdec" else 1
            p[key] = rng.normal(0, sqrt(gain/shape[0]), shape).astype(np.float32)
    m, v = [{k: np.zeros_like(a) for k, a in p.items()} for _ in range(2)]
    for step in range(1, steps+1):
        grad = _pass(kind, p, data, valid, labels=target, weight=wt)
        for k, param in p.items():
            m[k] *= .9
            m[k] += .1*grad[k]
            v[k] *= .999
            v[k] += .001*grad[k]**2
            param -= lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
    return enc.Model(kind, h, p)


def predict(model, x):
    """Scores as logits. Supported live families use the integer export exactly."""
    if len(x) == 0:
        return np.empty(x.shape[:2], dtype=np.float32)
    valid = np.any(x != 0, axis=-1)
    if model.kind in FIXED:
        from retain_export import scores
        return np.where(valid, scores(model, x)/1024., -np.inf)
    data = np.asarray(x, dtype=np.float32)/15
    if model.kind in enc.KINDS:
        return enc.logits(model, data)
    p = {}
    for k, a in model.params.items():
        if k.startswith("b"):
            p[k] = enc._round(np.clip(a, -32, 32767/1024), 1024, True)
        else:
            scale = max(abs(a).max(), 1e-8)/127
            p[k] = np.rint(a/scale)*scale
    return _pass(model.kind, p, data, valid, quant=True)


def check(kind):
    """Numerical derivatives for all trainable tensors, including masked rows."""
    rng = np.random.default_rng(11)
    x = rng.uniform(.1, .9, (5, 4, D))
    x[:, :, 6] = (2+np.arange(4))/15
    x[:, :, :Q] = x[:, :1, :Q]
    x[1, 2:] = 0
    x[2] = 0
    x[3, -1, 6] += 1/15
    valid = np.any(x != 0, axis=2)
    y = rng.integers(2, size=valid.shape)
    wt = valid*rng.uniform(.2, 1., size=valid.shape)
    p = {k: rng.normal(0, .2, shape) for k, shape in _shapes(kind, 4).items()}
    grad = _pass(kind, p, x, valid, labels=y, weight=wt)
    assert grad.keys() == p.keys()

    def objective():
        z = _pass(kind, p, x, valid)[valid]
        return np.sum(wt[valid]*(np.logaddexp(0, z) - y[valid]*z))

    for k, w in p.items():
        assert w.shape == grad[k].shape
        d = rng.normal(size=w.shape)
        p[k] = w + d*1.e-6
        plus = objective()
        p[k] = w - d*1.e-6
        minus = objective()
        p[k] = w
        np.testing.assert_allclose((plus-minus)/2.e-6, np.sum(d*grad[k]),
                                   atol=1.e-7, rtol=1.e-4, err_msg=kind+" "+k)
    z = _pass(kind, p, x, valid, quant=True)
    assert np.all(np.isfinite(z[valid])) and np.all(np.isneginf(z[~valid]))


if __name__ == "__main__":
    for name in ADDED:
        check(name)
        print(name, "passed")

"""Small path encoders for offline comparisons on a published history snapshot.

X has shape [events, positions, 14]. All-zero vectors mark unavailable positions.
Y and weight have shape [events, positions]. Every model returns one binary logit
per position. No hidden state or activation is carried into another event.

Training uses full-batch Adam and weighted binary cross entropy. Inference rounds
weights, inputs and activations but performs rescaling in NumPy. These are
quantization estimates. The online simulator checks its own exported images.
"""
from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np


KINDS = ("mlp", "cnn", "resnet", "rnn", "gru", "lstm", "attention1", "attention2")
GATES = {"rnn": 1, "gru": 3, "lstm": 4}
HEADS = {"attention1": 1, "attention2": 2}
D = 14
CLIP = 127/30


@dataclass
class Model:
    kind: str
    hidden: int
    params: dict


def _shapes(kind, h):
    if kind not in KINDS or h < 1 or h % HEADS.get(kind, 1):
        raise ValueError((kind, h))
    gates = GATES.get(kind, 1)
    widths = dict(w=(3*D if kind == "cnn" else D, gates*h), b=(gates*h,),
                  out=(h,), bias=(1,))
    if kind in GATES:
        widths["recur"] = (h, gates*h)
    elif kind == "resnet":
        widths.update(first=(h, h), second=(h, h), b1=(h,), b2=(h,))
    elif kind in HEADS:
        widths.update(qk=(h, 2*h), read=(h,))
    return widths


def cost(kind, hidden, length):
    """Isolated rank latency for a 32-lane engine, no gate or lookup.

    Charge one cycle per 32 parallel MACs per stage and a cycle for each
    activation or reduction stage. Independent vector activations share 8
    lanes. Recurrent states serialize across positions. Attention streams a
    row at a time through one exp LUT and an eight-cycle reciprocal unit.
    State bytes cover hidden scratch for one invocation, excluding the shared
    input snapshot, final scores and arithmetic registers. Image bytes cover
    signed byte weights, two-byte biases, scales and nonlinearity tables.
    """
    h, t = hidden, length
    shapes = _shapes(kind, h)
    params = sum(int(np.prod(shape)) for shape in shapes.values())
    biases = sum(shape[0] for k, shape in shapes.items() if k.startswith("b"))
    tables = 0

    def rounds(n):
        return ceil(n/32)

    # Decoder outputs are independent once the hidden states are ready.
    macs = t*(params-biases)
    # Include output reduction and a registered score, matching the live MLP.
    cycles = rounds(t*h)+2
    state = t*h
    if kind in GATES:
        g = GATES[kind]
        # Keep the input term in 16-bit accumulators until the recurrent term
        # arrives. Hold one hidden vector and a 16-bit LSTM cell between steps.
        state = 2*t*g*h+h+(2*h if kind == "lstm" else 0)
        cycles += rounds(t*D*g*h)
        r = rounds(h*h*g)
        f = ceil(h/8)
        if kind == "rnn":
            cycles += t*(r+f)
        elif kind == "gru":
            # r * Uh, then n + z * (prev - n).
            macs += t*2*h
            cycles += t*(r+ceil(2*h/8)+rounds(h)+f+rounds(h))
        else:
            # c = f * prev_c + i * n, h = o * tanh(c).
            macs += t*3*h
            cycles += t*(r+ceil(4*h/8)+rounds(2*h)+f+rounds(h))
        tables = 256*(1 if kind == "rnn" else 2)
    else:
        cycles += rounds(t*shapes["w"][0]*h)+ceil(t*h/8)
        if kind == "resnet":
            cycles += 2*(rounds(t*h*h)+ceil(t*h/8))
            state += t*h
        elif kind in HEADS:
            heads = HEADS[kind]
            macs += 2*t*t*h
            cycles += rounds(2*t*h*h) + rounds(t*h)
            # QK, peak, LUT and normalization, weighted sum over V.
            cycles += heads*t*(2*rounds(t*(h//heads))+1+t+8)
            state += 2*t*h+h+3*t
            tables = 256
    scales = 2*sum(not k.startswith("b") for k in shapes)
    return dict(macs=macs, parameters=params, state_bytes=state, cycles=cycles,
                image_bytes=params+biases+scales+tables)


def _tokens(kind, x):
    if kind != "cnn":
        return x
    padded = np.pad(x, ((0, 0), (1, 1), (0, 0)))
    return np.concatenate((padded[:, :-2], x, padded[:, 2:]), axis=-1)


def _round(a, scale, quant):
    return np.rint(a*scale)/scale if quant else a


def _relu(a, quant):
    return _round(np.clip(a, 0, CLIP), 30, quant)


def _slope(a):
    return (a > 0) & (a < CLIP)


def _lookup(a, tanh, quant):
    if quant:
        a = _round(np.clip(a, -8, 127/16), 16, True)
    v = np.tanh(a) if tanh else 1/(1+np.exp(-np.clip(a, -30, 30)))
    return _round(v, 127, quant)


def _project(p, x, quant):
    n, t, d = x.shape
    u = x.reshape(n*t, d) @ p["w"] + p["b"]
    return u.reshape(n, t, -1)


def _recurrent(kind, p, x, valid, quant):
    n, t = valid.shape
    h = p["out"].size
    u = _project(p, x, quant)
    s = np.zeros((n, h), dtype=x.dtype)
    cell = np.zeros_like(s)
    states = np.empty((n, t, h), dtype=x.dtype)
    record = []
    for i in range(t):
        keep = valid[:, i, None]
        prev = s
        r = prev @ p["recur"]
        a = u[:, i]+r
        if kind == "rnn":
            new = _lookup(a, True, quant)
            record.append((prev, new))
        elif kind == "gru":
            z, reset = np.split(_lookup(a[:, :2*h], False, quant), 2, axis=1)
            rh = r[:, 2*h:]
            candidate = _lookup(u[:, i, 2*h:]+reset*rh, True, quant)
            new = _round(candidate + z*(prev-candidate), 127, quant)
            record.append((prev, new, z, reset, rh, candidate))
        else:
            f, ins, out = np.split(_lookup(a[:, :3*h], False, quant), 3, axis=1)
            candidate = _lookup(a[:, 3*h:], True, quant)
            prior = cell
            cell = np.where(keep, f*prior+ins*candidate, prior)
            if quant:
                cell = _round(np.clip(cell, -32, 32767/1024), 1024, True)
            act = _lookup(cell, True, quant)
            new = _round(out*act, 127, quant)
            record.append((prev, new, f, ins, out, candidate, prior, act))
        s = np.where(keep, new, prev)
        states[:, i] = s
    return states, record


def _recurrent_backward(kind, p, ds, valid, record):
    n, t, h = ds.shape
    du = np.empty((n, t, h*GATES[kind]), dtype=ds.dtype)
    dr = np.zeros_like(p["recur"])
    carry = np.zeros((n, h), dtype=ds.dtype)
    dc = np.zeros_like(carry)
    for i in reversed(range(t)):
        valid_step = valid[:, i, None]
        prev, new, *rest = record[i]
        total = ds[:, i] + carry
        d = total*valid_step
        carry = total*(~valid_step)
        if kind == "rnn":
            term = du[:, i] = d*(1-new*new)
        elif kind == "gru":
            z, reset, rh, candidate = rest
            dz = d*(prev-candidate)*z*(1-z)
            dn = d*(1-z)*(1-candidate*candidate)
            dg = dn*rh*reset*(1-reset)
            du[:, i] = np.concatenate((dz, dg, dn), axis=1)
            term = np.concatenate((dz, dg, dn*reset), axis=1)
            carry += d*z
        else:
            f, ins, out, candidate, prior, act = rest
            grad = dc*valid_step + d*out*(1-act*act)
            df = grad*prior*f*(1-f)
            di = grad*candidate*ins*(1-ins)
            do = d*act*out*(1-out)
            dn = grad*ins*(1-candidate*candidate)
            dc = np.where(valid_step, grad*f, dc)
            term = du[:, i] = np.concatenate((df, di, do, dn), axis=1)
        dr += prev.T @ term
        carry += term @ p["recur"].T
    return du, dr


def _attention(p, k, valid, heads, quant):
    # Every key belongs to a path that retired before this query. A masked
    # key contributes nothing, even when the entire snapshot is empty.
    n, t, h = k.shape
    width = h//heads
    qk = k.reshape(n*t, h) @ p["qk"]
    if quant:
        qk = _round(np.clip(qk, -4, 127/32), 32, True)
    q, key = qk.reshape(n, t, 2, heads, width).transpose(2, 0, 3, 1, 4)
    v = k.reshape(n, t, heads, width).transpose(0, 2, 1, 3)
    raw = (q @ key.swapaxes(-1, -2))/sqrt(width)
    mask = valid[:, None, None, :]
    raw = np.where(mask, raw, -1e9)
    z = raw-raw.max(-1, keepdims=True)
    if quant:
        z = _round(np.clip(z, -255/16, 0), 16, True)
    mass = _round(np.exp(z), 255, quant)*mask
    prob = _round(mass/np.maximum(1, mass.sum(-1, keepdims=True)), 255, quant)
    context = (prob @ v).transpose(0, 2, 1, 3).reshape(n, t, h)
    return _relu(context, quant), (q, key, v, prob)


def _attention_backward(p, k, dc, record):
    n, t, h = k.shape
    q, key, v, prob = record
    heads, width = q.shape[1], q.shape[3]
    g = dc.reshape(n, t, heads, width).transpose(0, 2, 1, 3)
    dv = prob.swapaxes(-1, -2) @ g
    da = g @ v.swapaxes(-1, -2)
    dz = prob*(da-(da*prob).sum(-1, keepdims=True))/sqrt(width)
    dq, dk = dz @ key, dz.swapaxes(-1, -2) @ q
    dproj = np.stack((dq, dk), axis=1).transpose(0, 3, 1, 2, 4).reshape(n*t, 2*h)
    grad = k.reshape(n*t, h).T @ dproj
    dx = (dproj @ p["qk"].T).reshape(n, t, h)
    return dx+dv.transpose(0, 2, 1, 3).reshape(n, t, h), grad


def _pass(kind, p, x, valid, quant=False, labels=None, weight=None):
    n, t, d = x.shape
    h = p["out"].size
    if kind in GATES:
        state, record = _recurrent(kind, p, x, valid, quant)
    else:
        encoded = _relu(_project(p, x, quant), quant)
        state = encoded
        if kind == "resnet":
            residual = _relu(encoded @ p["first"] + p["b1"], quant)
            state = _relu(encoded + residual @ p["second"] + p["b2"], quant)
        elif kind in HEADS:
            ctx, record = _attention(p, encoded, valid, HEADS[kind], quant)

    z = state @ p["out"] + p["bias"]
    if kind in HEADS:
        z += ctx @ p["read"]
    if labels is None:
        return np.where(valid, z, -np.inf)

    dz = (_lookup(z, False, False) - labels)*weight
    grads = dict(out=state.reshape(n*t, h).T @ dz.ravel(), bias=dz.sum(keepdims=True).reshape(1))
    ds = dz[:, :, None]*p["out"]
    if kind in GATES:
        du, grads["recur"] = _recurrent_backward(kind, p, ds, valid, record)
    else:
        if kind == "resnet":
            ds *= _slope(state)
            grads["second"] = residual.reshape(n*t, h).T @ ds.reshape(n*t, h)
            grads["b2"] = ds.sum((0, 1))
            dr = (ds @ p["second"].T)*_slope(residual)
            grads["first"] = encoded.reshape(n*t, h).T @ dr.reshape(n*t, h)
            grads["b1"] = dr.sum((0, 1))
            ds += dr @ p["first"].T
        elif kind in HEADS:
            grads["read"] = ctx.reshape(n*t, h).T @ dz.ravel()
            grad, grads["qk"] = _attention_backward(p, encoded, dz[:, :, None]*p["read"], record)
            ds += grad
        du = ds*_slope(encoded)
    grads["w"] = x.reshape(n*t, d).T @ du.reshape(n*t, -1)
    grads["b"] = du.sum((0, 1))
    return grads


def fit(kind, hidden, x, y, weight, seed, epochs, lr):
    """Fit one candidate model. Weight controls loss, never the input mask."""
    x = np.asarray(x, dtype=np.float32)
    valid = np.any(x != 0, axis=-1)
    weight = np.asarray(weight, dtype=np.float32)*valid
    if weight.sum() <= 0:
        raise ValueError("At least one training position needs positive weight")
    weight /= weight.sum()
    labels = np.asarray(y, dtype=np.float32)
    data = _tokens(kind, x)
    rng = np.random.default_rng(seed)
    p = {}
    for name, shape in _shapes(kind, hidden).items():
        if name.startswith("b"):
            p[name] = np.zeros(shape, dtype=np.float32)
        else:
            gain = 2 if name == "w" and kind not in GATES else 1
            p[name] = rng.normal(0, sqrt(gain/shape[0]), shape).astype(np.float32)
    if kind == "lstm":
        p["b"][:hidden] = 1  # forget bias
    m, v = [{key: np.zeros_like(a) for key, a in p.items()} for _ in range(2)]
    for step in range(1, epochs+1):
        grad = _pass(kind, p, data, valid, labels=labels, weight=weight)
        for k, param in p.items():
            m[k] *= .9
            m[k] += .1*grad[k]
            v[k] *= .999
            v[k] += .001*grad[k]**2
            param -= lr*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
    return Model(kind, hidden, p)


def logits(model, x, quantized=True):
    """Fake-quantized inference with learned tensor scales and fixed activation ranges."""
    x = np.asarray(x, dtype=np.float32)
    valid = np.any(x != 0, axis=-1)
    if len(x) == 0:
        return np.empty(x.shape[:2], dtype=np.float32)
    p = model.params
    if quantized:
        x = _round(x, 15, True)
        p = {}
        for k, a in model.params.items():
            if k.startswith("b"):
                p[k] = _round(np.clip(a, -32, 32767/1024), 1024, True)
            else:
                scale = max(abs(a).max(), 1e-8)/127
                p[k] = np.rint(a/scale)*scale
    return _pass(model.kind, p, _tokens(model.kind, x), valid, quantized)

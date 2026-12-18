"""Train causal event encoders and export the integer tline::Net image.

Each BPTT sequence is ordered oldest to newest. x and c are floats in [0,1]
with axes [batch, time, 16] and [batch, time, 4, 8]. Predecessor ages e
have shape [batch, time, 2]. The C++ engine consumes unsigned nibbles
before normalization and emits four signed Q12 logits per timeline event.
"""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


KINDS = ("self", "self2", "cross", "gru", "lstm", "tcn", "tgnn", "mlp")
ATTENTION = ("self", "self2", "cross")
GATED = ("lstm", "gru")


def _validate(kind, h, t):
    if kind not in KINDS or h not in (2, 4, 8) or t not in (4, 8, 16):
        raise ValueError((kind, h, t))


def cost(kind, width, history):
    """Worst-case reservation for one update and one four-way readout.

    The ledger describes one deployed configuration. The scratch estimate
    charges a complete input record (packed), 32-bit affine accumulators,
    output logits and hidden temporaries. Attention reuses a single scratch
    buffer for each head and query.
    """
    h, t = width, history
    _validate(kind, h, t)
    def mac(n):
        return (n+31)//32
    def act8(n):
        return (n+7)//8
    layers = t.bit_length()-1
    g = {"gru": 3, "lstm": 4}.get(kind, 1)
    heads = 2 if kind=="self2" else 1
    work = 16*h*g+4*9*h
    latency = 1+mac(16*h*g)+mac(4*8*h)+act8(4*h)+mac(4*h)+2
    # 8-bit weights, 16-bit biases. Signed tanh ROM, then conditional ROMs.
    params = 16*h*g+g*h+8*h+h+1
    biases = g*h+1
    tables = 256
    state = 0
    # 26 bytes for x, c and two lags, four final int32 scores, 4 option
    # sums plus source sums, one hidden vector and a projected skip vector.
    scratch = 26+16+4*(4*h+g*h)+h+4*h
    if kind in GATED:
        params += g*h*h+g*h
        biases += g*h
        work += g*h*h+3*h
        latency += mac(g*h*h)
        state = h
        scratch += 4*g*h+g*h
        tables += 256
        if kind=="gru":
            latency += act8(2*h)+mac(h)+act8(h)+mac(2*h)
        else:
            latency += act8(4*h)+mac(2*h)+act8(h)+mac(h)
            state += 2*h
    else:
        latency += act8(h)
    if kind=="tcn":
        work += 2*layers*h*h
        latency += layers*(mac(2*h*h)+act8(h))
        params += 2*layers*h*h+layers*h
        biases += layers*h
        state = (t-1)*h+layers
        scratch += h
    if kind=="tgnn":
        work += 2*(h*h+h)
        latency += 2+mac(2*h*h)+mac(2*h)+act8(h)
        params += 2*h*h+2*t
        state = t*h+2
        scratch += 2*h*4
    if kind in ATTENTION:
        q = 4 if kind=="cross" else 1
        work += h*h+q*(2*h*h+2*t*h)
        latency += mac(h*h)+act8(h)
        latency += q*(mac(h*h)+act8(h)+mac(h*h)+
                      heads*(2*mac(t*h//heads)+2*t+8+act8(h//heads)))
        if kind=="cross":
            latency += act8(4*h)
        params += 3*h*h+heads*t
        state = 2*t*h+2
        tables += 256+2
        # Key, query, attention accumulator, one row of signed scores,
        # peak and norm. Exponential masses reuse the signed row.
        scratch += 6*h+2*t+4
    return dict(macs=work, cycles=latency, params=params,
                image_bytes=params+biases+tables+3, state_bytes=state,
                scratch_bytes=scratch)


class Net(nn.Module):
    def __init__(self, kind, width, history):
        super().__init__()
        _validate(kind, width, history)
        self.kind, self.width, self.history = kind, width, history
        self.heads = 2 if kind=="self2" else 1
        self.dim = width//self.heads
        self.layers = history.bit_length()-1
        self.option = nn.Linear(8, width, bias=False)
        self.output = nn.Linear(width, 1)
        if kind in GATED:
            cell = nn.GRU if kind=="gru" else nn.LSTM
            self.encoder = cell(16, width, batch_first=True)
        else:
            self.encoder = nn.Linear(16, width)
        if kind in ATTENTION:
            self.query = nn.Linear(width, width, bias=False)
            self.key = nn.Linear(width, width, bias=False)
            self.project = nn.Linear(width, width, bias=False)
            # j=0 means now for self-attention, one step ago for cross.
            self.relative = nn.Parameter(torch.zeros(self.heads, history))
        elif kind=="tcn":
            self.filter = nn.ModuleList([nn.Linear(2*width, width) for _ in range(self.layers)])
        elif kind=="tgnn":
            self.message = nn.Parameter(torch.empty(2, width, width))
            nn.init.uniform_(self.message, -1/math.sqrt(width), 1/math.sqrt(width))
            self.strength = nn.Parameter(torch.zeros(2, history))
        assert sum(p.numel() for p in self.parameters()) == cost(kind,width,history)["params"]

    def _attention(self, v, candidates):
        cross = self.kind=="cross"
        n, t, h = v.shape
        steps = min(self.history, t)
        # Neighbor columns are newest first. The cross read is taken
        # before insertion of the current value. The self read includes it.
        def window(samples):
            older = F.pad(samples,(0,0,steps-1+int(cross),0))
            block = older.unfold(1,steps,1)[:, :t].flip(-1)
            return block.reshape(n,t,self.heads,self.dim,steps)

        q = torch.tanh(candidates) if cross else v.unsqueeze(2)
        q = torch.tanh(self.query(q)).reshape(n,t,-1,self.heads,self.dim).transpose(2,3)
        k = window(torch.tanh(self.key(v)))
        values = window(v).transpose(-1,-2)
        score = (q@k)*(2/math.sqrt(self.dim))
        score = score+self.relative[:,:steps].reshape(1,1,self.heads,1,steps)
        valid = torch.arange(steps,device=v.device)[None,:]+int(cross) <= torch.arange(t,device=v.device)[:,None]
        valid = valid.reshape(1,t,1,1,steps)
        # The empty first cross read contributes zero.
        mass = score.masked_fill(~valid,-1.e4).softmax(-1)*valid
        context = (mass@values).transpose(2,3).reshape(n,t,-1,h)
        return self.project(context)

    def _graph(self, v, edges):
        n,t,h = v.shape
        time = torch.arange(t,device=v.device)[None,:,None]
        valid = (edges>=1) & (edges<=self.history) & (edges<=time)
        # Lag zero is absent. Drop neighbors outside this BPTT segment.
        lags = edges.clamp(1,self.history)
        scale = self.strength.sigmoid()[torch.arange(2,device=v.device),lags-1]*valid
        states = []
        for i in range(t):
            if i==0:
                z = torch.tanh(v[:,i])
            else:
                past = torch.stack(states[-self.history:],1)
                ix = (past.shape[1]-lags[:,i]).clamp(min=0)
                src = past.gather(1,ix[:,:,None].expand(-1,-1,h))
                msg = F.linear(src[:,0],self.message[0])*scale[:,i,0:1]
                msg = msg+F.linear(src[:,1],self.message[1])*scale[:,i,1:2]
                z = torch.tanh(v[:,i]+msg)
            states.append(z)
        return torch.stack(states,1)

    def forward(self,x,c,e):
        if self.kind in GATED:
            v,_ = self.encoder(x)
        else:
            v = torch.tanh(self.encoder(x))
            if self.kind=="tcn":
                for layer, weight in enumerate(self.filter):
                    delay = 1<<layer
                    earlier = F.pad(v,(0,0,delay,0))[:,:v.shape[1]]
                    v = torch.tanh(weight(torch.cat((v,earlier),-1)))
            if self.kind=="tgnn":
                v = self._graph(v,e)
        logits = v.unsqueeze(2)+self.option(c)
        if self.kind in ATTENTION:
            logits = logits+self._attention(v,logits)
        return self.output(torch.tanh(logits)).squeeze(-1)

    def export(self,path):
        # The simulator loads the tables as constants and evaluates only
        # fixed-point products, shifts and rounded integer division.
        h,t = self.width,self.history
        lines = [f"TLINE1 {self.kind} {h} {t}"]
        def encode(a,scale=64,lo=-128,hi=127):
            if isinstance(a,torch.Tensor):
                a=a.detach().cpu().numpy()
            w=np.asarray(a,dtype=np.float64)
            if not np.isfinite(w).all():
                raise ValueError("nonfinite timeline coefficient")
            image=np.clip(np.rint(w*scale),lo,hi).astype(np.int64)
            lines.append(" ".join(map(str,image.reshape(-1))))
        def bias(a):
            encode(a,4096,-32768,32767)
        if self.kind in GATED:
            encode(self.encoder.weight_ih_l0)
            bias(self.encoder.bias_ih_l0)
        else:
            encode(self.encoder.weight)
            bias(self.encoder.bias)
        encode(self.option.weight)
        encode(self.output.weight)
        bias(self.output.bias)
        if self.kind in ATTENTION:
            encode(self.query.weight)
            encode(self.key.weight)
            encode(self.project.weight)
            encode(self.relative,16)
            encode([2/math.sqrt(self.dim)],256,0,1024)
        elif self.kind in GATED:
            encode(self.encoder.weight_hh_l0)
            bias(self.encoder.bias_hh_l0)
        elif self.kind=="tcn":
            # For each dilation store the full current matrix, then the
            # delayed matrix, both in output-major order.
            for w in self.filter:
                encode(w.weight[:,:h])
                encode(w.weight[:,h:])
            for w in self.filter:
                bias(w.bias)
        elif self.kind=="tgnn":
            encode(self.message)
            encode(self.strength.sigmoid())
        x=np.arange(-128,128)/16
        encode(np.tanh(x))
        if self.kind in GATED:
            encode(1/(1+np.exp(-x)))
        if self.kind in ATTENTION:
            encode(np.exp(-np.arange(256)/16),255,0,255)
        Path(path).write_text("\n".join(lines)+"\n")


def _check(executable):
    """Exercise all shapes without depending on a benchmark or trained image."""
    from itertools import product
    from subprocess import run
    from tempfile import TemporaryDirectory

    torch.manual_seed(1001)
    rng = np.random.default_rng(0)
    steps = 257
    worst, total, count = 0., 0., 0
    with TemporaryDirectory(dir=Path(executable).parent) as d:
        path = Path(d)/"check.txt"

        def integer(records):
            p = run([executable,path], input=records.tobytes(),
                    capture_output=True, check=True)
            assert list(map(int,p.stderr.split())) == [ledger["macs"],ledger["cycles"]]
            return np.frombuffer(p.stdout,dtype="<i4").reshape(1,-1,4)

        for kind,h,t in product(KINDS,(2,4,8),(4,8,16)):
            net = Net(kind,h,t)
            ledger = cost(kind,h,t)
            # Test nonuniform ages and edge weights even before optimization.
            if kind in ATTENTION:
                nn.init.uniform_(net.relative,-1.,1.)
            if kind == "tgnn":
                nn.init.uniform_(net.strength,-1.,1.)
            samples = rng.integers(0,16,(1,steps,50),dtype=np.uint8)
            samples[:,:,48:] = rng.integers(0,17,(1,steps,2))
            data = torch.from_numpy(samples)
            x = data[:,:,:16].float()/15
            c = data[:,:,16:48].float().reshape(1,steps,4,8)/15
            e = data[:,:,48:].long()
            scores = net(x,c,e)
            scores.square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       for p in net.parameters()), (kind,h,t)
            with torch.no_grad():
                prefix = net(x[:,:120],c[:,:120],e[:,:120])
            torch.testing.assert_close(scores[:,:120],prefix,rtol=0,atol=1e-6)
            net.export(path)
            fixed = integer(samples)
            np.testing.assert_array_equal(fixed[:,:120],integer(samples[:,:120]))
            # Reordering a row's candidates must only permute that row's logits.
            swapped = samples.copy()
            swapped[:,:,16:48].reshape(1,steps,4,8)[:] = data[:,:,16:48].reshape(
                1,steps,4,8).flip(2).numpy()
            np.testing.assert_array_equal(fixed[:,:,::-1],integer(swapped))
            diff = np.abs(scores.detach().numpy()-fixed/4096)
            assert diff.max() < 0.2, (kind,h,t,diff.max())
            worst, total, count = max(worst,diff.max()), total+diff.sum(), count+diff.size
    print(f"{count} logits checked, mean absolute error {total/count:.6f}, max {worst:.6f}")


if __name__=="__main__":
    import sys
    _check(sys.argv[1])

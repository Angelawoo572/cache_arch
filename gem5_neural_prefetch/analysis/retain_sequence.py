"""Fixed-point export and replay for the RNN, LSTM and self-attention paths.

Use the same matrix scales, signed Q10 logits and table units as retain_export.
LSTM cells persist only within one path and use a signed Q10 register.
"""
from math import sqrt
import numpy as np

from retain_export import D, PAD, SIG, TANH, EXP, _dot, _div

KINDS=("rnn","lstm","attention1","attention2")
HEADS={"attention1":1,"attention2":2}


def cost(kind,h,t):
    """32 MAC lanes and eight nonlinear lanes. Reserve the full latency.

    The attention unit streams one query/head at a time, reusing an exp
    table and an eight-cycle reciprocal. RNN and LSTM positions serialize.
    The state estimate excludes the caller's snapshot, scores and ALU ports.
    """
    if kind not in KINDS or not 1<=h<=8 or h%HEADS.get(kind,1):
        raise ValueError((kind,h))
    def unit(n):
        return (n+31)//32
    if kind in HEADS:
        heads=HEADS[kind]
        params=(D+3)*h+2*h*h+1
        biases=h+1
        factors=5
        tables=256
        # V, Q, K, one reduced context and one row of 32-bit scores with
        # a byte for each mass and normalized probability.
        scratch=3*t*h+h+6*t
        macs=t*h*(D+2*h+2*t+2)
        token=unit(t*(h//heads))
        cycles=unit(t*D*h)+1+(t*h+7)//8+unit(2*t*h*h)+1
        cycles+=heads*t*(2*token+1+t+8+t+1)+unit(2*t*h)+2
    else:
        g=4 if kind=="lstm" else 1
        params=g*(D+h+1)*h+h+1
        biases=g*h+1
        factors=3
        tables=512 if kind=="lstm" else 256
        scratch=t*h+2*t*g*h+h+(2*h if kind=="lstm" else 0)
        macs=t*h*(g*(D+h)+1+(3 if kind=="lstm" else 0))
        one=unit(g*h*h)+1+(g*h+7)//8
        if kind=="lstm":
            one+=unit(2*h)+(h+7)//8+unit(h)
        cycles=unit(g*t*D*h)+1+t*one+unit(t*h)+2
    image=params+biases+2*factors+tables+6
    return dict(macs=macs,cycles=cycles,rounds=cycles,image_bytes=image,
                state_bytes=scratch,parameters=params)


def _image(model):
    cost(model.kind,model.hidden,1)
    src={"w":15,"out":30 if model.kind in HEADS else 127,
         "recur":127,"qk":30,"read":30}
    q={}
    for name,value in model.params.items():
        a=np.asarray(value,dtype=np.float64)
        if name in ("b","bias"):
            q[name]=np.rint(a*1024).clip(-32768,32767).astype(np.int64)
        else:
            scale=max(1e-8,float(np.max(np.abs(a))))/127
            q[name]=np.rint(a/scale).astype(np.int64)
            q["s"+name]=int(np.clip(round(scale*1024*4096/src[name]),1,65535))
    if model.kind in HEADS:
        q["inv"]=round(4096/sqrt(model.hidden//HEADS[model.kind]))
    return q


def export(model,cut):
    q=_image(model)
    header=f"{model.kind} {model.hidden} {int(cut)} {q['sw']} {q['sout']}"
    arrays=[q["w"],q["b"],q["out"],q["bias"]]
    if model.kind in HEADS:
        arrays.extend([q["sqk"],q["sread"],q["inv"],q["qk"],q["read"],EXP])
    else:
        arrays.extend([q["srecur"],q["recur"]])
        if model.kind=="lstm":
            arrays.append(SIG)
        arrays.append(TANH)
    lines=[" ".join(str(int(v)) for v in np.asarray(a).flat) for a in arrays]
    return "\n".join([header,*lines])+"\n"


def _recurrent(u,p,h,kind):
    def index(a):
        return _div(a,64).clip(-128,127)+128
    states=np.empty((*u.shape[:2],h),dtype=np.int64)
    prev=np.zeros((len(u),h),dtype=np.int64)
    cell=np.zeros_like(prev)
    for i in range(u.shape[1]):
        a=u[:,i]+_dot(prev,p,"recur").clip(-32768,32767)
        if kind=="rnn":
            prev=TANH[index(a)]
        else:
            f,add,emit=np.split(SIG[index(a[:,:3*h])],3,axis=1)
            candidate=TANH[index(a[:,3*h:])]
            # Round once after accumulating the two memory terms.
            cell=_div(f*cell*127+add*candidate*1024,127*127).clip(-32768,32767)
            prev=_div(emit*TANH[index(cell)],127)
        states[:,i]=prev
    return states


def _attention(v,p,heads,valid):
    n,t,h=v.shape
    if not t:
        return v
    width=h//heads
    projected=_div(_dot(v,p,"qk"),32).clip(-128,127)
    q,k=projected.reshape(n,t,2,heads,width).transpose(2,0,3,1,4)
    vals=v.reshape(n,t,heads,width).transpose(0,2,1,3)
    raw=q@k.swapaxes(-1,-2)
    mask=valid[:,None,None,:]
    peak=np.where(mask,raw,-1<<30).max(axis=-1,keepdims=True)
    index=_div((peak-raw)*p["inv"],1<<18).clip(0,255)
    mass=EXP[index]*mask
    prob=_div(255*mass,np.maximum(1,mass.sum(axis=-1,keepdims=True)))
    context=_div(prob@vals,255).clip(0,127)
    return context.transpose(0,2,1,3).reshape(n,t,h)


def scores(model,x):
    x=np.asarray(x,dtype=np.int64)
    valid=np.any(x!=0,axis=-1)
    if np.any(valid[:,1:] & ~valid[:,:-1]):
        raise ValueError("path contains an internal hole")
    p=_image(model)
    u=(_dot(x,p,"w")+p["b"]).clip(-32768,32767)
    if model.kind in HEADS:
        state=_div(30*u,1024).clip(0,127)
        ctx=_attention(state,p,HEADS[model.kind],valid)
        z=_dot(state,p,"out")+_dot(ctx,p,"read")
    else:
        state=_recurrent(u,p,model.hidden,model.kind)
        z=_dot(state,p,"out")
    return np.where(valid,z+p["bias"],PAD).astype(np.int32)


def check(executable):
    """Check exported weights, costs, dense prefix lengths and empty snapshots."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import subprocess
    from retain_nets import train

    exe=Path(executable).resolve()
    rng=np.random.default_rng(811)
    checked=0
    with TemporaryDirectory(dir=exe.parent) as folder:
        image=Path(folder)/"sequence.txt"
        data=Path(folder)/"paths.u8"
        for kind in KINDS:
            for h in (2,4,8):
                for t in (1,4,8):
                    x=rng.integers(0,16,(512,t,D),dtype=np.uint8)
                    size=rng.integers(t+1,size=len(x))
                    size[:3]=[t,t,0]
                    x[0]=15
                    x[1]=1
                    x[:,1:,:6]=x[:,:1,:6]
                    x[np.arange(t)[None,:]>=size[:,None]]=0
                    labels=rng.integers(2,size=x.shape[:2])
                    m=train(kind,h,x,labels,np.ones_like(labels),811,3,.01)
                    image.write_text(export(m,-123))
                    x.tofile(data)
                    run=subprocess.run([exe,image,data,str(t)],check=True,capture_output=True)
                    c=cost(kind,h,t)
                    assert list(map(int,run.stderr.split()))==[c[k] for k in
                            ("macs","cycles","rounds")]+[-123]
                    cpp=np.frombuffer(run.stdout,"<i4").reshape(len(x),t)
                    np.testing.assert_array_equal(cpp,scores(m,x),err_msg=f"{kind} {h} {t}")
                    checked+=cpp.size
    print(checked,"integer sequence scores checked, including padding")


if __name__=="__main__":
    import sys
    check(sys.argv[1])

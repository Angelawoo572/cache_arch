"""Packed integer paths shared by calibration and gem5.

Input is a dense prefix of 14-nibble tokens per event, then zero padding.
Weights use a per-matrix signed-byte scale. Q12 multipliers include each
input's scale (15 for tokens, 127 for GRU states, 30 for ReLU features).
Affine terms are signed Q10 values. Dynamic divisions round to nearest
with ties away from zero. Scores use 1/1024 logit units.
"""
from math import sqrt
import numpy as np

KINDS=("mlp","gru","cross","cross2")
D,Q=14,6
PAD=np.iinfo(np.int32).min
A=np.arange(-128,128)/16
SIG=np.rint(127/(1+np.exp(-A))).astype(np.int64)
TANH=np.rint(127*np.tanh(A)).astype(np.int64)
EXP=np.rint(255*np.exp(-np.arange(256)/16)).astype(np.int64)


def cost(kind,h,t):
    """32 MAC lanes with full reservation and eight activation lanes.

    Scratch includes an activation snapshot, GRU affine terms or attention
    keys, queries, contexts and one softmax row. Multi-read activation ROMs
    are counted once. Register wiring and the caller's input and score
    buffers are outside these counts.
    """
    if kind not in KINDS or not 1<=h<=8 or (kind=="cross2" and h%2):
        raise ValueError((kind,h))
    def unit(n):
        return (n+31)//32
    heads={"cross":1,"cross2":2}.get(kind,0)
    cycles=unit(t*h)+2
    scratch=t*h
    factors=2
    tables=0
    if kind=="gru":
        params=3*(D+h+1)*h+h+1
        biases=3*h+1
        macs=t*(3*(D+h)*h+3*h)
        one=unit(3*h*h)+1+(2*h+7)//8+unit(h)+(h+7)//8+unit(h)
        cycles+=unit(3*t*D*h)+1+t*one
        scratch+=6*t*h+h
        factors+=1
        tables=512
    else:
        params=(D+2)*h+1
        biases=h+1
        macs=t*(D+1)*h
        cycles+=unit(t*D*h)+1+(t*h+7)//8
        if heads:
            params+=Q*h+h*h
            macs+=Q*h+t*h*h+3*t*h
            cycles+=unit(Q*h)+1+unit(t*h*h)+1
            cycles+=heads*(2*unit(t*(h//heads))+1+t+8+t+1)+unit(t*h)+1
            scratch+=t*h+2*h+6*t
            factors+=3
            tables=256
    # Two bytes for kind and width, four for the signed threshold.
    image=params+biases+2*factors+tables+6
    return dict(macs=macs,cycles=cycles,rounds=cycles,image_bytes=image,
                state_bytes=scratch,parameters=params)


def _image(model):
    p=model.params
    h=model.hidden
    cost(model.kind,h,1)
    src={"w":15,"out":127 if model.kind=="gru" else 30,
         "query":15,"key":30,"recur":127}
    q={}
    for name,m in p.items():
        a=np.asarray(m,dtype=np.float64)
        if name in ("b","bias"):
            q[name]=np.rint(1024*a).clip(-32768,32767).astype(np.int64)
            continue
        scale=max(1e-8,float(np.max(np.abs(a))))/127
        q[name]=np.rint(a/scale).astype(np.int64)
        q["s"+name]=int(np.clip(round(scale*1024*4096/src[name]),1,65535))
    if model.kind.startswith("cross"):
        q["inv"]=round(4096/sqrt(h//(2 if model.kind=="cross2" else 1)))
    return q


def export(model,cut):
    q=_image(model)
    fields=[f"{model.kind} {model.hidden} {int(cut)} {q['sw']} {q['sout']}"]
    def append(*arrays):
        for value in arrays:
            fields.append(" ".join(str(int(a)) for a in np.asarray(value).flat))
    append(q["w"],q["b"],q["out"],q["bias"])
    if model.kind=="gru":
        append(q["srecur"],q["recur"],SIG,TANH)
    elif model.kind.startswith("cross"):
        append(q["squery"],q["skey"],q["inv"],q["query"],q["key"],EXP)
    return "\n".join(fields)+"\n"


def _div(x,d):
    return np.sign(x)*((np.abs(x)+d//2)//d)


def _dot(x,p,name):
    return _div((x @ p[name])*p["s"+name],4096)


def _gru(u,p,h):
    prev=np.zeros((len(u),h),dtype=np.int64)
    result=np.empty((*u.shape[:2],h),dtype=np.int64)
    def address(v):
        return _div(v,64).clip(-128,127)+128
    for i in range(u.shape[1]):
        r=_dot(prev,p,"recur").clip(-32768,32767)
        z,reset=np.split(SIG[address(u[:,i,:2*h]+r[:,:2*h])],2,axis=1)
        c=TANH[address(u[:,i,2*h:]+_div(reset*r[:,2*h:],127))]
        prev=c+_div(z*(prev-c),127)
        result[:,i]=prev
    return result


def _cross(x,p,valid,v,heads):
    # A single shared six-feature query attends to all valid position keys.
    n,t,h=v.shape
    if not t:
        return v
    width=h//heads
    q=_div(_dot(x[:,0,:Q],p,"query"),32).clip(-128,127).reshape(n,1,heads,width)
    key=_div(_dot(v,p,"key"),32).clip(-128,127).reshape(n,t,heads,width)
    raw=(q*key).sum(-1)
    peak=np.where(valid[:,:,None],raw,-1<<30).max(1,keepdims=True)
    index=_div((peak-raw)*p["inv"],1<<18).clip(0,255)
    mass=EXP[index]*valid[:,:,None]
    prob=_div(255*mass,np.maximum(1,mass.sum(1,keepdims=True)))
    ctx=_div((prob[...,None]*v.reshape(n,t,heads,width)).sum(1),255).clip(0,127)
    return (v+_div(v*ctx.reshape(n,1,h),30)).clip(0,127)


def scores(model,x):
    x=np.asarray(x,dtype=np.int64)
    valid=np.any(x!=0,axis=-1)
    if np.any(valid[:,1:] & ~valid[:,:-1]):
        raise ValueError("path contains an internal hole")
    p=_image(model)
    u=(_dot(x,p,"w")+p["b"]).clip(-32768,32767)
    if model.kind=="gru":
        s=_gru(u,p,model.hidden)
    else:
        s=_div(u*30,1024).clip(0,127)
        if model.kind.startswith("cross"):
            s=_cross(x,p,valid,s,2 if model.kind=="cross2" else 1)
    return np.where(valid,_dot(s,p,"out")+p["bias"],PAD).astype(np.int32)


def check(executable):
    """Compare every integer score and cost count on mixed-length snapshots."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import subprocess
    from retain_nets import train

    exe=Path(executable).resolve()
    rng=np.random.default_rng(811)
    total=0
    with TemporaryDirectory(dir=exe.parent) as tmp:
        model_path=Path(tmp)/"image.txt"
        input_path=Path(tmp)/"paths.u8"
        for kind in KINDS:
            for h in (2,4,8):
                for t in (1,4,8):
                    x=rng.integers(0,16,(512,t,D),dtype=np.uint8)
                    n=rng.integers(t+1,size=512)
                    n[:2]=t
                    x[0]=15
                    x[1]=1
                    x[np.arange(t)[None,:]>=n[:,None]]=0
                    x[:,1:,:Q]=np.where(np.arange(1,t)[None,:,None]<n[:,None,None],
                                       x[:,:1,:Q],0)
                    y=rng.integers(0,2,x.shape[:2])
                    m=train(kind,h,x,y,np.ones_like(y),811,3,.01)
                    model_path.write_text(export(m,-123))
                    x.tofile(input_path)
                    out=subprocess.run([exe,model_path,input_path,str(t)],
                                       check=True,capture_output=True)
                    c=cost(kind,h,t)
                    assert list(map(int,out.stderr.split()))==[c[k] for k in
                            ("macs","cycles","rounds")]+[-123]
                    cpp=np.frombuffer(out.stdout,"<i4").reshape(512,t)
                    np.testing.assert_array_equal(cpp,scores(m,x),err_msg=f"{kind} {h} {t}")
                    total+=cpp.size
    print(total,"scores checked across",len(KINDS),"families, including padding")


if __name__=="__main__":
    import sys
    check(sys.argv[1])

"""Additional integer path scorers for the live convolution and residual trials.

Inputs, output logits and affine rescaling use the same integer units as
retain_export. CNN sees three positions of a saved path. The two TCN taps
are spaced one hop apart in the input layer and two in the hidden layer.
"""
import numpy as np

from retain_export import D, PAD, _dot, _div

KINDS=("cnn","resnet","tcn")


def cost(kind,h,t):
    """Same fully reserved 32-lane array as retain_export, with eight activations per cycle."""
    if kind not in KINDS or not 1<=h<=8:
        raise ValueError((kind,h))
    def unit(n):
        return (n+31)//32
    taps={"cnn":3,"resnet":1,"tcn":2}[kind]
    layers={"cnn":1,"resnet":3,"tcn":2}[kind]
    weights=h*(taps*D+1+(0 if kind=="cnn" else 2*h))
    biases=layers*h+1
    params=weights+biases
    a=(t*h+7)//8
    cycles=unit(t*h)+2+unit(t*taps*D*h)+1+a
    if kind=="tcn":
        cycles+=unit(2*t*h*h)+1+a
    elif kind=="resnet":
        cycles+=2*(unit(t*h*h)+1+a)+a
    scratch=t*h*(1 if kind=="cnn" else 2)
    # One scale per hidden projection plus one for the output.
    image=weights+2*biases+2*(layers+1)+6
    return dict(macs=t*weights,cycles=cycles,rounds=cycles,image_bytes=image,
                state_bytes=scratch,parameters=params)


def _image(model):
    cost(model.kind,model.hidden,1)
    q={}
    for name,a in model.params.items():
        a=np.asarray(a,dtype=np.float64)
        if name.startswith("b"):
            q[name]=np.rint(a*1024).clip(-32768,32767).astype(np.int64)
        else:
            unit=15 if name=="w" else 30
            scale=max(1e-8,float(np.max(np.abs(a))))/127
            q[name]=np.rint(a/scale).astype(np.int64)
            q["s"+name]=int(np.clip(round(scale*1024*4096/unit),1,65535))
    return q


def export(model,cut):
    q=_image(model)
    header=f"{model.kind} {model.hidden} {int(cut)} {q['sw']} {q['sout']}"
    names=["w","b","out","bias"]
    if model.kind=="resnet":
        names+=["sfirst","ssecond","first","b1","second","b2"]
    elif model.kind=="tcn":
        names+=["ssecond","second","b1"]
    lines=[" ".join(str(int(v)) for v in np.asarray(q[name]).flat) for name in names]
    return "\n".join([header,*lines])+"\n"


def _lag(x,n):
    before=np.zeros_like(x)
    before[:,n:]=x[:,:-n]
    return np.concatenate((x,before),axis=-1)


def scores(model,x):
    x=np.asarray(x,dtype=np.int64)
    valid=np.any(x!=0,axis=-1)
    if np.any(valid[:,1:] & ~valid[:,:-1]):
        raise ValueError("path contains an internal hole")
    q=_image(model)
    def affine(data,w,b):
        return (_dot(data,q,w)+q[b]).clip(-32768,32767)
    def relu(y):
        return _div(y*30,1024).clip(0,127)

    if model.kind=="cnn":
        padded=np.pad(x,((0,0),(1,1),(0,0)))
        x=np.concatenate((padded[:,:-2],x,padded[:,2:]),axis=-1)
    elif model.kind=="tcn":
        x=_lag(x,1)
    v=relu(affine(x,"w","b"))*valid[...,None]
    if model.kind=="resnet":
        u=relu(affine(v,"first","b1"))
        v=_div(1024*v+30*affine(u,"second","b2"),1024).clip(0,127)
    elif model.kind=="tcn":
        v=relu(affine(_lag(v,2),"second","b1"))
    return np.where(valid,_dot(v,q,"out")+q["bias"],PAD).astype(np.int32)


def check(executable):
    """Exercise actual exported models, including empty rows and partial tails."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import subprocess
    from retain_nets import train

    rng=np.random.default_rng(811)
    exe=Path(executable).resolve()
    total=0
    with TemporaryDirectory(dir=exe.parent) as tmp:
        image=Path(tmp)/"extra.txt"
        data=Path(tmp)/"queries.u8"
        for kind in KINDS:
            for h in (2,4,8):
                for t in (1,4,8):
                    x=rng.integers(0,16,size=(512,t,D),dtype=np.uint8)
                    n=rng.integers(t+1,size=len(x))
                    n[:2]=t
                    x[0]=15
                    x[1]=1
                    x[:,1:,:6]=x[:,:1,:6]
                    x[np.arange(t)[None,:]>=n[:,None]]=0
                    labels=rng.integers(2,size=x.shape[:2])
                    m=train(kind,h,x,labels,np.ones_like(labels),811,3,.01)
                    image.write_text(export(m,-123))
                    x.tofile(data)
                    run=subprocess.run([exe,image,data,str(t)],check=True,capture_output=True)
                    c=cost(kind,h,t)
                    assert list(map(int,run.stderr.split()))==[c[k] for k in
                            ("macs","cycles","rounds")]+[-123]
                    cpp=np.frombuffer(run.stdout,"<i4").reshape(512,t)
                    np.testing.assert_array_equal(cpp,scores(m,x),err_msg=f"{kind} {h} {t}")
                    total+=cpp.size
    print(total,"extra integer scores checked, including padding")


if __name__=="__main__":
    import sys
    check(sys.argv[1])

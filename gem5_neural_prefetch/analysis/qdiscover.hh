// Causal stream and pointer evidence. No PCs, layouts or key slices supplied.
#pragma once
#include "qfield.hh"
#include "qgate.hh"
#include <algorithm>
#include <cstdint>
#include <array>

namespace qwalk {
using U=uint64_t;
using Byte=uint8_t;
inline unsigned bits(U x){return __builtin_popcountll(x);}
inline int8_t small(U x){return int8_t(std::min<U>(15,x));}
inline int8_t lg(U x){return x?small(64-__builtin_clzll(x)):0;}
constexpr unsigned Stages=24;
struct Evidence {
    U fixed=0,ones=0;
    Byte seen=0,word=0;
    void add(U key){
        if(!seen){fixed=~U(0);ones=key;}
        fixed&=~(ones^key);
        ones&=fixed;
        if(seen!=255)++seen;
    }
};
struct Offer {
    qfield::Tokens tokens{};
    std::array<Byte,4> word{};
    unsigned n=0;
};
struct Layer {
    std::array<Evidence,4> fields{};
    Byte n=0,last=0;
    bool overflow=false;
    void update(Byte w,U key){
        last=w;
        unsigned i=0;
        while(i<n && fields[i].word<w)++i;
        if(i==n || fields[i].word!=w){
            if(n==fields.size()){overflow=true;return;}
            for(unsigned j=n;j>i;--j)fields[j]=fields[j-1];
            fields[i]={};fields[i].word=w;++n;
        }
        fields[i].add(key);
    }
    unsigned support()const{
        unsigned s=255;
        for(unsigned i=0;i<n;++i)s=std::min<unsigned>(s,fields[i].seen);
        return n?s:0;
    }
    U mask()const{
        if(n<2 || overflow)return 0;
        U common=~U(0),diff=0;
        for(unsigned i=0;i<n;++i){
            common&=fields[i].fixed;
            diff|=fields[0].ones^fields[i].ones;
        }
        return common&diff;
    }
    Offer offer(U key,unsigned depth)const{
        Offer q;
        if(overflow || !n)return q;
        q.n=n;
        U selected=mask();
        unsigned fixed=bits(selected),k=0,compact=0;
        for(U b=selected;b && k<4;b&=b-1,++k)
            compact|=unsigned((key>>__builtin_ctzll(b))&1)<<k;
        for(unsigned i=0;i<n;++i){
            auto &f=fields[i];
            unsigned wrong=bits((key^f.ones)&selected),same=fixed-wrong;
            q.word[i]=f.word;
            q.tokens[i]={small(n),small(depth),small(compact&3),small(compact>>2),
                small(fixed),lg(support()),small(f.word),lg(f.seen),small(f.seen),
                small(same),small(wrong),small(fixed?15*same/fixed:0),
                small(f.word==last),0};
        }
        for(unsigned i=0;i<n;++i)
            for(unsigned j=0;j<n;++j)if(i!=j)
                q.tokens[i][13]=std::max(q.tokens[i][13],q.tokens[j][11]);
        return q;
    }
};
struct Segment {
    U line=0;
    std::array<U,3> value{};
    std::array<Byte,3> word{};
    unsigned n=0;
};
struct History {
    std::array<Layer,Stages> level{};
    struct Stream {U pc=0,va=0,delta=0;};
    std::array<Stream,16> streams{};
    unsigned hand=0;
    Segment prev{};
    U owner=0,root=0,key=0,serial=0,stride=0,at=0;
    U peak=0,interval=0,service=0,lastDepth=0,priorPeak=0,meanInterval=0;
    unsigned depth=0,stable=0;
    bool active=false;
    struct Anchor {U tag=0,line=0;};
    std::array<Anchor,256> anchors{};
    U prefix=0;
    unsigned jump=0,rows=0;
    unsigned slot(U k)const{
        U v=k&prefix;
        v^=v>>32;v^=v>>16;v^=v>>8;
        return unsigned(v)&(rows-1);
    }
    U start(U k,unsigned &d)const{
        d=0;
        if(rows && jump && prefix){
            const auto &a=anchors[slot(k)];
            if(a.line && a.tag==(k&prefix)){d=jump;return a.line;}
        }
        return root;
    }
    qgate::Input gate()const{
        const auto &r=level[0];
        return {lg(interval),lg(meanInterval),lg(service),lg(priorPeak),small(lastDepth),
                small(r.n),small(bits(r.mask())),lg(r.support()),lg(stable),
                lg(std::min(stride,U(0)-stride)),small(level[1].n),0};
    }
    bool ready()const{
        return stable>1 && root && level[0].mask() && level[1].mask() &&
               level[0].n>=2 && level[1].n>=2;
    }

    // Each offer uses history before its own observation is applied.
    template<class Begin,class Link>
    void observe(U now,U pc,U va,U value,unsigned width,U cost,Begin begin,Link link){
        auto p=std::find_if(streams.begin(),streams.end(),[&](const auto &x){return x.pc==pc;});
        auto &s=p==streams.end()?streams[hand++%streams.size()]:*p;
        U delta=va-s.va;
        bool aligned=width==8 && !(va&7);
        bool regular=aligned && s.pc==pc && delta && delta==s.delta &&
                     std::min(delta,U(0)-delta)<=4096;
        s={pc,va,s.pc==pc?delta:0};
        if(regular && (!active || pc==owner || !depth)){
            if(owner!=pc || stride!=delta){
                owner=pc;stride=delta;stable=0;root=0;prefix=0;
                for(auto &a:anchors)a={};
                for(auto &l:level)l={};
                interval=meanInterval=lastDepth=priorPeak=at=0;
            }else{
                interval=now-at;
                meanInterval=meanInterval?(7*meanInterval+interval)/8:interval;
                lastDepth=depth;priorPeak=peak;
            }
            at=now;service=cost;peak=0;prev={};key=value;
            depth=0;active=true;++serial;
            begin(*this);
            return;
        }
        if(!active)return;
        U line=va&~U(63);
        if(prev.line!=line){
            if(prev.line){
                int match=-1;
                for(unsigned i=0;i<prev.n;++i)
                    if((prev.value[i]&~U(63))==line){match=int(i);break;}
                if(match<0 || depth>=Stages){active=false;return;}
                if(!depth){
                    if(root==prev.line){if(stable<255)++stable;}
                    else{
                        if(root){
                            for(auto &l:level)l={};
                            for(auto &a:anchors)a={};
                            prefix=0;
                        }
                        root=prev.line;stable=1;
                    }
                }
                auto &r=level[depth];
                Byte w=prev.word[match];
                link(*this,w);
                r.update(w,key);
                ++depth;
                if(rows && depth==jump){
                    U m=0;
                    for(unsigned j=0;j<depth;++j){
                        if(!level[j].mask()){m=0;break;}
                        m|=level[j].mask();
                    }
                    if(m!=prefix){for(auto &a:anchors)a={};prefix=m;}
                    if(prefix)anchors[slot(key)]={key&prefix,line};
                }
            }
            prev={};prev.line=line;
        }
        if(aligned && prev.n<prev.value.size()){
            prev.word[prev.n]=(va&63)/8;
            prev.value[prev.n++]=value;
        }
        peak=std::max(peak,cost);
    }
};
} // namespace qwalk

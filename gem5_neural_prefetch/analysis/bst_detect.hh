// Learn a register-pivot comparison and whichever observed pointer it selects.
// Only the retire stream enters this detector. No operation names or layouts.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace cmpwalk {
using U=uint64_t;
using Byte=uint8_t;
constexpr U Sign=U(1)<<63;
inline U line(U x){return x&~U(63);}
struct Source {
    U seq=0,pc=0,value=0;
    unsigned reg=0;
    bool load=false;
};
struct Word {
    U seq=0,va=0,value=0;
    unsigned service=0;
    unsigned offset()const{return unsigned(va&63);}
};
struct Node {
    Source key{};
    Word pivot{};
    U at=0;
    std::array<Word,3> fields{};
    unsigned n=0;
};
struct Interval {
    U lo=0,hi=~U(0);
    bool has(U x)const{return x>=lo && x<=hi;}
    unsigned scale()const{return hi==lo?64:unsigned(__builtin_clzll(hi-lo));}
    void narrow(U x,U p){
        if(x<p)hi=std::min(hi,p-1);
        else if(x>p)lo=std::max(lo,p+1);
    }
};
struct Mapping {
    // One competing field hypothesis for each side of a comparison.
    Byte word[2]={},votes[2]={};
    void add(bool side,Byte offset){
        Byte &n=votes[side];
        if(!n)word[side]=offset;
        if(word[side]!=offset)--n;
        else if(n<255)++n;
    }
    unsigned support()const{return word[0]==word[1]?0:std::min(votes[0],votes[1]);}
    unsigned total()const{return unsigned(votes[0])+votes[1];}
};
struct Detector {
    std::array<Word,3> recent{};
    Node node{};
    Mapping relation[2]{};
    Interval bounds{};
    U root=0,flip=0,epoch=1;
    unsigned stable=0,depth=0,pivotOffset=0;
    bool ready(unsigned minimum)const{
        return stable>=2 && relation[bool(flip)].support()>=minimum;
    }
    void load(U seq,U addr,U value,unsigned width,unsigned service){
        if(width!=8 || addr%8)return;
        Word x{seq,addr,value,service};
        recent[2]=recent[1];recent[1]=recent[0];recent[0]=x;
        if(node.pivot.seq && line(addr)==line(node.pivot.va) && node.n<node.fields.size())
            node.fields[node.n++]=x;
    }
    template<class Begin,class Edge>
    void comparison(U now,const Source *src,unsigned n,Begin begin,Edge edge){
        if(n!=2 || !src[0].seq || !src[1].seq || src[0].seq==src[1].seq)return;
        // One operand comes from a recent aligned load. If both did, the
        // later scalar is the candidate pivot. Verify the role on the next edge.
        for(const auto &x:recent){
            if(!x.seq)continue;
            for(unsigned j=0;j<2;++j){
                if(x.seq!=src[j].seq || x.value!=src[j].value)continue;
                if(x.seq==node.pivot.seq)return;
                accept(Node{src[1-j],x,now},begin,edge);
                return;
            }
        }
    }

    template<class Begin,class Edge>
    void accept(const Node &next,Begin begin,Edge edge){
        const auto &k=next.key;
        if(k.seq!=node.key.seq){
            if(root!=line(next.pivot.va) || pivotOffset!=next.pivot.offset()){
                root=line(next.pivot.va);pivotOffset=next.pivot.offset();
                stable=0;relation[0]={};relation[1]={};++epoch;flip=0;
            }
            if(stable<255)++stable;
            depth=0;bounds={};
            begin(next);
        }else{
            const Word *link=nullptr;
            for(unsigned i=0;i<node.n;++i){
                const Word &f=node.fields[i];
                if(f.value && line(f.value)==line(next.pivot.va)){
                    if(link){link=nullptr;break;}
                    link=&f;
                }
            }
            if(!link || k.value==node.pivot.value ||
                    node.pivot.offset()!=next.pivot.offset() || depth==~0u){
                depth=~0u;node=next;return;
            }
            for(unsigned i=0;i<2;++i){
                U sign=i?Sign:0;
                relation[i].add((k.value^sign)>(node.pivot.value^sign),Byte(link->offset()));
            }
            U best=relation[1].total()>relation[0].total()?Sign:0;
            if(best!=flip){flip=best;++epoch;depth=~0u;node=next;return;}
            const U val=k.value^flip, pivot=node.pivot.value^flip;
            if(!bounds.has(pivot)){depth=~0u;node=next;return;}
            bounds.narrow(val,pivot);
            ++depth;
            edge(node,*link,next);
        }
        node=next;
    }
};
} // namespace cmpwalk

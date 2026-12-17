// Typed cross-attention. Both replay and the live adapter call the same step.
// Integers retain the actual operand and transform. Only features enter a dot product.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <stdexcept>
#include <string>

namespace typed_b {
using U=uint64_t;
using I=uint32_t;
using Byte=int8_t;
constexpr unsigned Features=8, Dim=4, History=16, Ring=32, Rows=32;
constexpr unsigned Transforms=3, Horizon=1024, Pending=8, Verify=4;
constexpr int Forms[]={0,1,2,3,-6,-5,-3};
using Vec=std::array<Byte,Features>;

inline U offset(U x,int shift) {
    return shift>=0 ? x<<shift : (x>>(-shift))<<(-shift-3);
}
inline U field(U x,unsigned w) {return w==8?x:x&((U(1)<<(8*w))-1);}
inline bool valid(unsigned w){return w==1||w==2||w==4||w==8;}
inline int bits(U x){return x?64-__builtin_clzll(x):0;}
inline int difference(U a,U b) {
    return a>=b?int(std::min<U>(32767,a-b)):-int(std::min<U>(32767,b-a));
}
struct Edge {
    U consumer=0,base=0;
    int stride=0,shift=0;
    I width=0,confidence=0,support=0,age=0,margin=0,lag=0,distance=0;
    U apply(U v) const {return base+offset(field(v,width),shift);}
    unsigned form() const {return shift<0?2:shift>0?1:0;}
};
struct Sample {
    U pc=0,va=0,value=0;
    I at=0,width=0,service=0,strength=0;
};
struct Context {
    U pc=0,va=0;
    I stamp=0,width=0,strength=0;
    int stride=0;
    void advance(U addr,I idx,I bytes){
        int d=difference(addr,va);
        if(width==bytes && d && std::abs(d)<32767){
            if(!strength || d==stride){
                stride=d;
                strength=std::min(strength+1,15u);
            }else --strength;
        }else strength=0;
        stamp=idx;va=addr;width=bytes;
    }
};
struct Hypothesis {
    U producer,root,value,base;
    int shift;
    unsigned width,lag;
    Vec key;
};
struct Offer {
    Vec q;
    Hypothesis keys[History];
    unsigned n=0;
    // Nearest producer lag breaks displacement ties.
    int geometric() const {
        int win=0;
        U best=UINT64_MAX;
        for(I j=0;j<n;j++){
            U v=keys[j].base;
            U d=std::min(v,U(0)-v);
            if(d<best){best=d;win=int(j);}
        }
        return win;
    }
};
struct Net {
    static constexpr I MaxHeads=4;
    struct Projection {
        Byte q[Features][Dim]{},k[Features][Dim]{},null[Dim]{};
    };
    struct Cost {I macs,ii,latency;};
    int d=0,cut=0;
    I heads=1;
    std::array<Projection,MaxHeads> weights{};
    std::array<uint8_t,128> lut{};

    void read(std::istream &in,bool multi){
        heads=1;
        if(multi){
            if(!(in>>heads) || (heads!=2 && heads!=4))
                throw std::runtime_error("bad producer head count");
            for(auto &entry:lut){
                unsigned x;
                if(!(in>>x) || x>255)throw std::runtime_error("bad producer exp table");
                entry=uint8_t(x);
            }
            if(!lut[0])throw std::runtime_error("empty producer exp peak");
        }
        auto weight=[&](){
            int x;
            if(!(in>>x) || x<-128 || x>127)
                throw std::runtime_error("bad producer weight");
            return Byte(x);
        };
        for(I h=0;h<heads;h++){
            auto &w=weights[h];
            for(auto m:{w.q,w.k})for(I j=0;j<Features;j++)
                for(int i=0;i<d;i++)m[j][i]=weight();
            for(int i=0;i<d;i++)w.null[i]=weight();
        }
    }

    // One query and n keys need projection. The learned null contributes
    // another dot product but its key is already in projection space.
    Cost cost(I n) const {
        if(!n)return {0,0,0};
        const I k=n+1,rank=k*d,project=rank*Features;
        I rounds=(project+31)/32+(rank+31)/32;
        if(heads>1){
            // Serialize heads. Peak tree, LUT startup and one read per score,
            // eleven parallel shift/subtract steps for Q10, then accumulate.
            rounds+=bits(n)+1+k+11+1;
        }
        const I ii=heads*rounds;
        return {heads*(project+rank),ii,ii+1};
    }

    int dot(const Vec &x,const Byte m[][Dim],int d0) const {
        int v=0;
        for(I j=0;j<Features;j++)v+=x[j]*m[j][d0];
        const int z=(v+16)>>5;
        // Archived single-head models use unsaturated projections.
        return heads==1?z:std::clamp(z,-127,127);
    }
    using Scores=std::array<int,History+1>;
    void logits(const Offer &f,const Projection &w,Scores &s) const {
        int z[Dim],none=0;
        for(int i=0;i<d;i++){
            z[i]=dot(f.q,w.q,i);
            none+=z[i]*w.null[i];
        }
        for(I j=0;j<f.n;j++){
            int value=0;
            for(int i=0;i<d;i++)value+=z[i]*dot(f.keys[j].key,w.k,i);
            s[j]=value;
        }
        s[f.n]=none;
    }
    int rank(const Offer &f,int &margin) const {
        if(!f.n){margin=0;return -1;}
        Scores score{};
        if(heads==1){
            logits(f,weights[0],score);
        }else{
            // Normalize over this offer's valid keys and null separately
            // for each head. Summing votes preserves one concrete operand.
            Scores s{};
            for(I h=0;h<heads;h++){
                logits(f,weights[h],s);
                const int peak=*std::max_element(s.begin(),s.begin()+f.n+1);
                int sum=0;
                for(I j=0;j<=f.n;j++){
                    s[j]=lut[std::min(127,(peak-s[j]+32)>>6)];
                    sum+=s[j];
                }
                for(I j=0;j<=f.n;j++)score[j]+=((s[j]<<10)+sum/2)/sum;
            }
        }
        const auto best=std::max_element(score.begin(),score.begin()+f.n);
        margin=*best-score[f.n];
        return margin>=cut?int(best-score.begin()):-1;
    }
};

struct Stream {
    std::array<Sample,Ring> ring{};
    std::array<Context,Rows> streams{};
    static I set(U pc){return ((pc^(pc>>5)^(pc>>11))&((Rows/4)-1))*4;}
    Context &find(U pc,I idx){
        unsigned start=set(pc);
        Context *slot=&streams[start];
        for(unsigned i=start;i<start+4;i++){
            auto &r=streams[i];
            if(r.pc==pc)return r;
            if(!r.pc || idx-r.stamp>idx-slot->stamp)slot=&r;
        }
        *slot={};slot->pc=pc;
        return *slot;
    }
    // All forms must explain the current address exactly. A free base needs
    // two distinct observations with identical load separation and transform.
    void generate(const Context &c,I at,I idx,U va,I width,I service,I flags,
                  unsigned h,bool pointers,Offer &f) const {
        f.n=0;
        if(!valid(width))return;
        bool pair=c.width==width && idx-c.stamp<=Ring-History && va!=c.va;
        f.q={32,Byte(4*width),Byte((va&63)>>1),Byte(std::min(32,2*bits(service))),
             Byte(flags&3?32:0),Byte(2*c.strength),Byte(pair?32:0),
             Byte(pair?2*bits(std::abs(difference(va,c.va))):0)};
        for(unsigned lag=1;lag<=h;lag++){
            const auto &p=ring[(idx-lag)%Ring];
            if(!p.width || p.pc==c.pc || at-p.at>Horizon)continue;
            bool direct=p.width==8 && p.value>=4096 && p.value<(U(1)<<47) &&
                        va-p.value+63<=126;
            if((!pair || pointers) && !direct)continue;
            int transform=0;
            U base=va-p.value;
            if(!direct){
                auto &prior=ring[(c.stamp-lag)%Ring];
                if(prior.pc!=p.pc||prior.width!=p.width||prior.value==p.value)continue;
                bool ok=false;
                for(int shift:Forms){
                    U v=offset(p.value,shift);
                    if(v-offset(prior.value,shift)!=va-c.va)continue;
                    base=va-v;
                    if(base>=(U(1)<<47))continue;
                    transform=shift;ok=true;break;
                }
                if(!ok)continue;
            }
            Vec key={32,Byte(4*p.width),Byte(transform*5),Byte(direct?32:0),
                     Byte(2*p.strength),Byte(2*lag),Byte(std::min(32,2*bits(p.service))),
                     Byte(std::min(32,2*bits(at-p.at)))};
            f.keys[f.n++]={p.pc,p.va,p.value,base,transform,p.width,lag,key};
        }
    }
    void retire(Context &c,I at,I idx,U va,unsigned width,U value,unsigned service){
        c.advance(va,idx,width);
        I w=valid(width)?width:0;
        ring[idx%Ring]={c.pc,va,field(value,w),at,w,service,c.strength};
    }
};

struct Learner {
    struct Update {U pc,root,value; Edge e; I ready;};
    struct Record {U producer=0,last=0,lastValue=0;Edge e;I published=0;};
    Stream hist;
    // One producer tag per way. Preserve the original flat primary array
    // for single-record replay. Additional payloads share the producer tag.
    static constexpr I MaxFanout=4, Producers=16;
    I fanout=1;
    std::array<Record,Producers> table{};
    std::array<std::array<Record,MaxFanout-1>,Producers> siblings{};
    std::deque<Update> updates;
    Net net;
    int mode=0;
    U multiKey=0,rankChanged=0;
    I h=0,required=0,distance=0,leads[Transforms]{};
    U queries=0,discards=0,fast=0,full=0,accepted=0,rejected=0;
    void load(const std::string &file){
        std::ifstream in(file);
        std::string tag;
        in>>tag>>h>>net.d>>net.cut>>required;
        for(auto &d:leads)in>>d;
        const bool multi=tag=="typedmulti1";
        if(!in || (!multi && tag!="typed1") || !h || h>History ||
           net.d<1 || net.d>int(Dim) || !required)
            throw std::runtime_error("bad typed B model "+file);
        net.read(in,multi);
        if(!in)throw std::runtime_error("incomplete typed B model "+file);
    }
    static I set(U pc){return ((pc^(pc>>5)^(pc>>11))&3)*4;}
    const Record &record(I way,I lane) const {
        return lane?siblings[way][lane-1]:table[way];
    }
    I wayOf(U pc) const {
        for(I i=set(pc);i<set(pc)+4;i++)if(table[i].producer==pc)return i;
        return Producers;
    }
    // Without a specified consumer the highest support wins. A tie keeps
    // the earlier physical lane, so equal votes do not alternate at commit.
    const Record *read(U pc,U consumer=0) const {
        I way=wayOf(pc);
        if(way==Producers)return nullptr;
        const Record *best=nullptr;
        for(I k=0;k<fanout;k++){
            const auto &r=record(way,k);
            if(!r.e.width || (consumer && consumer!=r.e.consumer))continue;
            if(!best || r.e.support>best->e.support)best=&r;
        }
        return best;
    }
    Edge describe(const Record &r,I at) const {
        Edge out=r.e;
        out.age=at-r.published;
        out.distance=distance?distance:leads[out.form()];
        return out;
    }
    Edge lookup(U pc,I at) const {
        auto *p=read(pc);
        if(!p || p->published>=at || p->e.support<required)return {};
        return describe(*p,at);
    }
    using Edges=std::array<Edge,MaxFanout>;
    Edges candidates(U pc,I at,I width,const Context &c) const {
        Edges out{};
        if(!c.strength || !c.stride || c.width!=width)return out;
        I way=wayOf(pc);
        if(way==Producers)return out;
        I count=0;
        for(I k=0;k<fanout;k++){
            const auto &r=record(way,k);
            if(!r.e.width || r.e.width!=width || r.published>=at || r.e.support<required)continue;
            I pos=count++;
            while(pos && r.e.support>out[pos-1].support){
                out[pos]=out[pos-1];
                --pos;
            }
            out[pos]=describe(r,at);
            out[pos].stride=c.stride;
        }
        return out;
    }
    // Read after step(), using its retired producer context. This access
    // neither advances the stride a second time nor publishes pending work.
    Edges alternatives(U pc,I at,unsigned width) const {
        for(I i=Stream::set(pc);i<Stream::set(pc)+4;i++){
            const auto &c=hist.streams[i];
            if(c.pc==pc)return candidates(pc,at,width,c);
        }
        return {};
    }
    static bool same(const Edge &a,const Edge &b){
        return a.consumer==b.consumer && a.width==b.width && a.shift==b.shift && a.base==b.base;
    }
    I lastWrite(I way) const {
        I stamp=table[way].published;
        for(I k=1;k<fanout;k++)stamp=std::max(stamp,record(way,k).published);
        return stamp;
    }
    Record &destination(const Update &u){
        I way=set(u.pc);
        for(I i=set(u.pc);i<set(u.pc)+4;i++){
            if(table[i].producer==u.pc){way=i;break;}
            if(!table[i].producer || lastWrite(i)<lastWrite(way))way=i;
        }
        auto &primary=table[way];
        if(fanout==1)return primary;
        if(primary.producer!=u.pc){
            siblings[way]={};
            return primary;
        }
        // The consumer owns its slot even if its transform changes. Only a
        // new consumer may replace the oldest confirmed observation outright.
        Record *victim=&primary;
        for(I k=0;k<fanout;k++){
            auto &r=k?siblings[way][k-1]:primary;
            if(!r.e.width || r.e.consumer==u.e.consumer)return r;
            if(r.published<victim->published)victim=&r;
        }
        *victim={};
        return *victim;
    }
    void publish(I at){
        while(!updates.empty() && updates.front().ready<at){
            auto u=updates.front();updates.pop_front();
            Record *r=&destination(u);
            if(r->producer!=u.pc)*r={};
            else if(!same(r->e,u.e)){
                if(r->e.support>1){--r->e.support;continue;}
                *r={};
            }else if(r->last==u.root || r->lastValue==u.value)continue;
            u.e.support=std::min(255u,r->e.support+1);
            u.e.confidence=std::min(255u,16*u.e.support);
            *r={u.pc,u.root,u.value,u.e,u.ready};
        }
    }
    template<class Reserve>
    Edge step(I at,I idx,U pc,U va,unsigned width,U value,unsigned service,unsigned flags,
              Reserve &&reserve){
        publish(at);
        auto &c=hist.find(pc,idx);
        Offer f;
        hist.generate(c,at,idx,va,width,service,flags,h,mode==2,f);
        hist.retire(c,at,idx,va,width,value,service);
        // Reading a trained producer never depends on the success of a new key job.
        Edge out=candidates(pc,at,width,c)[0];
        if(!f.n)return out;
        ++queries;
        I ready=at;
        int pick=0,margin=0;
        auto &first=f.keys[0];
        const auto *seen=f.n==1?read(first.producer,pc):nullptr;
        if(f.n==1 && seen && seen->e.support>=required &&
           seen->e.consumer==pc && seen->e.base==first.base &&
           seen->e.shift==first.shift && seen->e.width==first.width){
            ++fast;
            margin=int(seen->e.margin);
        }else{
            if(mode!=1){
                const auto work=net.cost(f.n);
                ready=reserve(at,work.macs,work.ii,work.latency);
                if(ready==UINT32_MAX){++discards;return out;}
            }
            pick=(mode==1 || mode==3)?f.geometric():net.rank(f,margin);
            if(pick<0){++rejected;return out;}
            // Matched rank swap keeps the neural abstention decision.
            if(f.n>1 && (mode==0 || mode==4)){
                ++multiKey;
                const int other=f.geometric();
                rankChanged+=other!=pick;
                if(mode==4)pick=other;
            }
        }
        if(updates.size()==Pending){++full;return out;}
        const auto &v=f.keys[pick];
        Edge e{};
        e.consumer=pc;e.base=v.base;e.width=v.width;e.shift=v.shift;e.lag=v.lag;
        e.margin=I(std::clamp(margin,0,255));
        updates.push_back({v.producer,v.root,v.value,e,ready+Verify});
        ++accepted;
        return out;
    }
};
} // namespace typed_b

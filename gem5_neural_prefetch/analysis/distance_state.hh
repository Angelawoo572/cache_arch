#pragma once
#include "rebook.hh"

namespace dist {
using namespace rebook;
constexpr unsigned MaxBins=32,MaxHistory=64,MaxInputs=MaxBins+3;
struct Update {U pc,line; I published,issue,due; Byte need,pad[3];};
struct Meta {U event,tick,pc,line;};
struct Fields {int16_t step,service;};
static_assert(sizeof(Update)==32 && sizeof(Meta)==32);

struct Shape {
    unsigned bins,width,stride,depth,decay,slots,horizon;
    void check() const {
        if(!bins || bins>MaxBins || !width || !stride || stride>width ||
           (bins-1)*stride+width>64 || depth>MaxHistory || !depth || !decay ||
           !slots || (slots&(slots-1))) throw std::runtime_error("invalid distance bank");
    }
    unsigned lo(unsigned b) const {return 1+stride*b;}
    unsigned hi(unsigned b) const {return width+stride*b;}
    unsigned index(U pc) const {return (pc^(pc>>5)^(pc>>11))&(slots-1);}
};
struct Stamp {
    U line;
    I at,handoff;
    int8_t guess;
    bool useful;
};
struct Entry {
    U pc=0;
    unsigned n=0,head=0,age=0;
    Byte mass[MaxBins]{};
    Stamp saved[MaxHistory]{};
    void add(const Shape &z,Stamp t){
        saved[head]=t;
        head=(head+1)%z.depth;
        n=std::min(n+1,z.depth);
    }
    // Replayed Fast gaps and timely A uses in a future closed-loop adapter
    // share this hook. For a rescued line, tag the actual issuing handoff.
    void observe(const Shape &z,const Update &u,bool rescued=false,I credited=UINT32_MAX){
        if(!n || pc!=u.pc) return;
        if(++age==z.decay) {
            for(unsigned b=0;b<z.bins;++b) mass[b]>>=1;
            age=0;
        }
        for(unsigned i=0;i<n;++i){
            auto &s=saved[i];
            if(s.at>=u.issue || u.issue-s.at>z.horizon) continue;
            if(rescued ? (s.handoff>credited || credited>=u.issue) :
               (!u.due || s.handoff>u.due)) continue;
            for(unsigned f=0;f<2;++f) {
                if(!(u.need&(1u<<f))) continue;
                U line=u.line+f;
                if(line<=s.line || line-s.line>64) continue;
                unsigned d=line-s.line;
                if(s.guess==int(d) && (!rescued || s.handoff==credited)) s.useful=true;
                unsigned last=std::min(z.bins-1,(d-1)/z.stride);
                for(int b=int(last);b>=0 && d<=z.hi(b);--b)
                    if(mass[b]!=255) ++mass[b];
            }
        }
    }
    void input(const Shape &z,I at,Fields f,int8_t *x) const {
        unsigned issued=0,useful=0,peak=1;
        for(unsigned i=0;i<n;++i) {
            auto &s=saved[i];
            if(s.guess && s.handoff<at){++issued; useful+=s.useful;}
        }
        for(unsigned i=0;i<z.bins;++i) peak=std::max(peak,unsigned(mass[i]));
        for(unsigned i=0;i<z.bins;++i) x[i]=(127*mass[i]+peak/2)/peak;
        x[z.bins]=issued?(127*useful+issued/2)/issued:0;
        x[z.bins+1]=f.step;
        x[z.bins+2]=(127*f.service+6)/12;
    }
};
struct Source {
    std::vector<Update> updates;
    std::vector<Meta> meta;
    std::vector<Fields> fields;
    explicit Source(const Record &r) {
        updates=read<Update>(r.dir+"updates.bin");
        meta=read<Meta>(r.old+"history_meta.bin");
        fields=read<Fields>(r.dir+"fields.bin");
        assert(fields.size()==meta.size()&&meta.size()==r.commits.size());
    }
};
struct Bank {
    Shape z;
    std::vector<Entry> table;
    const Source &src;
    size_t pos=0;
    Bank(Shape shape,const Source &data):z(shape),table(z.slots),src(data){z.check();}
    Entry &lookup(I i,I t,int8_t *x){
        while(pos<src.updates.size() && src.updates[pos].published<t) {
            auto &u=src.updates[pos++];
            table[z.index(u.pc)].observe(z,u);
        }
        U pc=src.meta[i].pc;
        auto &entry=table[z.index(pc)];
        if(!entry.n||entry.pc!=pc) {entry=Entry{};entry.pc=pc;}
        entry.input(z,t,src.fields[i],x);
        return entry;
    }
};
struct Recent {
    std::array<U,4> line{};
    unsigned pos=0;
    int choose(const Shape &z,U base,I winner) const {
        if(winner>=z.bins) return 0;
        for(I d=z.lo(winner);d<=z.hi(winner);++d) {
            U target=base+d;
            if(target>=64 && target<(U(1)<<41) &&
                std::find(line.begin(),line.end(),target)==line.end()) return int(d);
        }
        return 0;
    }
    void push(U target) {line[pos++%line.size()]=target;}
};
} // namespace dist

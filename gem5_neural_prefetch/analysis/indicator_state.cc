// Replay bounded, delayed state updates. This file never opens a label file.
#include "trigger_common.hh"
#include <deque>
#include <memory>
using namespace study;
struct Signal {
    U pc, address, consumer, value;
    I service;
    Byte outcome, width, relations, form;
};
struct Pressure {U tick, packed;};
using Features=std::array<uint16_t,32>;
static_assert(sizeof(Signal)==40 && sizeof(Features)==64);
constexpr unsigned MaxCycles=4095;
inline unsigned clip(U n) {return std::min<U>(n,MaxCycles);}
inline unsigned count(unsigned n) {return __builtin_popcount(n);}
unsigned smooth(unsigned old,unsigned next,unsigned shift) {
    if(!old) return next;
    int diff=int(next)-int(old);
    return old+(diff/int(1u<<shift));
}
struct Entry {
    U pc=0, line=0, stamp=0, gapStamp=0;
    unsigned used=0, step=128, run=0;
    unsigned gap=0,late=0,stride=0,spp=0;
    unsigned interval=0,lastInterval=0,service=0,lastService=0,gapService=0;
    void add(const Signal &s,U t,unsigned shift) {
        if(!used || s.pc!=pc) { *this={}; pc=s.pc; }
        U now=s.address>>6;
        if(used) {
            int64_t diff=int64_t(now)-int64_t(line);
            unsigned d=128+std::clamp<int64_t>(diff,-127,127);
            run=(used>1 && d==step)?std::min(run+1,15u):0;
            step=d;
            lastInterval=clip(t-stamp);
            interval=smooth(interval,lastInterval,shift);
        }
        lastService=clip(s.service);
        service=smooth(service,lastService,shift);
        if(s.outcome&3) {gapStamp=t;gapService=lastService;}
        gap=((gap<<1)|bool(s.outcome&3))&65535u;
        late=((late<<1)|bool(s.outcome&2))&65535u;
        stride=((stride<<1)|bool(s.outcome&4))&65535u;
        spp=((spp<<1)|bool(s.outcome&8))&65535u;
        line=now;stamp=t;used=std::min(used+1,16u);
    }
};
struct State {
    struct Update {U ready, stamp;Signal data;};
    std::vector<Entry> table;
    std::deque<Update> queue;
    U free=0, hits=0, collisions=0, drops=0, peak=0;
    unsigned shift,delay,limit;
    State(unsigned n,unsigned s,unsigned d,unsigned q):table(n),shift(s),delay(d),limit(q) {
        if(!n || n&(n-1) || s>10 || !q) throw std::runtime_error("bad state configuration");
    }
    Entry &slot(U pc) {return table[(pc^(pc>>5)^(pc>>11))&(table.size()-1)];}
    struct Ignore { void operator()(const Entry &) const {} };
    template<class Publish=Ignore>
    Features query(const Header &h,const Signal &s,U t,U occ,Publish publish={}) {
        while (!queue.empty() && queue.front().ready<t) {
            auto &u=queue.front();
            auto &e=slot(u.data.pc);
            collisions+=e.used && e.pc!=u.data.pc;
            e.add(u.data,u.stamp,shift);
            publish(e);
            queue.pop_front();
        }
        Features x{};
        x[0]=h.tap; x[1]=s.pc&65535; x[2]=s.consumer&65535;
        x[3]=s.width; x[4]=(s.address>>6)&63;
        auto &e=slot(s.consumer);
        x[5]=128;
        if(e.used && e.pc==s.consumer) {
            ++hits;
            x[5]=e.step; x[6]=e.run; x[7]=e.used;
            x[9]=e.gap&1; x[10]=count(e.gap&255); x[11]=count(e.gap>>8);
            x[12]=count(e.late); x[13]=count(e.stride); x[14]=count(e.spp);
            x[15]=clip(t-e.stamp); x[16]=e.interval; x[17]=e.lastInterval;
            x[18]=e.service; x[19]=e.lastService;
            x[21]=std::min(255u,8*e.service/std::max(1u,e.interval));
            x[22]=e.gapService; x[31]=e.gapStamp?clip(t-e.gapStamp):0;
        }
        x[8]=(h.tap==Commit && (s.outcome&3));
        x[20]=clip(s.service);x[23]=s.relations;x[24]=s.form;
        x[25]=s.value&255; x[26]=s.value?64-__builtin_clzll(s.value):0;
        x[27]=occ&255; x[28]=(occ>>8)&255; x[29]=(occ>>16)&255; x[30]=occ>>56;
        if(h.tap==Commit) {
            if(queue.size()>=limit) ++drops;
            else {
                U start=std::max(t,free);
                queue.push_back({start+delay,t,s});
                free=start+1;
                peak=std::max<U>(peak,queue.size());
            }
        }
        return x;
    }
};
#ifndef M12_TEST
int main(int argc,char** argv) {
    if(argc!=9) throw std::runtime_error("directory period suffix slots smoothing_shift delay fifo sample");
    std::string dir=std::string(argv[1])+"/", tag=argv[3];
    U period=std::stoull(argv[2]);
    State state(std::stoul(argv[4]),std::stoul(argv[5]),std::stoul(argv[6]),std::stoul(argv[7]));
    auto occ=read<Pressure>(dir+"occupancy.bin");
    std::ifstream anchors(dir+"anchors.bin",std::ios::binary),sig(dir+"signals.bin",std::ios::binary);
    std::ofstream out(dir+"sample"+tag+".bin",std::ios::binary), all;
    if(std::stoi(argv[8])) all.open(dir+"x"+tag+".bin",std::ios::binary);
    auto samples=read<I>(dir+"sample.bin");
    bool dense=std::stoi(argv[8]);
    U pos=0,n=0,written=0;
    Header h;Signal s;
    while(anchors.read(reinterpret_cast<char*>(&h),sizeof h)) {
        if(!sig.read(reinterpret_cast<char*>(&s),sizeof s)) throw std::runtime_error("signals");
        while(pos<occ.size()&&occ[pos].tick<h.tick) ++pos;
        auto x=state.query(h,s,h.tick/period,pos?occ[pos-1].packed:0);
        if (written<samples.size() && samples[written]==n) {
            out.write(reinterpret_cast<char*>(x.data()),sizeof x);
            ++written;
        }
        if(dense) all.write(reinterpret_cast<char*>(x.data()),sizeof x);
        ++n;
    }
    out.close();
    if (dense) all.close();
    if(written!=samples.size() || !anchors.eof() || !out || !n || (dense && !all)) throw std::runtime_error("state data");
    std::cout<<n<<","<<state.hits<<","<<state.collisions<<","<<state.drops<<","<<state.peak<<"\n";
}
#endif

// Sidecar to the frozen scalar gate. Every commit follows the same update
// path. Only accepted commit events produce output rows. No labels are read.
#define NEURAL_HISTORY_TEST
#include "neural_history.cc"

namespace direct {
using Sample = std::array<int16_t,42>;
using Step = std::array<int8_t,8>;
using Trace = std::array<Step,history::Depth>;
struct Meta { U event, tick, pc, line; };
static_assert(sizeof(Meta)==32 && sizeof(Trace)==128 && sizeof(Sample)==84);

// Unsigned comparisons also handle large payloads and negative steps.
int diff(U a,U b) {
    return a>=b ? int(std::min<U>(127,a-b)) : -int(std::min<U>(127,b-a));
}
unsigned bits(U v) {return v ? 64-__builtin_clzll(v) : 0;}

struct Extra {
    Trace steps{};
    U value=0;
    Byte offset=0;
    void append(const Signal &s,const Entry &e) {
        if(e.used==1) steps={};
        std::move(steps.begin()+1,steps.end(),steps.begin());
        steps.back()={1,int8_t(int(e.step)-128),int8_t(history::encode(e.lastInterval)),
                      int8_t(history::encode(e.lastService)),int8_t(e.gap&1),int8_t(e.late&1),
                      int8_t(e.stride&1),int8_t(e.spp&1)};
        value=s.value;
        offset=s.address&63;
    }
};

struct Other {
    U pc=0,line=0,stamp=0;
    int step=0;
    Byte low=0;
    bool gap=false,valid=false;
};
struct Link {
    U consumer=0,stamp=0;
    Byte low=0,width=0;
    int delta=0;
    bool valid=false;
};
struct History {
    State state;
    std::vector<Extra> table;
    Other recent{},prior{};
    std::vector<Link> returns;
    Link pending{};
    U published=0,skipped=0,commits=0,producers=0,known=0,linked=0;

    History(unsigned slots,unsigned shift,unsigned delay,unsigned fifo):
        state(slots,shift,delay,fifo),table(slots),returns(slots) {}
    unsigned index(U pc) {return &state.slot(pc)-state.table.data();}

    void publish(const Entry &e) {
        // State::query calls this hook before releasing the FIFO head.
        const Signal &s=state.queue.front().data;
        table[index(e.pc)].append(s,e);
        if(recent.valid && recent.pc!=e.pc) prior=recent;
        recent={e.pc,e.line,e.stamp,int(e.step)-128,Byte(s.value),bool(e.gap&1),true};
        ++published;
    }
    void update(const Header &h,const Signal &s,U t) {
        // The return stream already selects a published detector edge.
        // The first linked value in a cycle wins a single write port.
        // It becomes visible on the next cycle, never to simultaneous commits.
        if(pending.valid && pending.stamp<t) {
            returns[index(pending.consumer)]=pending;
            pending.valid=false;
        }
        if(h.tap!=Producer) return;
        ++producers;
        if(pending.valid) {++skipped;return;}
        auto &old=returns[index(s.consumer)];
        Byte low=Byte(s.value);
        int delta=old.valid && old.consumer==s.consumer ? diff(low,old.low) : 0;
        pending={s.consumer,t,low,Byte(bits(s.value)),delta,true};
    }

    bool observe(const Header &h,const Signal &s,U t,bool accepted,Sample &out,Trace &trace) {
        update(h,s,t);
        auto x=state.query(h,s,t,0,[this](const Entry &e){publish(e);});
        if(h.tap!=Commit) return false;
        ++commits;
        if(!accepted) return false;
        assert(s.consumer==s.pc);
        unsigned j=index(s.pc);
        const auto &e=state.table[j];
        const auto &extra=table[j];
        const auto &link=returns[j];
        const auto &other=recent.pc==s.pc ? prior : recent;
        bool hit=x[7], found=link.valid && link.consumer==s.pc;
        known+=hit;
        linked+=found;
        U line=s.address>>6;
        int delta=hit ? diff(line,e.line) : 0;
        int last=int(x[5])-128;
        unsigned i=0;
        auto put=[&](int v){out[i++]=v;};
        // Scalar order and scales are declared in address_history.py.
        put(s.width);put(s.address&63);put(line&63);put(x[7]);
        put(delta);put(last);put(hit && e.used>1 ? delta-last : 0);put(x[6]);
        put(hit && (line>>6)!=(e.line>>6));
        put(hit ? diff(s.address,(e.line<<6)+extra.offset) : 0);

        for(unsigned k:{15,16,18,20,31}) put(history::encode(x[k]));
        put(x[8]);put((s.outcome>>1)&1);put((s.outcome>>2)&1);put((s.outcome>>3)&1);
        for(unsigned k=9;k<=14;++k) put(x[k]);

        put(s.value&255);put(bits(s.value));
        put(hit ? diff(s.value,extra.value) : 0);
        put(hit ? diff(s.value>>6,extra.value>>6) : 0);

        put(other.valid);put(other.valid ? diff(line,other.line) : 0);
        put(other.step);put(other.gap);
        put(other.valid ? history::encode(t-other.stamp) : 0);
        put(other.low);

        put(s.relations);put(s.form);put(found);
        put(found ? history::encode(t-link.stamp) : 0);
        put(found ? link.low : 0);put(found ? link.width : 0);put(found ? link.delta : 0);
        assert(i==out.size());
        trace=hit ? extra.steps : Trace{};
        return true;
    }
};

template<class T>
void write(std::ofstream &f,const T &v) {
    f.write(reinterpret_cast<const char*>(&v),sizeof(T));
}
} // namespace direct

#ifndef ADDRESS_HISTORY_TEST
int main(int argc,char **argv) {
    if(argc!=9) throw std::runtime_error(
        "usage: address_history input mask period slots shift delay fifo output");
    std::string src=std::string(argv[1])+"/", dst=std::string(argv[8])+"/";
    auto mask=read<Byte>(argv[2]);
    U period=std::stoull(argv[3]);
    direct::History history(std::stoul(argv[4]),std::stoul(argv[5]),
                            std::stoul(argv[6]),std::stoul(argv[7]));
    std::ifstream anchors(src+"anchors.bin",std::ios::binary), signals(src+"signals.bin",std::ios::binary);
    std::ofstream meta(dst+"history_meta.bin",std::ios::binary), features(dst+"features.bin",std::ios::binary),
                  sequence(dst+"sequence.bin",std::ios::binary);
    Header h;
    Signal s;
    direct::Sample x;
    direct::Trace trace;
    U n=0,rows=0;
    while(anchors.read(reinterpret_cast<char*>(&h),sizeof h)) {
        if(!signals.read(reinterpret_cast<char*>(&s),sizeof s)) throw std::runtime_error("signals");
        if(history.observe(h,s,h.tick/period,mask.at(n)==7,x,trace)) {
            direct::write(meta,direct::Meta{n,h.tick,s.pc,s.address>>6});
            direct::write(features,x);
            direct::write(sequence,trace);
            ++rows;
        }
        ++n;
    }
    meta.close();features.close();sequence.close();
    if(!anchors.eof() || mask.size()!=n || !n || !meta || !features || !sequence)
        throw std::runtime_error("event history I/O");
    std::cout<<n<<','<<history.commits<<','<<history.published<<','<<history.state.drops
             <<','<<history.state.collisions<<','<<history.producers<<','<<history.skipped
             <<','<<rows<<','<<history.known<<','<<history.linked<<'\n';
}
#endif

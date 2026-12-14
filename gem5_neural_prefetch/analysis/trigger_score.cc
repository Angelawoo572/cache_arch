// Separate oracle reach, an explicit resource packing, and the frozen Fast
// trace. No predictions made here feed back into the processor.
#include "trigger_common.hh"
#include <cstring>
#include <queue>
#include <unordered_map>
#include <functional>
using namespace study;

struct Profile {
    std::string name;
    int pages,relative,decision,service,translation,outputs,interval,activation,queue;
    int span,taps,heads,paths,distance,field_limit,schedule,sample,current_gap,control,routes;
    bool next(std::istream &s) {
        return bool(s >> name >> pages >> relative >> decision >> service >> translation
                    >> outputs >> interval >> activation >> queue >> span >> taps >> heads
                    >> paths >> distance >> field_limit >> schedule >> sample >> current_gap >> control >> routes);
    }
};

struct Availability {
    U ready, last;
};
Availability times(const Profile &z,const Header &h,const Match &m,const Load &x,U cycle) {
    constexpr Availability none{Never,0};
    if (x.issue-h.tick>z.span*cycle) return none;
    bool direct=m.kind==Direct;
    if (!(z.heads & (direct?1:2))) return none;
    if (z.control==2) {
        if (direct ? !(m.param & 2) : (m.kind!=Fixed || m.param>=z.outputs)) return none;
    } else if (m.kind==Fixed) return none;
    else if (direct) {
        if (z.control==1 && !(m.param&1)) return none;
        if (!(m.page && m.page<=z.pages) && !(m.delta && m.delta<=z.relative)) return none;
    } else {
        unsigned bit=m.kind==Untyped?8:(m.kind==Armed?4:(m.kind==Typed?2:1));
        if (!(z.paths & bit)) return none;
        if (m.kind==Armed && z.distance && m.param!=z.distance) return none;
        if ((m.kind==Typed || m.kind==Untyped) && m.param>=z.field_limit) return none;
    }
    if (z.service==-2) return {0,0};
    // Earliest new launch. Lookup + inference, address formation or field
    // read/transform, translation and one cycle to hand the request off.
    U ready=ceilDiv(h.tick,cycle)+2+z.decision;
    if (m.kind==Armed) {
        if ((ready+2)*cycle>h.tick+m.wait) return none;
        ready=ceilDiv(h.tick+m.wait,cycle);
    }
    bool scalar=m.kind==Scalar || (m.kind==Fixed && h.tap!=Fill);
    ready+=(direct?1:(scalar?2:12))+z.translation+1;
    if(m.kind==Fixed) ready+=m.param;
    U service=z.service<0?x.service:U(z.service)*cycle;
    if (x.issue<service || (z.service<0 && !service)) return none;
    return {ready,(x.issue-service)/cycle};
}

struct Reservation {
    U epoch,used;
};
struct Slot { uint16_t busy=0; Byte count=0; };
struct Calendar {
    U first, period, nextStart=0, activations=0, tokens=0, earned=0, admitted=0;
    U maxPending=0,blocked=0;
    std::vector<Slot> slots;
    std::priority_queue<U,std::vector<U>,std::greater<U>> pending;
    const Profile &z;
    Calendar(const Profile &cfg,U cycle,U begin,U end,const std::vector<Reservation> &taken):
        first(begin/cycle/16),period(cycle),z(cfg) {
        if (!z.schedule) return;
        slots.resize(end/cycle/16-first+2);
        for(auto e:taken) if(e.epoch>=first && e.epoch-first<slots.size()) {
            assert(e.used<=2);
            if(z.schedule==1) slots[e.epoch-first].count=e.used;
        }
        slots[0].count=2; // warmup handoffs in this boundary epoch are unobserved
    }
    bool open(const Header &h) {
        U newCredits=h.commits/z.activation;
        tokens=std::min(U(4),tokens+newCredits-earned);
        earned=newCredits;
        while(!pending.empty() && pending.top()*period<=h.tick) pending.pop();
        return tokens && ceilDiv(h.tick,period)>=nextStart && pending.size()<U(z.queue);
    }
    bool book(const Availability &a,unsigned lane) {
        if (pending.size()>=U(z.queue)) return false;
        U tick=a.ready+lane;
        while (tick<=a.last) {
            auto &v=slots.at(tick/16-first);
            if (z.schedule!=3 && v.count>=2) {tick=(tick/16+1)*16;continue;}
            unsigned bit=1u<<(tick%16);
            if (v.busy & bit) {++tick;continue;}
            v.busy|=bit; ++v.count;
            pending.push(tick);
            maxPending=std::max(maxPending,U(pending.size()));
            ++admitted;
            return true;
        }
        ++blocked;
        return false;
    }
    void launch(const Header &h, unsigned lanes) {
        ++activations; --tokens;
        nextStart=ceilDiv(h.tick,period)+std::max(unsigned(z.interval),lanes);
    }
};

struct Totals {
    U count=0,stall=0,persist=0,persistStall=0,late=0,first=0,firstStall=0,original=0;
    void add(const Load &x,bool onset) {
        ++count;stall+=x.stall;
        if(x.flags&16) {++persist;persistStall+=x.stall;}
        late+=!!(x.flags&2);original+=!!(x.flags&32);
        if(onset) {++first;firstStall+=x.stall;}
    }
};

#ifndef M11_TEST
int main(int argc,char **argv) {
    if(argc!=5) throw std::runtime_error("directory period enable_tick profiles");
    std::string dir=std::string(argv[1])+"/";
    U period=std::stoull(argv[2]),begin=std::stoull(argv[3]);
    auto l=read<Load>(dir+"load.bin");
    auto fragments=read<Byte>(dir+"fragments.bin");
    assert(fragments.size()==l.size());
    auto reserved=read<Reservation>(dir+"issuer.bin");
    auto data=read<Byte>(dir+"events.bin");
    std::vector<I> ids;
    std::vector<Byte> onset(l.size());
    std::unordered_map<U,bool> lastGap;
    for(I i=0;i<l.size();++i) {
        const auto &x=l[i];
        if(x.gap()) {
            ids.push_back(i);
            auto j=lastGap.find(x.pc);
            onset[i]=j!=lastGap.end() && !j->second;
        }
        lastGap[x.pc]=x.gap();
    }
    std::ofstream out(dir+"masks.csv"), resource(dir+"budgets.csv");
    out<<"profile,mask,other_mask,split,count,stall_ticks,d32,d32_ticks,late,onset,onset_ticks,original\n";
    resource<<"profile,launches,deliveries,peak_pending,missed_slot_deadlines\n";
    std::ifstream in(argv[4]);
    Profile z;
    while(z.next(in)) {
        Calendar cal(z,period,begin,l.back().commit,reserved);
        std::vector<Byte> mask(2*l.size());
        size_t pos=0;
        while(pos<data.size()) {
            Header h;
            std::memcpy(&h,data.data()+pos,sizeof h);pos+=sizeof h;
            auto start=pos;
            pos+=sizeof(Match)*h.size;
            assert(pos<=data.size());
            if (!(z.taps & (1<<h.tap))) continue;
            if (z.current_gap && !l[h.ordinal].gap()) continue;
            if (h.ordinal%z.sample) continue;
            if (z.schedule && !cal.open(h)) continue;
            // Edges are sorted by the next demand issue, with A first on ties.
            // Failing to book one line leaves later candidates eligible.
            unsigned lanes=0;
            for(I j=0;j<h.size;++j) {
                Match m;
                std::memcpy(&m,data.data()+start+j*sizeof m,sizeof m);
                Byte bit=1u<<(2*h.tap+(m.kind!=Direct));
                if (!(bit & z.routes)) continue;
                if (z.schedule ? mask[m.target]!=0 : bool(mask[m.target]&bit)) continue;
                I owner=m.target>=l.size()?m.target-l.size():m.target;
                auto t=times(z,h,m,l[owner],period);
                if(t.ready>t.last) continue;
                if(z.schedule && !cal.book(t,lanes)) continue;
                mask[m.target]|=bit;
                if(z.schedule && ++lanes==unsigned(z.outputs)) break;
            }
            if(lanes) cal.launch(h,lanes);
        }
        std::vector<Totals> sums(8192);
        std::vector<Byte> reached;
        if (z.schedule) reached.reserve(ids.size());
        for(I i:ids) {
            // Equal masks encode a one-line requirement. If both lines
            // have gaps, a combination must reach each one independently.
            unsigned left=mask[i], right=mask[i+l.size()];
            if(fragments[i]==1) right=left;
            if(fragments[i]==2) left=right;
            if (z.schedule) reached.push_back(left && right);
            sums[left+64*right+4096*(!l[i].whole())].add(l[i],onset[i]);
        }
        for(I k=0;k<sums.size();++k) {
            auto &m=sums[k];
            if(!m.count) continue;
            out<<z.name<<','<<k%64<<','<<(k/64)%64<<','<<k/4096<<','<<m.count<<','<<m.stall<<','<<m.persist<<','
               <<m.persistStall<<','<<m.late<<','<<m.first<<','<<m.firstStall<<','<<m.original<<'\n';
        }
        if (z.schedule) {
            std::ofstream selected(dir+z.name+".selected",std::ios::binary);
            if (!selected.write(reinterpret_cast<char*>(reached.data()),reached.size()))
                throw std::runtime_error("failed to persist matched demands");
        }
        if (z.schedule)
            resource<<z.name<<','<<cal.activations<<','<<cal.admitted<<','<<cal.maxPending<<','<<cal.blocked<<'\n';
    }
    if(!in.eof() || !out || !resource) throw std::runtime_error("failed to score profiles");
}
#endif

// Indicator replay on fixed Fast traces. Only admission and capacity are
// modeled here. The evaluator gives accepted launches ideal address choices.
#include "trigger_common.hh"
#include <cstring>
#include <sstream>
#include <unordered_map>
using namespace study;

namespace m12 {
struct Config {
    std::string name, file;
    unsigned cutoff, decision;
    int service;
    unsigned outputs, interval, queue;
    std::string laneFile="-";
};

struct Epoch { U epoch, used; };
struct Gap {
    U ticks;
    Byte need;
    bool d32, onset;
};
struct Edge {
    I id, issue, observedDeadline;
    Byte preset=255; // M11 direct step or exact slot of the fixed projection
};
struct Event {
    I at, end, tap;
};
struct Counts {
    U n=0, ticks=0, d32=0, d32Ticks=0, onset=0, onsetTicks=0;
    void record(const Gap &g) {
        ++n;
        ticks+=g.ticks;
        if (g.d32) { ++d32; d32Ticks+=g.ticks; }
        if (g.onset) { ++onset; onsetTicks+=g.ticks; }
    }
    void write(std::ostream &out) const {
        out<<','<<n<<','<<ticks<<','<<d32<<','<<d32Ticks<<','<<onset<<','<<onsetTicks;
    }
};

struct Dataset {
    std::vector<Event> events;
    std::vector<Edge> edges;
    std::vector<Gap> gaps;
    std::vector<Byte> capacity;
    I last=0;
    Counts total;
    U eventCount[3]{};

    void encode(const std::vector<Load> &loads, const std::vector<Byte> &fragments,
                const std::vector<Header> &anchors, const std::vector<Byte> &graph,
                const std::vector<Epoch> &fast, U period, U enable) {
        // Epoch alignment is absolute. Internally use cycles from its first boundary.
        U first=enable/period/16, base=16*first;
        assert(!loads.empty() && loads.size()==fragments.size());
        assert(loads.back().commit/period-base<UINT32_MAX);
        last=loads.back().commit/period-base;
        capacity.resize(last/16+1,2);
        for (const auto &e:fast) {
            if (e.epoch>=first && e.epoch-first<capacity.size()) {
                assert(e.used<=2);
                capacity[e.epoch-first]=2-e.used;
            }
        }
        capacity[0]=0;
        std::vector<I> ids(loads.size(),UINT32_MAX);
        std::unordered_map<U,bool> previous;
        for (I i=0;i<loads.size();++i) {
            const Load &x=loads[i];
            if (x.gap()) {
                auto prior=previous.find(x.pc);
                ids[i]=gaps.size();
                assert(fragments[i]>=1 && fragments[i]<=3);
                gaps.push_back({x.stall,fragments[i],bool(x.flags&16),
                                prior!=previous.end() && !prior->second});
                total.record(gaps.back());
            }
            previous[x.pc]=x.gap();
        }
        size_t pos=0;
        Header sparse{};
        auto advance=[&]() {
            if (pos==graph.size()) { sparse.tick=Never; return; }
            assert(pos+sizeof sparse<=graph.size());
            std::memcpy(&sparse,graph.data()+pos,sizeof sparse);
            pos+=sizeof sparse;
        };
        advance();
        events.reserve(anchors.size());
        edges.reserve(graph.size()/sizeof(Match)/2);
        U priorTick=0;
        for (const auto &a:anchors) {
            assert(a.tap<=Fill && a.tick>=priorTick && a.tick/period>=base);
            priorTick=a.tick;
            assert(a.ordinal==eventCount[a.tap]);
            ++eventCount[a.tap];
            assert(sparse.tick>=a.tick);
            if (a.tick==sparse.tick && a.tap==sparse.tap && a.ordinal==sparse.ordinal) {
                assert(sparse.size && pos+sizeof(Match)*sparse.size<=graph.size());
                I chosen=UINT32_MAX;
                Byte lane=255;
                for (I j=0;j<sparse.size;++j) {
                    Match m;
                    std::memcpy(&m,graph.data()+pos,sizeof m);
                    pos+=sizeof m;
                    // Fixed precedes Scalar/Typed for the same target in M11.
                    if (m.kind==Fixed) {chosen=m.target;lane=m.param;}
                    bool take=a.tap==Commit ? m.kind==Direct && m.delta && m.delta<=64
                         : a.tap==Producer ? m.kind==Scalar : m.kind==Typed;
                    if (!take) continue;
                    I second=m.target>=loads.size();
                    I i=m.target-second*loads.size();
                    const auto &x=loads.at(i);
                    assert(x.gap() && x.issue>a.tick && (fragments[i]&(1<<second)));
                    U due=x.service && x.issue>=x.service ? (x.issue-x.service)/period:0;
                    edges.push_back({I(2*ids[i]+second),I(x.issue/period-base),
                                     due>base ? I(due-base):0});
                    if(a.tap==Commit && (m.param&2)) edges.back().preset=0;
                    if(a.tap!=Commit && m.target==chosen) edges.back().preset=lane;
                }
                advance();
            }
            assert(edges.size()<=UINT32_MAX);
            events.push_back({I(ceilDiv(a.tick,period)-base),I(edges.size()),a.tap});
        }
        assert(sparse.tick==Never && pos==graph.size());
    }
};

// A fixed calendar is the external supply of residual issue slots. FIFO
// booking never consults scores of later events or demand labels.
struct Calendar {
    const std::vector<Byte> &capacity;
    const Config &z;
    I nextLaunch=0, firstFree=0, epoch=0, used=0, peak=0;
    U blockedII=0, blockedQueue=0, tailSlots=0;
    std::vector<I> pending, slots;
    size_t head=0, bound=0;
    Calendar(const Dataset &d, const Config &cfg):
        capacity(d.capacity),z(cfg),pending(z.queue),slots(z.outputs) {}

    I book(I ready) {
        I t=std::max(ready,firstFree);
        for (;;) {
            if (epoch!=t/16) { epoch=t/16; used=0; }
            if (epoch>=capacity.size() || used<capacity[epoch]) break;
            t=(epoch+1)*16;
        }
        firstFree=t+1;
        ++used;
        return t;
    }
    bool admit(I at, I ready, I last, I width) {
        if (at<nextLaunch) { ++blockedII; return false; }
        while (head<bound && pending[head%z.queue]<=at) ++head;
        if (bound-head+width>z.queue) { ++blockedQueue; return false; }
        nextLaunch=at+std::max(z.interval,width);
        for (I k=0;k<width;++k) {
            slots[k]=book(ready+k);
            pending[(bound++)%z.queue]=slots[k];
            tailSlots+=slots[k]>last;
        }
        peak=std::max(peak,I(bound-head));
        return true;
    }
};

struct Result {
    Counts free, packed, preset;
    U presetByTap[3]{};
    U selected[3]{}, accepted[3]{}, useful=0, productive=0;
    U selectedPositive=0, acceptedPositive=0;
    U byTap[3]{}, reserved=0, clipped=0;
    U blockedII=0, blockedQueue=0, tail=0, peak=0;
    void write(std::ostream &out, const Config &z, const Dataset &d) const {
        U n=accepted[0]+accepted[1]+accepted[2];
        out<<z.name<<','<<z.file<<','<<z.cutoff<<','<<z.decision<<','<<z.service
           <<','<<z.outputs<<','<<z.interval<<','<<z.queue<<','<<d.events.size()
           <<','<<selected[0]+selected[1]+selected[2]<<','<<n<<','<<blockedII<<','
           <<blockedQueue<<','<<reserved<<','<<useful<<','<<peak;
        for (unsigned i=0;i<3;++i)
            out<<','<<d.eventCount[i]<<','<<selected[i]<<','<<accepted[i];
        d.total.write(out); free.write(out); packed.write(out);
        out<<','<<selectedPositive<<','<<acceptedPositive<<','<<productive<<','<<tail;
        for (auto v:byTap) out<<','<<v;
        out<<','<<z.laneFile<<','<<clipped;
        preset.write(out);
        for(auto v:presetByTap) out<<','<<v;
        out<<'\n';
    }
};
constexpr auto Columns=
    "name,scorefile,cutoff,decision,service,outputs,interval,queue,events,selected,accepted,"
    "blocked_interval,blocked_queue,reserved,useful,peak_pending,"
    "events_C,selected_C,accepted_C,events_P,selected_P,accepted_P,events_F,selected_F,accepted_F,"
    "gaps,stall_ticks,d32,d32_ticks,onset,onset_ticks,"
    "free,free_ticks,free_d32,free_d32_ticks,free_onset,free_onset_ticks,"
    "packed,packed_ticks,packed_d32,packed_d32_ticks,packed_onset,packed_onset_ticks,"
    "selected_positive,accepted_positive,useful_launches,reserved_after_last_commit,"
    "useful_C,useful_P,useful_F,lane_file,lane_clipped,"
    "preset,preset_ticks,preset_d32,preset_d32_ticks,preset_onset,preset_onset_ticks,"
    "preset_C,preset_P,preset_F\n";

// Earliest handoff before shared reservations. Both the label-free schedule
// and the retrospective evaluator charge the same lookup and tap delay.
inline I readyCycle(I at,I tap,const Config &z) {
    constexpr unsigned address[3]={1,2,12};
    return at+2+z.decision+address[tap]+3+1;
}

Result run(const Dataset &d,const Config &z,const std::vector<Byte> &scores,
           const std::vector<Byte> &lanes={}, std::vector<Byte> *outcomes=nullptr) {
    if (!lanes.empty() && lanes.size()!=d.events.size())
        throw std::runtime_error("width length differs from anchors");
    if (scores.size()!=d.events.size()) throw std::runtime_error("score length differs from anchors");
    if (!z.outputs || !z.queue || !z.interval || z.cutoff>256 || z.service< -1)
        throw std::runtime_error("invalid replay configuration");
    Calendar cal(d,z);
    Result r;
    std::vector<Byte> reach(d.gaps.size()), packed(d.gaps.size()), preset(d.gaps.size());
    std::vector<std::pair<I,I>> eligible;
    for (size_t i=0;i<d.events.size();++i) {
        if (scores[i]<z.cutoff) continue;
        const Event &e=d.events[i];
        ++r.selected[e.tap];
        I ready=readyCycle(e.at,e.tap,z);
        // Each accepted call is charged even if it yields no address at all.
        I predicted=lanes.empty() ? z.outputs : lanes[i];
        I width=std::clamp(predicted,1u,z.outputs);
        r.clipped+=predicted!=width;
        bool admitted=cal.admit(e.at,ready,d.last,width);
        if (admitted) r.reserved+=width;
        r.accepted[e.tap]+=admitted;
        bool positive=false;
        eligible.clear();
        for (I j=i?d.events[i-1].end:0;j<e.end;++j) {
            const auto &x=d.edges[j];
            I deadline=z.service<0 ? x.observedDeadline :
                (x.issue>=I(z.service) ? x.issue-z.service : 0);
            if (deadline<ready) continue;
            positive=true;
            Byte flag=1u<<(x.id&1);
            reach[x.id/2]|=flag;
            if (admitted && x.preset<width && deadline>=cal.slots[x.preset] &&
                !(preset[x.id/2]&flag)) {
                preset[x.id/2]|=flag;
                ++r.presetByTap[e.tap];
            }
            if (admitted && !(packed[x.id/2]&flag) && deadline>=cal.slots.front())
                eligible.emplace_back(deadline,x.id);
        }
        r.selectedPositive+=positive;
        r.acceptedPositive+=positive && admitted;
        if (eligible.empty()) continue;
        // Retrospective assignment, after every slot is fixed. No consumed
        // slot can be returned to the scheduler if its address was useless.
        std::sort(eligible.begin(),eligible.end());
        I lane=0;
        for (auto [due,id]:eligible) {
            Byte bit=1u<<(id&1);
            if (due<cal.slots[lane] || (packed[id/2]&bit)) continue;
            packed[id/2]|=bit;
            if (++lane==width) break;
        }
        r.useful+=lane;
        r.byTap[e.tap]+=lane;
        r.productive+=lane!=0;
    }
    if (outcomes) outcomes->resize(d.gaps.size());
    for (size_t i=0;i<d.gaps.size();++i) {
        const auto &g=d.gaps[i];
        if (outcomes) (*outcomes)[i]=Byte((packed[i]&g.need)==g.need)
                                    | (Byte((preset[i]&g.need)==g.need)<<1);
        if ((reach[i]&g.need)==g.need) r.free.record(g);
        if ((preset[i]&g.need)==g.need) r.preset.record(g);
        if ((packed[i]&g.need)==g.need) r.packed.record(g);
    }
    r.blockedII=cal.blockedII; r.blockedQueue=cal.blockedQueue;
    r.tail=cal.tailSlots; r.peak=cal.peak;
    assert(r.preset.n<=r.free.n && r.packed.n<=r.free.n && r.free.n<=d.total.n && r.packed.n<=r.useful);
    return r;
}
} // namespace m12

#ifndef M12_REPLAY_TEST
int main(int argc,char **argv) {
    using namespace m12;
    if (argc!=7) throw std::runtime_error("expected M11dir M12dir period enable_tick profiles output");
    auto src=std::string(argv[1])+"/", dir=std::string(argv[2])+"/";
    Dataset data;
    data.encode(read<Load>(src+"load.bin"),read<Byte>(src+"fragments.bin"),
                read<Header>(dir+"anchors.bin"),read<Byte>(src+"events.bin"),
                read<Epoch>(src+"issuer.bin"),std::stoull(argv[3]),std::stoull(argv[4]));
    std::ifstream config(argv[5]);
    std::ofstream out(argv[6]);
    std::string previous, previousLane;
    std::vector<Byte> scores, lanes;
    out<<Columns;
    std::string row;
    while (std::getline(config,row)) {
        if (row.empty()) continue;
        std::istringstream fields(row);
        Config z{};
        if (!(fields>>z.name>>z.file>>z.cutoff>>z.decision>>z.service>>z.outputs>>z.interval>>z.queue))
            throw std::runtime_error("expected eight fields per profile");
        if (z.file!=previous) {
            scores=read<Byte>(dir+z.file);
            previous=z.file;
        }
        if (!(fields>>z.laneFile)) z.laneFile="-";
        if (z.laneFile!=previousLane) {
            if (z.laneFile=="-") {
                lanes.clear();
            } else {
                lanes=read<Byte>(dir+z.laneFile);
                if (lanes.size()!=data.events.size()) throw std::runtime_error("invalid width file");
            }
            previousLane=z.laneFile;
        }
        run(data,z,scores,lanes).write(out,z,data);
    }
    if(!config.eof() || !out) throw std::runtime_error("replay I/O failure");
}
#endif

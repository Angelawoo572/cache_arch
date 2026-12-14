// Supervision only. No values computed here are visible to the indicator.
#define M11_TEST
#include "trigger_score.cc"

namespace labels {
struct Row {
    I can_name=0, timely128=0, timelyObs=0;
    I stall128=0, stallObs=0;
    I lead=0, service=0, leadObs=0;
};
static_assert(sizeof(Row)==32);

struct Covered {
    Byte fixed=0, observed=0;
};

struct Rules {
    Profile fixed, observed;
    U cycle;

    Rules(const Profile &base,U period):fixed(base),observed(base),cycle(period) {
        observed.service=-1;
    }

    Row label(const Header &h,const std::vector<Match> &candidates,
              const std::vector<Load> &loads,std::vector<Covered> &hit) const {
        Row y;
        U stall=0, stallObserved=0, lastIssue=0;
        I prior=UINT32_MAX;
        for (const Match &m:candidates) {
            // The compact routes are A at commit, B on a producer scalar
            // and B on fields of a page-typed conventional response.
            if ((h.tap==Commit && m.kind!=Direct) ||
                (h.tap==Producer && m.kind!=Scalar) ||
                (h.tap==Fill && m.kind!=Typed)) continue;
            I owner=m.target>=loads.size()?m.target-loads.size():m.target;
            assert(owner<loads.size());
            const auto &x=loads[owner];
            assert(x.gap() && x.issue>h.tick);
            auto f=times(fixed,h,m,x,cycle);
            if (f.ready==Never) continue; // beyond compact action range
            assert(h.tap!=Fill || h.size!=0);
            auto obs=times(observed,h,m,x,cycle);
            if (f.ready<=f.last) hit[m.target].fixed|=1u<<h.tap;
            if (obs.ready<=obs.last) hit[m.target].observed|=1u<<h.tap;

            // M11 groups fragments by (issue tick, dynamic load ID).
            // A second qualifying fragment changes final coverage only.
            assert(x.issue>lastIssue || (x.issue==lastIssue && owner>=prior));
            if (owner==prior) continue;
            prior=owner;
            lastIssue=x.issue;
            U lead=(x.issue-h.tick)/cycle;
            if (y.can_name++==0) {
                y.lead=lead;
                y.service=ceilDiv(x.service,cycle);
            }
            if (f.ready<=f.last) {
                ++y.timely128;
                stall+=x.stall;
            }
            if (obs.ready<=obs.last) {
                if (y.timelyObs++==0) y.leadObs=lead;
                stallObserved+=x.stall;
            }
        }
        assert(stall/cycle<UINT32_MAX && stallObserved/cycle<UINT32_MAX);
        y.stall128=(stall+cycle/2)/cycle;
        y.stallObs=(stallObserved+cycle/2)/cycle;
        return y;
    }
};

struct Totals {
    U events=0,eligible=0,named=0,positive=0,observed=0;
    U multi=0,observedMulti=0,onlyFixed=0,onlyObs=0,matches=0,tail=0;
    U whole=0,wholeTicks=0,wholeObs=0,wholeObsTicks=0;
    std::vector<I> lead,service;
    void add(const Row &y,bool active,bool truncated) {
        ++events;
        eligible+=active;
        tail+=truncated;
        if (y.can_name) {
            assert(active);
            ++named;
            lead.push_back(y.lead);
            service.push_back(y.service);
        }
        positive+=y.timely128>0;
        multi+=y.timely128>1;
        observed+=y.timelyObs>0;
        observedMulti+=y.timelyObs>1;
        onlyFixed+=y.timely128 && !y.timelyObs;
        onlyObs+=y.timelyObs && !y.timely128;
        matches+=y.timely128;
    }
    void credit(Covered a,Covered b,Byte needed,Byte taps,U ticks) {
        if (needed==1) b=a;
        if (needed==2) a=b;
        if ((a.fixed&taps) && (b.fixed&taps)) {
            ++whole;
            wholeTicks+=ticks;
        }
        if ((a.observed&taps) && (b.observed&taps)) {
            ++wholeObs;
            wholeObsTicks+=ticks;
        }
    }
    static U median(std::vector<I> &values) {
        if (values.empty()) return 0;
        auto it=values.begin()+values.size()/2;
        std::nth_element(values.begin(),it,values.end());
        return *it;
    }
    void write(std::ostream &o,const std::string &tap) {
        o<<tap<<','<<events<<','<<eligible<<','<<tail<<','<<named<<','<<positive<<','
         <<observed<<','<<multi<<','<<observedMulti<<','<<onlyFixed<<','<<onlyObs<<','
         <<matches<<','<<median(lead)<<','<<median(service)<<','<<whole<<','<<wholeTicks
         <<','<<wholeObs<<','<<wholeObsTicks<<'\n';
    }
};
} // namespace labels

#ifndef M12_LABEL_TEST
int main(int argc,char **argv) {
    if (argc!=6)
        throw std::runtime_error("M11_window M12_window period finish_tick M11_options");
    std::string src=std::string(argv[1])+"/", dest=std::string(argv[2])+"/";
    U period=std::stoull(argv[3]),finish=std::stoull(argv[4]);
    Profile cfg{};
    std::ifstream options(argv[5]);
    while (cfg.next(options) && cfg.name!="compact_unlimited") {}
    if (cfg.name!="compact_unlimited" || cfg.service!=128 || cfg.routes!=41 ||
        cfg.schedule || cfg.pages || cfg.control)
        throw std::runtime_error("expected M11 compact_unlimited contract");
    labels::Rules rules(cfg,period);
    auto loads=read<Load>(src+"load.bin");
    auto fragments=read<Byte>(src+"fragments.bin");
    auto anchors=read<Header>(dest+"anchors.bin");
    assert(fragments.size()==loads.size() && !anchors.empty());
    std::vector<labels::Covered> hit(2*loads.size());
    std::array<labels::Totals,4> stats;
    std::ifstream in(src+"events.bin",std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    std::ofstream out(dest+"labels.part",std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    Header event;
    auto advance=[&]() {
        if (in.peek()==std::char_traits<char>::eof()) return false;
        in.read(reinterpret_cast<char*>(&event),sizeof event);
        return true;
    };
    bool current=advance();
    std::vector<Match> batch;
    U prev=0;
    for (const auto &h:anchors) {
        assert(h.tap<=Fill && h.tick>=prev && h.tick<=finish &&
               h.ordinal==stats[h.tap].events);
        prev=h.tick;
        labels::Row y;
        if (current && h.ordinal==event.ordinal && h.tap==event.tap) {
            if (h.tick!=event.tick || h.commits!=event.commits)
                throw std::runtime_error("dense and sparse timestamps or prefixes differ");
            batch.resize(event.size);
            in.read(reinterpret_cast<char*>(batch.data()),sizeof(Match)*event.size);
            y=rules.label(h,batch,loads,hit);
            current=advance();
        }
        bool eligible=h.tap!=Fill || h.size;
        bool tail=h.tick+cfg.span*period>finish;
        stats[h.tap].add(y,eligible,tail);
        stats.back().add(y,eligible,tail);
        out.write(reinterpret_cast<const char*>(&y),sizeof y);
    }
    if (current) throw std::runtime_error("unmatched sparse M11 event");
    out.close();
    for (I i=0;i<loads.size();++i) if (loads[i].gap()) {
        assert(fragments[i]>=1 && fragments[i]<=3);
        for (I j=0;j<stats.size();++j)
            stats[j].credit(hit[i],hit[i+loads.size()],fragments[i],
                            j==3?7:1u<<j,loads[i].stall);
    }
    std::ofstream totals(dest+"label_stats.csv");
    totals<<"tap,events,eligible,tail_events,can_name,timely128,timelyObs,multi128,"
          <<"multiObs,only128,onlyObs,contributions128,median_lead,median_service,"
          <<"whole128,whole128_ticks,wholeObs,wholeObs_ticks\n";
    for (I i=0;i<stats.size();++i)
        stats[i].write(totals,i==3?"all":std::string(1,"CPF"[i]));
    totals.close();
    if (!totals) throw std::runtime_error("could not write label totals");
}
#endif

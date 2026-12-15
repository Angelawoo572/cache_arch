// Causal feedback export. Only committed Fast-gap flags, returned data timing
// and the missing-fragment mask enter a state update. Keep D32 labels out.
#include "trigger_common.hh"

namespace feedback_export {
using namespace study;
struct Update {
    U pc,line;
    I published,issue,due;
    Byte need,pad[3];
};
static_assert(sizeof(Update)==32);

struct Feedback {
    std::vector<Update> records;
    U gaps=0,invalid=0,prewindow=0,unknown=0,both=0,secondOnly=0;
    void collect(const std::vector<Load> &loads,const std::vector<Byte> &frags,
                 U period,U base,U delay) {
        assert(loads.size()==frags.size());
        for(size_t i=0;i<loads.size();++i) {
            const auto &x=loads[i];
            if(!x.gap()) continue;
            ++gaps;
            if(!x.issue || x.issue>x.commit) { ++invalid; continue; }
            if(x.issue/period<base) { ++prewindow; continue; }
            const U issue=x.issue/period-base;
            // A zero duration is an unobservable service deadline. Keep the
            // gap for history and never award a timely hit to a zero deadline.
            const U due=x.service && x.service<=x.issue ? (x.issue-x.service)/period:0;
            const U publish=ceilDiv(std::max(x.commit,x.issue+x.service),period)-base+delay;
            assert(publish<UINT32_MAX && issue<=publish);
            const Byte need=frags[i];
            assert(need>=1 && need<=3);
            both+=need==3;
            secondOnly+=need==2;
            unknown+=!x.service;
            records.push_back({x.pc,x.va>>6,I(publish),I(issue),I(due>base?due-base:0),need,{}});
        }
        std::stable_sort(records.begin(),records.end(),
            [](const Update &a,const Update &b){return a.published<b.published;});
        assert(records.size()+invalid+prewindow==gaps);
    }
};

std::vector<I> queries(const std::vector<Header> &h,const std::vector<Byte> &gate,U period,U base,U ii) {
    assert(h.size()==gate.size());
    std::vector<I> out;
    for(size_t i=0;i<h.size();++i) {
        if(!(gate[i]&1)) continue;
        U t=ceilDiv(h[i].tick,period)-base;
        assert(t<UINT32_MAX && (out.empty() || t>=out.back()+ii));
        out.push_back(I(t));
    }
    return out;
}

template<class T> void save(const std::string &file,const std::vector<T> &rows) {
    std::ofstream out(file,std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(T));
    out.close();
}
} // namespace feedback_export

#ifndef FEEDBACK_EVENTS_TEST
int main(int argc,char **argv) {
    using namespace feedback_export;
    if(argc!=9) throw std::runtime_error(
        "usage: feedback_events m11 anchors gate out period enable publish_delay query_ii");
    std::string src=std::string(argv[1])+"/",out=std::string(argv[4])+"/";
    U period=std::stoull(argv[5]),base=16*(std::stoull(argv[6])/period/16);
    Feedback f;
    f.collect(read<Load>(src+"load.bin"),read<Byte>(src+"fragments.bin"),period,base,std::stoul(argv[7]));
    auto q=queries(read<Header>(argv[2]),read<Byte>(argv[3]),period,base,std::stoul(argv[8]));
    save(out+"updates.bin",f.records);
    save(out+"queries.bin",q);
    std::cout<<f.gaps<<','<<f.records.size()<<','<<f.invalid<<','<<f.prewindow<<','<<f.unknown
             <<','<<f.both<<','<<f.secondOnly<<','<<q.size()<<'\n';
}
#endif

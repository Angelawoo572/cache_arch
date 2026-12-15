// Split the immutable admission trace from the offline P/F outcome graph.
// Clock fields count cycles from the frozen issuer's aligned epoch origin.
#define ADDRESS_TARGETS_TEST
#include "address_targets.cc"

namespace booking {
using namespace m12;

struct Request {
    I at, slot, index, end;  // first old slot, UINT32_MAX for rejected requests
    Byte tap, width, pad[2];
};
struct Profile {
    I id, deadline, issue;
    Byte lane, pad[3];  // old P/F projection index, even if that line arrived late
};
static_assert(sizeof(Request)==20 && sizeof(Profile)==16);

struct Stream {
    std::vector<Request> events;
    std::vector<Profile> graph;
    void append(const Dataset &data, I index, I slot, Byte width) {
        const auto &x=data.events[index];
        if(x.tap!=Commit) {
            for(I j=index?data.events[index-1].end:0;j<x.end;++j) {
                const auto &e=data.edges[j];
                if(e.preset<width)
                    graph.push_back({e.id,e.observedDeadline,e.issue,e.preset,{}});
            }
        }
        assert(graph.size()<=UINT32_MAX);
        events.push_back({x.at,slot,index,I(graph.size()),Byte(x.tap),width,{}});
    }
};

struct Inputs {
    Stream selected,accepted;
    U commits=0,producers=0,fills=0,reserved=0;

    void extract(const Dataset &data,const Config &cfg,const std::vector<Byte> &gate,
                 const std::vector<I> &slots,const std::vector<address::Row> &reference) {
        assert(data.events.size()==gate.size() && cfg.outputs<255);
        Calendar old(data,cfg);
        size_t pos=0;
        for(I i=0;i<gate.size();++i) {
            if(!(gate[i]&2)) continue;
            const auto &e=data.events[i];
            const Byte width=e.tap==Fill ? cfg.outputs:1;
            const bool admitted=old.admit(e.at,readyCycle(e.at,e.tap,cfg),data.last,width);
            assert(admitted==(gate[i]==7));
            selected.append(data,i,admitted?old.slots[0]:UINT32_MAX,width);
            if(!admitted) continue;
            assert(pos+width<slots.size() && slots[pos]==i);
            for(I lane=0;lane<width;++lane) assert(old.slots[lane]==slots[pos+1+lane]);
            if(e.tap==Commit) {
                const auto &r=reference.at(commits);
                assert(r.at==e.at && r.slot==slots[pos+1] && r.event==i);
                ++commits;
            } else if(e.tap==Producer) ++producers;
            else ++fills;
            accepted.append(data,i,slots[pos+1],width);
            reserved+=width;
            pos+=width+1;
        }
        assert(pos==slots.size() && commits==reference.size());
    }

    // Do this in a separate pass using the stored CSR indices. No deadline is
    // consulted when building the request stream or assigning slots.
    void verify(const std::vector<I> &slots,const std::vector<address::Outcome> &gaps) const {
        std::vector<Byte> seen(gaps.size()), fixed(gaps.size());
        size_t pos=0;
        I j=0;
        for(const auto &r:accepted.events) {
            assert(r.index==slots.at(pos) && r.slot==slots.at(pos+1));
            for(;j<r.end;++j) {
                const auto &p=accepted.graph.at(j);
                assert(p.lane<r.width && r.tap!=Commit);
                I handoff=slots[pos+1+p.lane];
                Byte bit=1u<<(p.id&1);
                if(handoff<=p.deadline) seen.at(p.id/2)|=bit;
                if(U(handoff)+128<=p.issue) fixed.at(p.id/2)|=bit;
            }
            pos+=r.width+1;
        }
        assert(j==accepted.graph.size());
        for(size_t n=0;n<gaps.size();++n)
            assert(gaps[n].pf_obs==seen[n] && gaps[n].pf_fixed==fixed[n]);
    }
};
} // namespace booking

#ifndef BOOKING_EXTRACT_TEST
int main(int argc,char **argv) {
    using namespace booking;
    if(argc!=12) throw std::runtime_error(
        "usage: booking_extract m11 m12 frozen address out period enable decision width interval queue");
    std::string src=std::string(argv[1])+"/", state=std::string(argv[2])+"/",
        saved=std::string(argv[3])+"/", prior=std::string(argv[4])+"/", out=std::string(argv[5])+"/";
    U period=std::stoull(argv[6]),enable=std::stoull(argv[7]);
    Config cfg{};
    cfg.decision=std::stoul(argv[8]);
    cfg.outputs=std::stoul(argv[9]);
    cfg.interval=std::stoul(argv[10]);
    cfg.queue=std::stoul(argv[11]);
    Dataset data;
    data.encode(read<Load>(src+"load.bin"),read<Byte>(src+"fragments.bin"),
                read<Header>(state+"anchors.bin"),read<Byte>(src+"events.bin"),
                read<Epoch>(src+"issuer.bin"),period,enable);
    auto slots=read<I>(saved+"slots.bin");
    Inputs result;
    result.extract(data,cfg,read<Byte>(saved+"gate.u8"),slots,read<address::Row>(prior+"rows.bin"));
    result.verify(slots,read<address::Outcome>(prior+"gaps.bin"));
    address::save(out+"accepted.bin",result.accepted.events);
    address::save(out+"prof.bin",result.accepted.graph);
    address::save(out+"chooser.bin",result.selected.events);
    address::save(out+"chooser_prof.bin",result.selected.graph);
    std::cout<<result.selected.events.size()<<','<<result.accepted.events.size()<<','
             <<result.reserved<<','<<result.commits<<','<<result.producers<<','<<result.fills<<','
             <<result.accepted.graph.size()<<','<<result.selected.graph.size()<<','<<data.gaps.size()<<'\n';
}
#endif

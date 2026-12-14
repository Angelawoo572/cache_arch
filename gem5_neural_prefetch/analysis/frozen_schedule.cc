// Lock admissions and reservations before evaluating any address predictor.
// The schedule consumes the trigger stream, two score bytes per event and
// conventional capacity. No future demand, label, service or match file is read.
#define NEURAL_ISSUER_TEST
#include "neural_issuer.cc"

namespace {
enum Mark : Byte { Queried=1, Selected=2, Accepted=4 };

struct Totals {
    U events, eligible, queries, selected=0, accepted=0, reserved=0;
};

Totals schedule(const std::vector<Header> &h, const std::vector<Epoch> &fast,
                const std::vector<Score> &scores, U period, U enable,
                unsigned utility, unsigned risk, unsigned queryII, const Config &z,
                std::ostream &mask, std::ostream &slots) {
    if (h.empty() || h.size()>UINT32_MAX || !period || !z.outputs || !z.queue || !z.interval)
        throw std::runtime_error("invalid schedule input");
    const U first=enable/period/16, base=16*first;
    if (h.front().tick/period<base || ceilDiv(h.back().tick,period)-base>=UINT32_MAX)
        throw std::runtime_error("anchor outside schedule clock");
    Dataset d;
    d.last=h.back().tick/period-base;
    d.capacity.assign(d.last/16+1,2);
    for (const auto &e:fast) {
        if (e.epoch>=first && e.epoch-first<d.capacity.size()) {
            assert(e.used<=2);
            d.capacity[e.epoch-first]=2-e.used;
        }
    }
    d.capacity[0]=0;

    Port port(h,period,queryII);
    Bytes chosen=port.filter(scores,utility,risk);
    Totals n{h.size(),port.eligible,port.queries};
    Calendar cal(d,z);
    for (I i=0;i<h.size();++i) {
        if (!chosen[i]) continue;
        const auto &a=h[i];
        assert(a.tap<=Fill);
        ++n.selected;
        port.mask[i]|=Selected;
        I at=ceilDiv(a.tick,period)-base, width=a.tap==Fill ? z.outputs : 1;
        if (!cal.admit(at,readyCycle(at,a.tap,z),d.last,width)) continue;
        ++n.accepted;
        n.reserved+=width;
        port.mask[i]|=Accepted;
        // One u32 event ID then width u32 handoff cycles from the aligned
        // epoch boundary. The anchor tap fixes the number of booked slots.
        slots.write(reinterpret_cast<const char*>(&i),sizeof i);
        slots.write(reinterpret_cast<const char*>(cal.slots.data()),width*sizeof(I));
    }
    mask.write(reinterpret_cast<const char*>(port.mask.data()),port.mask.size());
    return n;
}
} // namespace

#ifndef FROZEN_SCHEDULE_TEST
int main(int argc,char **argv) {
    if (argc!=14) throw std::runtime_error(
        "usage: frozen_schedule state_dir trigger_dir period enable_tick scores.u8 "
        "utility_cut risk_cut decision_cycles query_ii fill_width launch_ii queue outdir");
    auto anchors=read<Header>(std::string(argv[1])+"/anchors.bin");
    auto fast=read<Epoch>(std::string(argv[2])+"/issuer.bin");
    auto scores=read<Score>(argv[5]);
    Config z{};
    z.decision=std::stoul(argv[8]);
    z.outputs=std::stoul(argv[10]);
    z.interval=std::stoul(argv[11]);
    z.queue=std::stoul(argv[12]);
    std::filesystem::path dir(argv[13]);
    std::filesystem::create_directories(dir);
    std::ofstream mask(dir/"gate.u8",std::ios::binary), slots(dir/"slots.bin",std::ios::binary);
    mask.exceptions(std::ios::failbit|std::ios::badbit);
    slots.exceptions(std::ios::failbit|std::ios::badbit);
    Totals n=schedule(anchors,fast,scores,std::stoull(argv[3]),std::stoull(argv[4]),
                      std::stoul(argv[6]),std::stoul(argv[7]),std::stoul(argv[9]),z,mask,slots);
    mask.close();
    slots.close();
    std::cout<<n.events<<','<<n.eligible<<','<<n.queries<<','<<n.selected<<','
             <<n.accepted<<','<<n.reserved<<'\n';
}
#endif

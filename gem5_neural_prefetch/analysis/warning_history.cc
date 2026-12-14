// Replay the published M9 relation table with its observation delay.
// Inputs are retired loads from the *Fast* execution in commit order.
#include <algorithm>
#include <array>
#include <cstdint>
#include "m9_detector.hh"

using U = uint64_t;

struct History {
    U pc=0, count=0, stamp=0, address=0, value=0;
    int64_t step=0;
    unsigned stable=0, bytes=0;
    uint32_t gap=0, stride=0, spp=0, late=0;
    std::array<U,32> times{}, service{};
    U total=0;
};

extern "C" void replay(const U* loads, const U* times, const uint8_t* state,
                       const U* selected, U n, U size, U period, float* result)
{
    std::array<History,64> history{};
    auto slot = [&](U pc) -> History& {
        return history[(pc ^ (pc >> 5) ^ (pc >> 11)) & 63];
    };
    m9::Detector detector;
    U ready=0, pick=0;
    auto width=[](const U* a) -> unsigned {
        return (a[3] & 0x600) ? 0 : a[3]&255;
    };
    for (U i=0; i<n && pick<size; ++i) {
        const U* t=times+i*9;
        const U* a=loads+i*5;
        const U now=t[7];
        while (ready<i && times[ready*9+7]+period*m9::Detector::ObserveCycles<now) {
            const U* d=loads+5*ready++;
            detector.observe(d[1],d[2],d[4],width(d));
        }
        auto& h=slot(a[1]);
        if (!h.count || h.pc!=a[1]) {
            h={};
            h.pc=a[1];
        }
        const unsigned outcome=state[i];
        h.gap=(h.gap<<1) | ((outcome & 3)!=0);
        h.late=(h.late<<1) | ((outcome & 2)!=0);
        h.stride=(h.stride<<1) | ((outcome & 4)!=0);
        h.spp=(h.spp<<1) | ((outcome & 8)!=0);
        const U elapsed = t[5] && t[5]<=now && t[4] && t[4]<=t[5] ? (t[5]-t[4])/period : 0;
        const U idx=h.count%32;
        h.total=h.total-h.service[idx]+elapsed;
        h.service[idx]=elapsed;
        h.times[idx]=now;
        const int64_t step=int64_t(a[2]-h.address);
        h.stable=h.count && step==h.step ? std::min(h.stable+1,255u) : 0;
        h.step=step;
        ++h.count;
        h.stamp=now;
        h.address=a[2];
        h.value=a[4];
        h.bytes=width(a);
        if (i!=selected[pick]) continue;

        float* x=result+pick++*20;
        const U used=std::min<U>(h.count,32);
        const U span=now-h.times[h.count<32 ? 0 : h.count%32];
        const float mean=static_cast<float>(h.total)/used;
        const float interval=used>1 ? float(span)/period/(used-1) : 0;
        x[0]=outcome & 3 ? 1 : 0;
        x[1]=__builtin_popcount(h.gap & 255);
        x[2]=__builtin_popcount(h.gap >> 8);
        x[3]=__builtin_popcount(h.late);
        x[4]=__builtin_popcount(h.stride);
        x[5]=__builtin_popcount(h.spp);
        x[6]=used;
        x[7]=mean;
        x[8]=interval;
        x[9]=mean/std::max(1.f,interval);

        // Keep exact producer values in the tagged history. Expose only
        // summaries and the page comparison of a confirmed integer transform.
        U closest=0;
        detector.all([&](const m9::Relation& r) {
            if (r.producer==a[1] && r.consumer!=a[1]) ++x[10];
            if (r.consumer!=a[1] || r.producer==a[1]) return;
            ++x[11];
            const auto& p=slot(r.producer);
            if (p.pc!=r.producer || !p.count || p.bytes!=r.bytes || p.stamp<=closest) return;
            closest=p.stamp;
            x[12]=1;
            x[13]=float(now-p.stamp)/period;
            x[14]=p.stable;
            x[15]=r.shift;
            x[16]=(r.apply(p.value)>>12)!=(a[2]>>12);
            x[17]=p.value & 255;
            x[18]=(p.address>>12)!=(a[2]>>12);
            x[19]=p.pc & 65535;
        });
    }
}

#pragma once
#include "b_indicator.hh"
#include <cstdint>

namespace paths {
// A read-only classifier can issue a permit only after its scheduled score
// is ready. The permit belongs to a producer occurrence, including a merge
// with a root issued by another occurrence.
struct Test {
    unsigned utility=0,risk=0;
    bool accepts(indicator::Score x) const {
        return x.utility>=utility && x.risk>=risk;
    }
};
struct Permit {
    uint32_t owner=UINT32_MAX,cycle=UINT32_MAX;
    bool valid(uint32_t origin,uint32_t when) const {
        return owner==origin && cycle!=UINT32_MAX && cycle<=when;
    }
};
inline Permit authorize(const Test &test,indicator::Score score,uint32_t id,uint32_t ready){
    if(ready==UINT32_MAX || !test.accepts(score))return {};
    return {id,ready};
}
} // namespace paths

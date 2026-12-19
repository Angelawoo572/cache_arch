// What paths A and C borrow from the joint path: the issuer, one MAC unit,
// one decision queue, one counter file and one clock origin. Neither path
// owns a reservation, so splitting them cannot change a reservation.
#pragma once
#include "m9_engine.hh"
#include <functional>
#include <map>
#include <string>

namespace brain {
using U=uint64_t;
using I=uint32_t;
struct Shared {
    m9::Engine &engine;
    std::map<std::string,U> &count;
    const U &base; // Cycle of the first retired load.
    // Start, MACs, initiation interval, latency and unit name. Returns the
    // completion time or UINT32_MAX when the reservation queue is full.
    std::function<I(I,I,I,I,const char*)> reserve;
    // The decision queue also holds the Indicator's and B's pending work.
    std::function<bool()> full;
    I time(U now)const{return I(now-base);}
};
} // namespace brain

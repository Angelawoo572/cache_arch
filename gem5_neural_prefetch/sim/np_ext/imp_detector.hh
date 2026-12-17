// Yu et al., MICRO 2015, sections 3.2-3.3 and Table 2. The surrounding
// cache supplies Fast's stream prefetches and executes the returned plan.
// Only retired demand observations update the PT and IPD.
#pragma once

#include "m9_detector.hh"
#include <algorithm>
#include <array>
#include <cstdint>

namespace imp {

struct Plan {
    uint64_t root = 0;
    unsigned count = 0;
    std::array<m9::Relation, 4> first{}, second{};
};

class Detector {
    using U = uint64_t;
    static constexpr unsigned Entries = 16, Detectors = 4, Samples = 4;
    static constexpr int Shifts[] = {2, 3, 4, -3};
    static constexpr unsigned Threshold = 2, Saturation = 7;
    enum Kind { Empty, Stream, Way, Level };

    struct Retry {
        unsigned failures = 0, wait = 0;
        void backoff() {
            wait = 1u << failures;
            if (failures < 7) ++failures;
        }
    };

    // A stream's primary transform occupies its own PT entry. Both ways
    // can own one second level. All four nodes compete for the same 16 slots.
    struct Entry {
        Kind kind = Empty;
        unsigned owner = Entries;
        U pc = 0, last = 0, delta = 0, stride = 0, touched = 0;
        unsigned width = 0;
        m9::Relation rel{};
        U index = 0;
        unsigned hits = 0;
        bool matched = false;
        Retry retry[2]{}; // stream or second way, and second level
    };
    struct Trial {
        unsigned owner = Entries;
        bool level = false, second = false;
        unsigned width = 0, size = 0;
        U first = 0, next = 0, touched = 0;
        U base[Samples][4]{};
    };

    unsigned maxDistance;
    // Timestamps implement fully associative LRU. Only their order matters.
    U clock = 0;
    std::array<Entry, Entries> pt{};
    std::array<Trial, Detectors> ipd{};

    unsigned child(unsigned owner, Kind kind) const {
        for (unsigned i = 0; i < Entries; ++i)
            if (pt[i].kind == kind && pt[i].owner == owner) return i;
        return Entries;
    }

    void erase(unsigned slot) {
        for (auto &t : ipd)
            if (t.owner == slot) t = {};
        for (unsigned i = 0; i < Entries; ++i)
            if (pt[i].owner == slot) erase(i);
        pt[slot] = {};
    }

    // Installing a secondary entry cannot evict its own ancestor.
    unsigned reserve(unsigned owner = Entries) {
        unsigned victim = Entries;
        for (unsigned i = 0; i < Entries; ++i) {
            if (pt[i].kind == Empty) return i;
            if (i == owner || (owner < Entries && i == pt[owner].owner)) continue;
            if (victim == Entries || pt[i].touched < pt[victim].touched) victim = i;
        }
        ++stats.evictions;
        erase(victim);
        return victim;
    }

    unsigned stream(U pc, unsigned width) const {
        for (unsigned i = 0; i < Entries; ++i)
            if (pt[i].kind == Stream && pt[i].pc == pc && pt[i].width == width)
                return i;
        return Entries;
    }

    // The third index closes an unsuccessful trial. A failed stream skips
    // 1, 2, 4, ... up to 128 opportunities before trying again.
    void train(unsigned owner, bool level, U value, unsigned width) {
        Retry &r = pt[owner].retry[level];
        if (r.wait) {
            --r.wait;
            return;
        }
        Trial *oldest = &ipd.front();
        for (auto &t : ipd) {
            if (t.owner == owner && t.level == level) {
                if (!t.second && t.width == width) {
                    t.second = true;
                    t.next = value;
                    t.touched = ++clock;
                } else {
                    ++stats.failures;
                    t = {};
                    r.backoff();
                }
                return;
            }
            if (t.touched < oldest->touched) oldest = &t;
        }
        if (oldest->owner != Entries) {
            ++stats.full;
            pt[oldest->owner].retry[oldest->level].backoff();
        }
        ++stats.allocations;
        *oldest = {};
        oldest->owner = owner;
        oldest->level = level;
        oldest->width = width;
        oldest->first = value;
        oldest->touched = ++clock;
    }

    void install(Trial &t, U consumer, U base, int shift) {
        auto &p = pt[t.owner];
        Kind kind = t.level ? Level : p.rel.bytes ? Way : Stream;
        unsigned slot = kind == Stream ? t.owner : reserve(t.owner);
        auto &e = pt[slot];
        if (kind == Stream) {
            ++stats.primary;
        } else {
            if (kind == Way) ++stats.ways;
            else ++stats.levels;
            e.kind = kind;
            e.owner = t.owner;
        }
        U producer = t.level ? p.rel.consumer : p.pc;
        e.rel = {producer, consumer, base, t.width, shift, 0};
        e.index = t.next;
        e.matched = true; // Detection is not a confidence hit (paper Fig. 5).
        e.touched = ++clock;
        p.retry[t.level] = {};
        t = {};
    }

    void miss(Trial &t, U pc, U va) {
        const auto &p = pt[t.owner];
        // An index advancing its own trial ends the old opportunity.
        if (!t.level && p.pc == pc) return;
        if (t.level && !p.matched && p.rel.apply(p.index) == va) return;
        if (!t.second) {
            if (t.size == Samples) return;
            for (unsigned k = 0; k < 4; ++k)
                t.base[t.size][k] = va - m9::Relation::offset(t.first, Shifts[k]);
            ++t.size;
            return;
        }
        for (unsigned k = 0; k < 4; ++k) {
            int s = Shifts[k];
            U offset = m9::Relation::offset(t.next, s);
            // Repeated constants provide no evidence for a scale.
            if (offset == m9::Relation::offset(t.first, s)) continue;
            U base = va - offset;
            if (!t.level && p.rel.bytes && p.rel.shift == s && p.rel.base == base)
                continue; // A second way must describe a different address.
            for (unsigned j = 0; j < t.size; ++j) {
                if (t.base[j][k] == base) {
                    install(t, pc, base, s);
                    return;
                }
            }
        }
    }

    void advance(unsigned slot, U value) {
        auto &e = pt[slot];
        if (!e.matched) {
            ++stats.misses;
            if (e.hits) {
                --e.hits;
            } else {
                // A counter underflow releases a stale transform. Keep
                // the root PC and stride so its next trial can start here.
                if (e.kind == Stream) {
                    Entry old = e;
                    erase(slot);
                    e.kind = Stream;
                    e.pc = old.pc;
                    e.last = old.last;
                    e.stride = old.stride;
                    e.delta = old.delta;
                    e.width = old.width;
                    e.touched = old.touched;
                } else {
                    erase(slot);
                }
                return;
            }
        }
        e.index = value;
        e.matched = false;
    }

  public:
    struct Counters {
        U allocations = 0, failures = 0, full = 0;
        U primary = 0, ways = 0, levels = 0;
        U matches = 0, misses = 0, evictions = 0;
    } stats;

    explicit Detector(unsigned distance) : maxDistance(distance) {}

    void observe(U pc, U va, U value, unsigned bytes, bool l1Miss) {
        bool valid = bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8;
        if (valid && bytes < 8) value &= (U(1) << (8 * bytes)) - 1;

        if (l1Miss)
            for (auto &t : ipd)
                if (t.owner != Entries) miss(t, pc, va);

        // All accesses, including cache hits, can confirm a transform.
        // A single index earns at most one confirmation per way.
        unsigned parents = 0;
        for (unsigned i = 0; i < Entries; ++i) {
            auto &e = pt[i];
            if (!e.rel.bytes || e.matched || e.rel.apply(e.index) != va) continue;
            e.matched = true;
            if (e.hits < Saturation) ++e.hits;
            e.touched = ++clock;
            ++stats.matches;
            if (e.kind != Level && valid) parents |= 1u << i;
        }
        // Publish new child indices only after all comparisons. A child
        // predicting this same VA must wait for a later demand to confirm it.
        while (parents) {
            unsigned i = __builtin_ctz(parents);
            parents &= parents - 1;
            unsigned next = child(i, Level);
            if (next != Entries) advance(next, value);
            else train(i, true, value, bytes);
        }
        if (!valid) return;
        unsigned pos = stream(pc, bytes);
        if (pos == Entries) {
            pos = reserve();
            auto &e = pt[pos];
            e.kind = Stream;
            e.pc = pc;
            e.width = bytes;
            e.last = va;
            e.touched = ++clock;
            return;
        }
        auto &e = pt[pos];
        e.touched = ++clock;
        // Two consecutive equal nonzero byte deltas establish a stream.
        // A single jump changes the position but preserves the old stride.
        U delta = va - e.last;
        if (delta && delta == e.delta) e.stride = delta;
        e.delta = delta;
        e.last = va;
        if (!e.stride) return;
        if (e.rel.bytes) advance(pos, value);
        unsigned way = child(pos, Way);
        if (way != Entries) advance(way, value);
        else train(pos, false, value, bytes);
    }

    Plan lookup(U pc, U va, unsigned bytes) const {
        Plan plan;
        unsigned root = stream(pc, bytes);
        if (root == Entries || !maxDistance) return plan;
        unsigned confidence = 0;
        for (unsigned slot : {root, child(root, Way)}) {
            if (slot == Entries || pt[slot].hits <= Threshold) continue;
            const auto &e = pt[slot];
            unsigned i = plan.count++;
            plan.first[i] = e.rel;
            confidence = std::max(confidence, e.hits);
            unsigned next = child(slot, Level);
            if (next != Entries && pt[next].hits > Threshold)
                plan.second[i] = pt[next].rel;
        }
        if (plan.count) {
            unsigned lead = std::max(1u, maxDistance * confidence / Saturation);
            plan.root = va + pt[root].stride * lead;
        }
        return plan;
    }
};

} // namespace imp

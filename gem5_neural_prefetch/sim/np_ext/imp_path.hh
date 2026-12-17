// Full-line IMP adaptation for the shared Fast + L2 issue experiment.
// The detector learns from committed values. Lookup starts at demand access,
// before the current index returns. Future values come from the cache only.
#pragma once

#include "imp_detector.hh"
#include "online_path.hh"

namespace imp {

class Path final : public online::Interface {
    using U = uint64_t;
    struct Load {
        U seq = 0;
        bool miss = false;
    };
    struct Update {
        U ready, pc, va, value;
        unsigned bytes;
        bool miss;
    };
    struct Counters {
        U loads = 0, reads = 0, misses = 0, missing = 0, collisions = 0;
        U updates = 0, dropped = 0, offers = 0, admitted = 0;
        U pairs = 0, chains = 0, roots = 0, children = 0, grandchildren = 0;
    } counts;
    static constexpr unsigned Entries = 256; // Same number of tags as ROB entries.
    unsigned updateCapacity = 8;
    static constexpr unsigned LaunchSpacing = 4, OutputCapacity = 8;
    std::array<Load, Entries> loads{};
    std::deque<Update> pending;
    unsigned distance;
    Detector detector;
    m9::Engine &issuer;

    static unsigned readDistance(std::istream &in) {
        unsigned n = 0;
        if (!(in >> n) || !n || n > 128)
            throw std::runtime_error("Expected imp1 and a maximum index distance");
        return n;
    }

  public:
    Path(std::istream &in, m9::Engine &port)
        : distance(readDistance(in)), detector(distance), issuer(port) {
        in >> std::ws;
        if (!in.eof()) {
            std::string extra;
            if (!(in >> updateCapacity) || !updateCapacity || (in >> extra))
                throw std::runtime_error("Expected the number of pending IMP updates");
        }
        // Same launch spacing and output capacity as the installed neural path.
        issuer.learnedLimits(LaunchSpacing, OutputCapacity, 0);
    }

    void demand(U now, U seq, U pc, U va, unsigned bytes, bool miss) override {
        if (!seq) return;
        auto &slot = loads[seq % Entries];
        if (slot.seq == seq) {
            slot.miss |= miss; // Merge split demand fragments.
            return;
        }
        counts.collisions += slot.seq != 0;
        slot = {seq, miss};
        ++counts.reads;
        auto p = detector.lookup(pc, va, bytes);
        if (!p.count) return;
        ++counts.offers;
        counts.pairs += p.count > 1;
        counts.chains += p.second[0].bytes || p.second[1].bytes;
        const U ready = now + m9::Detector::LookupCycles;
        counts.admitted += issuer.predictList(now, ready, pc, p.root, seq,
                                               p.first, p.second, p.count);
    }

    void commit(U now, U seq, U pc, U va, U value, unsigned bytes, U) override {
        ++counts.loads;
        auto &slot = loads[seq % Entries];
        if (!seq || slot.seq != seq) {
            ++counts.missing;
            return;
        }
        const bool miss = slot.miss;
        slot = {};
        counts.misses += miss;
        if (pending.size() == updateCapacity) {
            ++counts.dropped;
            return;
        }
        U ready = now + m9::Detector::ObserveCycles;
        if (!pending.empty()) ready = std::max(ready, pending.back().ready + 1);
        pending.push_back({ready, pc, va, value, bytes, miss});
        if (pending.size() == 1) issuer.wakePlan(ready);
    }

    void tick(U now) override {
        while (!pending.empty() && pending.front().ready <= now) {
            const auto &r = pending.front();
            detector.observe(r.pc, r.va, r.value, r.bytes, r.miss);
            ++counts.updates;
            pending.pop_front();
        }
        if (!pending.empty()) issuer.wakePlan(pending.front().ready);
    }

    void issued(U, const m9::Request &r) override {
        if (r.source == m9::PointerPlan) ++counts.roots;
        else {
            ++counts.children;
            counts.grandchildren += r.hop > 1;
        }
    }

    void reset() override {
        counts = {};
        detector.stats = {}; // Keep the warmed streams and pending updates.
    }
    void complete(U, U) override {}
    void mark(U, unsigned) override {}
    void used(U, U) override {}

    void report(std::map<std::string, U> &f) override {
        const auto &d = detector.stats;
        f["imp_distance"] = distance;
        f["imp_output_capacity"] = OutputCapacity;
        f["imp_launch_spacing"] = LaunchSpacing;
        f["imp_update_capacity"] = updateCapacity;
        f["imp_reads"] = counts.reads;
        f["imp_l1_misses"] = counts.misses;
        f["imp_unobserved"] = counts.missing;
        f["imp_slot_replacements"] = counts.collisions;
        f["imp_updates"] = counts.updates;
        f["imp_update_drops"] = counts.dropped;
        f["imp_ipd_allocations"] = d.allocations;
        f["imp_ipd_failures"] = d.failures;
        f["imp_ipd_full"] = d.full;
        f["imp_primary"] = d.primary;
        f["imp_ways"] = d.ways;
        f["imp_levels"] = d.levels;
        f["imp_matches"] = d.matches;
        f["imp_misses"] = d.misses;
        f["imp_evictions"] = d.evictions;
        f["imp_offers"] = counts.offers;
        f["imp_admitted"] = counts.admitted;
        f["imp_two_way"] = counts.pairs;
        f["imp_two_level"] = counts.chains;
        f["imp_second_level_sent"] = counts.grandchildren;
        // These keys count traffic on the common supplemental port.
        f["learned_loads"] = counts.loads;
        f["learned_local_sent"] = 0;
        f["learned_roots_sent"] = counts.roots;
        f["learned_children_sent"] = counts.children;
        f["learned_macs"] = 0;
    }
};

} // namespace imp

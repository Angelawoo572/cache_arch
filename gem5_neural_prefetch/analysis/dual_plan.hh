// One decoder call for the whole list. Scores name future producer
// elements. A consumer address still depends on actual returned bytes.
#pragma once

#include "dual_head.hh"

namespace dual {

struct Plan {
    struct Timing { unsigned macs, ii, latency; };
    struct Pick { unsigned left, right; bool disagree; };
    Head net;
    Timing costs[2]{};
    std::array<unsigned, 16> distance{};
    enum class Sharing { Sum, Max, Split } sharing = Sharing::Sum;
    bool pairsOnly = false;

    void load(std::istream &in) {
        std::string file, kind;
        in >> file >> kind >> pairsOnly;
        net.load(file);
        if (kind == "max") sharing = Sharing::Max;
        else if (kind == "split") sharing = Sharing::Split;
        else if (kind != "sum") throw std::runtime_error("unknown producer sharing mode");
        for (unsigned i = 0; i < net.n; ++i)
            if (!(in >> distance[i]) || !distance[i] || distance[i] > 255)
                throw std::runtime_error("producer distance");
        for (auto &t : costs)
            if (!(in >> t.macs >> t.ii >> t.latency) || !t.ii || t.latency < t.ii)
                throw std::runtime_error("decoder timing");
    }

    Pick select(const std::array<::route::Vector, 4> &rows, unsigned count) const {
        const auto y = net.score(rows, count);
        auto best = [&](unsigned i) {
            return unsigned(std::max_element(y[i].begin(), y[i].begin()+net.n) - y[i].begin());
        };
        const unsigned a = best(0);
        if (count == 1) return {distance[a], distance[a], false};
        const unsigned b = best(1);
        if (sharing == Sharing::Split) return {distance[a], distance[b], a != b};
        auto joint = [&](unsigned i) -> int64_t {
            if (sharing == Sharing::Max) return std::max(y[0][i], y[1][i]);
            return int64_t(y[0][i]) + y[1][i];
        };
        unsigned j = 0;
        for (unsigned i = 1; i < net.n; ++i)
            if (joint(i) > joint(j)) j = i;
        return {distance[j], distance[j], a != b};
    }
};
} // namespace dual

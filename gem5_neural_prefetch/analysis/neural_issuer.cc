// Dense gate scores enter a single-port frontend. Only retrospective accounting
// can see the future demand graph. All policies use the same Fast calendar.
#define M12_REPLAY_TEST
#include "indicator_replay.cc"

using namespace study;
using namespace m12;
using X = std::array<uint16_t, 32>;
using Bytes = std::vector<Byte>;

struct Score { Byte utility, risk; };
static_assert(sizeof(Score) == 2);

struct Port {
    Bytes mask;
    U eligible = 0, queries = 0, next = 0;
    U byTap[3]{};

    Port(const std::vector<Header> &h, U period, unsigned interval) : mask(h.size()) {
        if (!interval) throw std::runtime_error("zero query interval");
        for (size_t i = 0; i < h.size(); ++i) {
            const auto &event = h[i];
            if (!event.size) continue; // untyped conventional fill
            ++eligible;
            const U t = ceilDiv(event.tick, period);
            if (t < next) continue;
            next = t + interval; // a rejected score still used the query port
            ++queries;
            ++byTap[event.tap];
            mask[i] = 1;
        }
    }

    Bytes filter(const std::vector<Score> &score, unsigned utility, unsigned risk) const {
        if (score.size() != mask.size()) throw std::runtime_error("score length mismatch");
        Bytes result(score.size());
        for (size_t i = 0; i < result.size(); ++i)
            result[i] = mask[i] & (score[i].utility >= utility) & (score[i].risk >= risk);
        return result;
    }
};

// Keep the held-out suffix only. Edges and targets use compact indices in
// the source trace, while the Fast issue calendar stays in absolute time.
void suffix(Dataset &d, const std::vector<Load> &loads, size_t first, U tick) {
    if (!tick) return;
    const auto offset = first ? d.events.at(first - 1).end : 0;
    d.events.erase(d.events.begin(), d.events.begin() + first);
    d.edges.erase(d.edges.begin(), d.edges.begin() + offset);
    for (auto &event : d.events) event.end -= offset;
    d.total = {};
    std::vector<I> remap(d.gaps.size(), UINT32_MAX);
    I old = 0;
    for (const auto &x : loads) {
        if (!x.gap()) continue;
        if (x.issue >= tick) {
            remap.at(old) = d.total.n;
            d.gaps[d.total.n] = d.gaps[old];
            d.total.record(d.gaps[old]);
        }
        ++old;
    }
    assert(old == d.gaps.size());
    d.gaps.resize(d.total.n);
    for (auto &edge : d.edges) {
        const auto i = remap.at(edge.id / 2);
        assert(i != UINT32_MAX);
        edge.id = 2 * i + (edge.id & 1);
    }
}

struct Pair {
    U gained = 0, lost = 0, common = 0;
    U gainedTicks = 0, lostTicks = 0, commonTicks = 0;

    Pair(const Dataset &d, const Bytes &current, const Bytes &reference, unsigned bit) {
        if (current.size() != d.gaps.size() || reference.size() != current.size())
            throw std::runtime_error("unmatched demand masks");
        for (size_t i = 0; i < current.size(); ++i) {
            if (current[i] & bit) {
                if (reference[i] & bit) { ++common; commonTicks += d.gaps[i].ticks; }
                else { ++gained; gainedTicks += d.gaps[i].ticks; }
            } else if (reference[i] & bit) {
                ++lost;
                lostTicks += d.gaps[i].ticks;
            }
        }
    }

    void print(const Counts &hit) const {
        assert(gained + common == hit.n && gainedTicks + commonTicks == hit.ticks);
        std::cout << ',' << gained << ',' << lost << ',' << common
                  << ',' << gainedTicks << ',' << lostTicks << ',' << commonTicks;
    }
};

#ifndef NEURAL_ISSUER_TEST
static constexpr auto fields =
    "gate,policy,timing,seed,decision,service,query_ii,utility_cutoff,risk_cutoff,choice,"
    "events,eligible,queries,"
    "selected,accepted,reserved,blocked_interval,blocked_queue,selected_positive,accepted_positive,"
    "gaps,stall_ticks,d32,d32_ticks,onset,onset_ticks,free,free_ticks,hit,hit_ticks,"
    "hit_d32,hit_d32_ticks,hit_onset,hit_onset_ticks,gained,lost,common,gained_ticks,lost_ticks,"
    "common_ticks,vs_tree_gained,vs_tree_lost,vs_tree_common,vs_tree_gained_ticks,"
    "vs_tree_lost_ticks,vs_tree_common_ticks,"
    "queries_C,selected_C,accepted_C,fragments_C,queries_P,selected_P,accepted_P,fragments_P,"
    "queries_F,selected_F,accepted_F,fragments_F\n";

int main(int argc, char **argv) {
    if (argc != 10) throw std::runtime_error(
        "usage: neural_issuer trigger_dir state_dir score_dir period enable_tick fill_width launch_ii queue split_tick");
    std::string src = std::string(argv[1]) + "/";
    std::string state = std::string(argv[2]) + "/";
    std::string scores = std::string(argv[3]) + "/";
    U period = std::stoull(argv[4]), enable = std::stoull(argv[5]);
    Config cfg{};
    cfg.outputs = std::stoul(argv[6]);
    cfg.interval = std::stoul(argv[7]);
    cfg.queue = std::stoul(argv[8]);

    cfg.cutoff = 1; // the dual-head predicate supplies a binary request
    U tick = std::stoull(argv[9]);
    auto h = read<Header>(state + "anchors.bin");
    const auto begin = std::lower_bound(h.begin(), h.end(), tick,
        [](const Header &a, U t) { return a.tick < t; });
    const size_t first = begin - h.begin();
    Bytes lanes(h.size() - first, 1);
    std::vector<Score> reactive(lanes.size());
    {
        auto x = read<X>(state + "x32.bin");
        if (h.size() != x.size()) throw std::runtime_error("state length mismatch");
        for (size_t i = first; i < h.size(); ++i) {
            assert(h[i].tap == x[i][0]);
            assert((h[i].size != 0) == (h[i].tap != Fill || x[i][23] > 0));
            if (h[i].tap == Fill) lanes[i - first] = cfg.outputs;
            reactive[i - first].utility = x[i][h[i].tap == Commit ? 8 : 9];
        }
    }
    Dataset data;
    {
        auto loads = read<Load>(src + "load.bin");
        data.encode(loads, read<Byte>(src + "fragments.bin"), h, read<Byte>(src + "events.bin"),
                    read<Epoch>(src + "issuer.bin"), period, enable);
        suffix(data, loads, first, tick);
    }
    h.erase(h.begin(), h.begin() + first);

    std::cout << fields;
    // Profiles with common timing begin with an unfiltered reference. Keep
    // just the current score file in memory, reusing it across gate policies.
    std::string policy, timing, model, stem;
    unsigned ii, seed, utility, risk;
    std::unordered_map<unsigned, Port> ports;
    std::array<unsigned, 3> reference{};
    Bytes all, hit;
    std::vector<Score> score;
    std::unordered_map<std::string, Bytes> trees;
    while (std::cin >> policy >> timing >> model >> seed >> utility >> risk
                    >> cfg.decision >> cfg.service >> ii) {
        auto &port = ports.try_emplace(ii, h, period, ii).first->second;
        std::array<unsigned, 3> key{cfg.decision, unsigned(cfg.service + 1), ii};
        if (model == "all") reference = key;
        else if (key != reference || all.empty()) throw std::runtime_error("missing reference");
        Bytes requests;
        if (model == "all") requests = port.mask;
        else if (model == "react") requests = port.filter(reactive, 1, 0);
        else {
            auto name = seed ? model + "_" + std::to_string(seed) : model;
            if (name != stem) {
                stem = name;
                score = read<Score>(scores + stem + ".u8");
                if (score.size() != h.size() + first) throw std::runtime_error(stem);
                score.erase(score.begin(), score.begin() + first);
            }
            requests = port.filter(score, utility, risk);
        }
        auto result = run(data, cfg, requests, lanes, &hit);
        if (model == "all") all = hit;
        // Compare hardware to the tree at its own cost. Seed, service and
        // decision rule stay aligned, even when the frontend differs.
        auto treeKey = policy + "/" + timing + "/" + std::to_string(seed) + "/"
                     + std::to_string(cfg.service);
        if (model == "tree" && policy != "sweep") trees[treeKey] = hit;
        const U chosen = result.selected[0] + result.selected[1] + result.selected[2];
        const U accepted = result.accepted[0] + result.accepted[1] + result.accepted[2];
        assert(chosen <= port.queries && chosen == accepted + result.blockedII + result.blockedQueue);
        for (unsigned bit : {1, 2}) {
            const Counts &c = bit == 1 ? result.packed : result.preset;
            const auto *useful = bit == 1 ? result.byTap : result.presetByTap;
            std::cout << model << ',' << policy << ',' << timing << ',' << seed
                      << ',' << cfg.decision << ',' << cfg.service
                      << ',' << ii << ',' << utility << ',' << risk
                      << ',' << (bit == 1 ? "packed" : "preset")
                      << ',' << h.size() << ',' << port.eligible << ',' << port.queries
                      << ',' << chosen << ',' << accepted << ',' << result.reserved
                      << ',' << result.blockedII << ',' << result.blockedQueue
                      << ',' << result.selectedPositive << ',' << result.acceptedPositive;
            data.total.write(std::cout);
            std::cout << ',' << result.free.n << ',' << result.free.ticks;
            c.write(std::cout);
            Pair(data, hit, all, bit).print(c);
            if (model != "all" && model != "react" && trees.count(treeKey))
                Pair(data, hit, trees.at(treeKey), bit).print(c);
            else std::cout << ",,,,,,";
            for (unsigned t = 0; t < 3; ++t)
                std::cout << ',' << port.byTap[t] << ',' << result.selected[t]
                          << ',' << result.accepted[t] << ',' << useful[t];
            std::cout << '\n';
        }
    }
    if (!std::cin.eof() || !std::cout) throw std::runtime_error("profile I/O");
}
#endif

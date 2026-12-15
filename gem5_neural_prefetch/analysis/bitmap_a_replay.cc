// Replay complete ranked sets. Ledger credits each whole load once, even when
// several output lines serve the same load. Preserve the original P/F orders.
#include "bitmap_a.hh"
#include "distance_state.hh"

namespace bitmap {
using namespace dist;

struct Result {
    Stats totals;
    U multi = 0, extra = 0, extraMatches = 0;
};

Result replay(const Record &r, Ledger &out, const Source &src, const Head &model, Timing t, bool rerank) {
    Result result;
    Stats &s = result.totals;
    Calendar cal(r.bus, r.cfg);
    Compute engine(r);
    Recent recent;
    Bank table(model.bank, src);
    // For the rank ablation the network still requests a set size. Order
    // by raw mass, preserving stable ties and the same recent-line check.
    Head order = model;
    order.kernel = 1;
    order.taps[0] = 1;
    order.context = {};
    order.cut = 0;
    out.begin();
    I ci = 0, from = 0;
    for (const auto &x : r.events) {
        const bool use = r.scope(x.at);
        if (x.tap != Commit) {
            const I ready = readyCycle(x.at, x.tap, r.cfg);
            if (cal.admit(x.at, ready, r.bus.last, x.width) && use) {
                s.pfSent += x.width;
                s.actual += x.width;
                s.pfMoves += cal.slots.front() != x.slot;
                for (I j = from; j < x.end; ++j) {
                    const auto &e = r.pf[j];
                    if (out.due(e) >= cal.slots[e.lane]) out.mark(e.id, true);
                }
            }
            from = x.end;
            continue;
        }
        if (x.slot == UINT32_MAX) {
            s.skipped += use;
            continue;
        }
        const auto &row = r.commits[ci];
        assert(row.event == x.index && row.slot == x.slot);
        const I ready = engine.reserve(x.at, t);
        const U line = src.meta[ci].line;
        int8_t features[MaxInputs];
        auto &entry = table.lookup(ci, x.at, features);
        Plan p = ready == UINT32_MAX ? Plan{} : model.predict(features, line, recent);
        if (rerank && p.n) {
            order.degree = p.n;
            p = order.predict(features, line, recent);
        }
        const bool sent = p.n && cal.admit(x.at, ready, r.bus.last, p.n);
        // The first issued line owns the one reward bit in each history stamp.
        // Every issued line participates in deduplication and deadline accounting.
        entry.add(model.bank, {line, x.at, sent ? cal.slots[0] : ready,
                              int8_t(sent ? p.delta[0] : 0), false});
        if (use) {
            ++s.candidates;
            s.atFirst += x.slot == readyCycle(x.at, x.tap, r.cfg);
            s.proposed += p.n;
            s.withdrawn += !p.n;
            result.multi += sent && p.n > 1;
        }
        if (sent) for (I rank = 0; rank < p.n; ++rank) {
            const int d = p.delta[rank];
            recent.push(line + d);
            if (!use) continue;
            const I slot = cal.slots[rank];
            ++s.issued;
            ++s.actual;
            s.shifted += slot != x.slot;
            s.delaySum += slot > x.slot ? slot - x.slot : 0;
            s.elapsed += slot - x.at;
            bool timely = false, late = false;
            for (I j = ci ? r.commits[ci - 1].end : 0; j < row.end; ++j) {
                const auto &e = r.edges[j];
                if (e.delta != d) continue;
                if (out.due(e) >= slot) {
                    out.mark(e.id);
                    timely = true;
                } else late = true;
            }
            s.cHits += timely;
            s.late += late && !timely;
            result.extra += rank > 0;
            result.extraMatches += rank > 0 && timely;
        }
        ++ci;
    }
    assert(ci == r.commits.size());
    s.queue = cal.blockedQueue;
    s.ii = cal.blockedII;
    s.macDrops = engine.queued;
    s.macWait = engine.wait;
    s.macWork = engine.ticks;
    out.finalize(s);
    return result;
}
} // namespace bitmap

int main(int argc, char **argv) {
    using namespace bitmap;
    const auto data = load(argc, argv);
    const Source src(data);
    Ledger ledger(data);
    std::string key, file;
    unsigned shared;
    bool counts, single, rerank, paced;
    std::cout << "key,multi,extra,extra_matches," << Stats::fields() << '\n';
    while (std::cin >> key >> file >> shared >> counts >> single >> rerank >> paced) {
        Head model;
        model.load(file);
        if (counts) {
            model.counts = true;
            model.ii = 0;
            model.latency = 2;
        }
        if (paced) model.counts = true;
        if (single) model.degree = 1;
        assert(model.degree <= data.cfg.outputs);
        auto r = replay(data, ledger, src, model, {model.latency, model.ii, shared}, rerank);
        std::cout << key << ',' << r.multi << ',' << r.extra << ',' << r.extraMatches << ',';
        r.totals.print(std::cout);
    }
}

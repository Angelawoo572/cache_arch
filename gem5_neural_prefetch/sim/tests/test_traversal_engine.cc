// C++17 directed event tests. This mock cannot measure gem5 timing or IPC.
#include "../np_ext/m9_engine.hh"

#include <array>
#include <cassert>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace
{
using namespace m9;

constexpr Word P = 0x404438, Q = 0x40443f, R = 0x4044a5, S = 0x40455a;
constexpr Word A = 0x400000, B = 0x1000000, C = 0x2000000, D = 0x3000000;
constexpr Word phys(Word va) { return va + 0x80000000; }

struct Mock : Port
{
    Word now = 0;
    std::map<Word, State> states;
    std::map<Word, Word> data;
    std::map<Word, Xlat> tlb;
    std::vector<Word> translated, successful, attempts, notifications, finishes;
    bool reject=false;
    bool finishTranslation(Word,Word,Word &,bool) override
    {
        finishes.push_back(now);
        return !reject;
    }
    std::vector<std::array<Word, 7>> events;

    State probe(Word pa) override
    {
        assert(line(pa) == pa);
        auto i = states.find(pa);
        return i == states.end() ? State::Missing : i->second;
    }

    bool read(Word pa, unsigned bytes, Word &value) override
    {
        attempts.push_back(pa);
        assert((pa & 63) + bytes <= 64);
        if (probe(line(pa)) != State::Resident || !data.count(pa))
            return false;
        successful.push_back(pa);
        value = data.at(pa);
        return true;
    }

    void install(Word va, Word value)
    {
        states[line(phys(va))] = State::Resident;
        data[phys(va)] = value;
    }

    Xlat translate(Word va, Word, Word &pa) override
    {
        translated.push_back(va);
        pa = phys(va);
        return tlb.count(va) ? tlb.at(va) : Xlat::Hit;
    }

    void wake(Word t) override { assert(t >= now); }
    void packetReady(Word t) override { notifications.push_back(t); }
    void seen(const Relation &r) override { assert(r.id()); }
    void trace(unsigned stage, unsigned why, Word id, Word seq,
               Word addr, bool physical) override
    {
        events.push_back({now, stage, why, id, seq, addr, physical});
    }
};

struct Rig
{
    Mock p;
    Engine e;

    void advance(unsigned cycles)
    {
        while (cycles--) {
            ++p.now;
            e.tick(p.now);
        }
    }

    void complete(Word va, Word value, Word seq)
    {
        e.complete(p.now, P, va, phys(va), value, 4, seq);
    }

    void commit(Word pc, Word va, Word value, unsigned bytes)
    {
        e.commit(p.now, pc, va, value, bytes);
        advance(1);
    }

    explicit Rig(Config cfg) : e(cfg, p)
    {
        // Train a three-edge dependence chain through the actual commit path.
        // There is no back door to install oracle relations.
        Word bits = 37;
        auto random = [&] {
            bits ^= bits << 13;
            bits ^= bits >> 7;
            bits ^= bits << 17;
            return bits & 0xfffff;
        };
        for (unsigned i = 0; i < 512; ++i) {
            Word x = random(), y = random(), z = random();
            commit(P, A + 4*i, x, 4);
            commit(Q, B + 4*x, y, 4);
            commit(R, C + 8*y, z, 8);
            commit(S, D + 4*z, 0, 4);
        }
        advance(8);
        unsigned edges = 0;
        e.relations([&](const Relation &r) {
            if (r.producer == P && r.consumer == Q && r.base == B && r.shift == 2)
                edges |= 1;
            if (r.producer == Q && r.consumer == R && r.base == C && r.shift == 3)
                edges |= 2;
            if (r.producer == R && r.consumer == S && r.base == D && r.shift == 2)
                edges |= 4;
        });
        assert(edges == 7 && e.stats.observations == 2048);
        assert(!e.occupancy() && p.events.empty());
    }

    Word step(bool reverse = false)
    {
        Word base = reverse ? A + 512 : A;
        int stride = reverse ? -4 : 4;
        complete(base, 0, 101);
        advance(1);
        complete(base + stride, 0, 102);
        advance(1);
        assert(p.translated.empty());
        complete(base + 2*stride, 0, 103);
        return base + 2*stride;
    }

    Request pop()
    {
        Request r{};
        assert(e.pop(p.now, r));
        assert(r.ready <= p.now && r.expires >= p.now);
        return r;
    }
};

void
stepAndDepth()
{
    for (unsigned depth : {1, 2, 3}) {
        for (bool reverse : {false, true}) {
            const unsigned distance = reverse ? 8 : 64;
            Rig g({Step, distance, depth, 1, 2});
            const Word root = g.step(reverse) + (reverse ? -4 : 4) * Word(distance);
            const Word first = B + 4*101, second = C + 8*34, third = D + 4*999;
            g.p.install(root, 101);
            if (depth >= 2)
                g.p.install(first, 34);
            if (depth >= 3)
                g.p.install(second, 999);
            g.advance(100);
            assert(g.e.stats.step == 1 && g.p.translated.at(0) == root);
            assert(g.p.translated.size() == depth + 1);
            assert(g.e.stats.reads == depth);
            assert(g.p.successful.front() == phys(root));
            auto r = g.pop();
            Word want = depth == 1 ? first : (depth == 2 ? second : third);
            assert(r.pa == line(phys(want)) && r.hop == depth && r.rel);
            assert(r.seq == 103 && r.source == Step && !g.e.occupancy());
            assert(g.e.stats.hops[depth] == 1);
        }
    }
}

void
lineAndFill()
{
    Rig g({Line, 1, 1, 2, 2});
    g.p.install(A + 4, 100);
    g.p.install(A + 8, 200);
    g.complete(A, 0, 1);
    g.advance(1);
    g.complete(A + 4, 0, 2); // Same line: no second scan.
    g.advance(30);
    assert(g.e.stats.opened == 1 && g.e.stats.reads == 2);
    for (Word value : {100, 200}) {
        auto r = g.pop();
        g.advance(1);
        assert(r.pa == line(phys(B + 4*value)) && r.source == Line && r.seq == 1);
    }
    g.complete(A + 124, 0, 3); // Last field: must never cross the line.
    g.advance(40);
    assert(g.p.attempts.size() == 2 && !g.e.occupancy());

    Rig f({Fill, 1, 1, 2, 2});
    f.e.fill(f.p.now, phys(A + 64)); // No matching producer has completed.
    f.advance(10);
    f.complete(A, 0, 1);
    f.advance(5);
    f.e.fill(f.p.now, phys(A + 4096)); // Wrong physical page.
    f.advance(5);
    assert(f.e.stats.untyped_fills == 2 && f.p.attempts.empty());
    f.p.install(A + 64, 321);
    f.p.install(A + 68, 654);
    f.e.fill(f.p.now, phys(A + 64));
    f.advance(11);
    assert(f.p.attempts.empty());
    f.advance(20);
    assert(f.e.stats.filled == 1 && f.e.stats.reads == 2);
    for (Word value : {321, 654}) {
        auto r = f.pop();
        f.advance(1);
        assert(r.source == Fill && r.pa == line(phys(B + 4*value)));
    }
}

void
latencyAndTranslation()
{
    Rig denied({Return,1,1,1,2});
    denied.p.reject=true;
    denied.complete(A,43,551);
    denied.advance(64);
    assert(denied.e.stats.xlat_rejected==1 && !denied.e.occupancy());
    for (auto path : {Xlat::Hit, Xlat::Miss, Xlat::Fault}) {
        Rig g({Return, 1, 1, 1, 2});
        Word target = B + 4*43, start = g.p.now;
        g.p.tlb[target] = path;
        g.complete(A, 43, 551);
        g.advance(3);
        assert(g.p.events.empty());
        g.advance(2);
        assert(g.p.events.front()[0] == start + 4); // Lookup + link.
        assert(g.p.translated.size() == 1 && g.p.translated.front() == target);
        if (path == Xlat::Fault) {
            g.advance(50);
            assert(!g.e.occupancy() && g.e.stats.xlat_faults == 1);
            assert(g.e.stats.probes == 0);
            continue;
        }
        const bool hit = path == Xlat::Hit;
        g.advance(hit ? 1 : 31);
        assert(g.p.finishes.empty());
        g.advance(1);
        assert(g.p.finishes.size()==1 && g.p.finishes[0]==g.p.now);
        assert(g.e.stats.xlat_hits == hit && g.e.stats.xlat_misses == !hit);
        assert(g.e.ready() == g.p.now + 1 && g.e.ready() == g.p.notifications.at(0));
        Request early{};
        assert(!g.e.pop(g.p.now, early) && g.e.occupancy() == 1);
        g.advance(1);
        auto r = g.pop();
        assert(r.ready == start + (hit ? 8 : 38));
        assert(r.pa == line(phys(target)) && r.seq == 551);
        assert(g.e.ready() == Never);
        g.e.feedback(g.p.now, r.rel, true);
        g.advance(1);
        assert(!g.e.pendingJobs());
    }
}

void
causalPrefix()
{
    Rig a({Step, 32, 1, 1, 2}), b({Step, 32, 1, 1, 2});
    const Word va = a.step() + 128;
    assert(b.step() + 128 == va);
    for (auto g : {&a, &b}) {
        g->advance(6);
        auto r = g->pop();
        assert(r.hop == 0 && r.pa == line(phys(va)) && !r.rel);
        g->p.states[r.pa] = State::Pending;
        g->advance(40);
        assert(g->e.stats.retries && !g->e.stats.reads && g->p.attempts.empty());
    }
    assert(a.p.events == b.p.events && a.p.translated == b.p.translated);
    // Prefixes must match until the different values actually become readable.
    a.p.install(va, 256);
    b.p.install(va, 512);
    a.advance(7);
    b.advance(7);
    assert(a.p.events == b.p.events && a.p.attempts.empty() && b.p.attempts.empty());
    a.advance(40);
    b.advance(40);
    assert(a.pop().pa == line(phys(B + 4*256)));
    assert(b.pop().pa == line(phys(B + 4*512)));
    assert(a.p.events != b.p.events);

    Rig evict({Step, 32, 1, 1, 2});
    evict.step();
    evict.p.install(va, 123);
    evict.advance(6); // Resident when probed, eviction before scheduled read.
    evict.p.states[line(phys(va))] = State::Missing;
    evict.advance(80);
    assert(evict.e.stats.read_attempts == 1 && !evict.e.stats.reads);
    assert(evict.p.successful.empty() && !evict.e.pendingJobs());
    assert(evict.p.translated.size() == 1 && !evict.e.occupancy());

    Rig timeout({Step, 32, 1, 1, 2, 40});
    timeout.step();
    timeout.p.states[line(phys(va))] = State::Pending;
    timeout.advance(120);
    assert(timeout.e.stats.inflight && timeout.e.stats.expired);
    assert(timeout.p.attempts.empty() && !timeout.e.pendingJobs());
}

void
pressureAndBudget()
{
    Rig g({Return, 1, 1, 1, 2});
    for (unsigned i = 0; i < 120; ++i)
        g.complete(A, i*16, i + 1);
    assert(g.e.pendingJobs() == 96 && g.e.stats.trigger_drops == 24);
    g.advance(150);
    assert(g.e.stats.max_jobs == 96 && g.e.stats.jobs_full == 24);
    assert(g.e.occupancy() == 32 && g.e.stats.max_queue == 32);
    assert(g.e.stats.issue_full == 64 && !g.e.pendingJobs());
    // Both conventional and table users debit the same 16-cycle bucket.
    Meter shared(2);
    Word epoch = (g.p.now + 15) / 16 * 16;
    g.advance(epoch - g.p.now);
    assert(shared.take(g.p.now)); // Conventional packet.
    auto first = g.pop();
    assert(first.seq == 1 && shared.take(g.p.now));
    assert(!shared.take(g.p.now + 1) && shared.eligible(g.p.now + 1) == epoch + 16);
    assert(g.e.occupancy() == 31);
    g.advance(16);
    assert(shared.take(g.p.now) && g.pop().seq == 2);
    g.advance(1024);
    Request r{};
    for (unsigned i=0; i<30; ++i) {
        assert(!g.e.pop(g.p.now,r) && g.e.occupancy()==29-i);
        assert(!g.e.pop(g.p.now,r) && g.e.occupancy()==29-i);
        g.advance(1);
    }
    assert(g.e.stats.expired==30);
    Meter unlimited(0);
    for (unsigned i = 0; i < 100; ++i)
        assert(unlimited.take(17));

    Rig dup({Return, 1, 1, 1, 2});
    dup.complete(A, 0, 1);
    dup.complete(A, 1, 2);
    dup.advance(20);
    assert(dup.e.stats.duplicates == 1 && dup.e.occupancy() == 1);
    dup.p.states[phys(B)] = State::Pending; // Other path won before handoff.
    assert(!dup.e.pop(dup.p.now, r) && dup.e.stats.inflight == 1);
    dup.p.states[phys(B)] = State::Conflict;
    dup.complete(A, 0, 3);
    dup.advance(20);
    assert(dup.e.stats.contradictions == 1 && !dup.e.occupancy());
}

// One conventional fill opens a line with 16 independent fields. Its first
// 'width' fields and one stepped root each end on a different absent line.
// The steps cross a page boundary even for distance one. Both issue paths
// share one meter, so the read of the stepped field must follow its actual
// handoff and eventual arrival, even when the first token goes to fast.
void
smokePoint(unsigned distance, unsigned depth, unsigned width, unsigned budget)
{
    Rig g({Step | Fill, distance, depth, width, budget});
    Meter meter(budget);
    const Word end = A + 4092, root = end + 4*distance, tap = A + 64;
    g.complete(end - 8, 0, 101);
    g.advance(1);
    g.complete(end - 4, 0, 102);
    g.advance(1);
    g.complete(end, 0, 103);
    const Word start = g.p.now;
    Word tapDue = Never, stepDue = Never;
    unsigned fast = 0, deferred = 0;
    bool preferFast = true;
    std::map<Word, unsigned> charges;
    std::set<Word> expected, actual;
    auto install = [&](Word va, Word lane) {
        const Word x = 64*lane + 3, y = 64*lane + 5, z = 64*lane + 7;
        g.p.install(va, x);
        if (depth >= 2)
            g.p.install(B + 4*x, y);
        if (depth >= 3)
            g.p.install(C + 8*y, z);
        const Word target = depth == 1 ? B + 4*x :
                            depth == 2 ? C + 8*y : D + 4*z;
        assert(expected.insert(line(phys(target))).second);
    };
    for (unsigned i = 1; i <= 1024; ++i) {
        size_t before = g.p.attempts.size();
        g.advance(1);
        const Word now = g.p.now;
        // Check attempts, not just successful reads. No mock data exists
        // for a lane or any of its links before the originating line arrives.
        for (size_t j = before; j < g.p.attempts.size(); ++j) {
            Word field = g.p.attempts[j];
            assert(g.p.data.count(field));
            if (field == phys(root))
                assert(now > stepDue);
            if (line(field) == phys(tap))
                assert(now > tapDue);
        }
        if (now == tapDue) {
            for (unsigned lane = 1; lane <= 16; ++lane)
                install(tap + 4*(lane - 1), lane);
            g.e.fill(now, phys(tap));
        }
        if (now == stepDue)
            install(root, 0);

        const bool conventional = fast < 16 && now >= start + 6;
        const bool traversal = g.e.ready() <= now;
        if (!conventional && !traversal) {
            if (actual.size() == width + 1 && !g.e.pendingJobs() &&
                !g.e.occupancy() && fast == 16)
                break;
            continue;
        }
        auto &used = charges[now / 16];
        if (budget && used == budget) {
            assert(meter.eligible(now) == (now / 16 + 1)*16);
            assert(!meter.take(now));
            ++deferred;
            continue;
        }
        assert(meter.eligible(now) == now && meter.take(now));
        ++used;
        assert(!budget || used <= budget);
        if (conventional && (!traversal || preferFast)) {
            // The remaining conventional requests model unrelated traffic.
            if (!fast) {
                assert(traversal);
                tapDue = now + 23;
                g.p.states[phys(tap)] = State::Pending;
            }
            ++fast;
            preferFast = false;
        } else {
            const Request r = g.pop();
            preferFast = true;
            if (!r.hop) {
                assert(r.source == Step && r.pa == line(phys(root)));
                assert(stepDue == Never);
                stepDue = now + 27;
                g.p.states[r.pa] = State::Pending;
            } else {
                assert(r.hop == depth && r.rel && expected.count(r.pa));
                assert(actual.insert(r.pa).second);
                assert((r.source == Step && r.seq == 103 && now > stepDue) ||
                       (r.source == Fill && !r.seq && now > tapDue));
            }
        }
    }
    unsigned total = 0;
    for (auto [epoch, used] : charges) {
        (void)epoch;
        total += used;
    }
    assert(fast == 16 && total == fast + width + 2);
    assert(budget ? deferred > 0 : deferred == 0);
    assert(g.e.stats.step == 1 && g.e.stats.filled == 1);
    assert(g.p.translated.front() == root && g.e.stats.hops[0] == 1);
    assert(g.e.stats.hops[depth] == width + 1 && !g.e.stats.expired);
    assert(g.e.stats.reads == depth*(width + 1));
    assert(g.p.attempts.size() == g.e.stats.reads);
    assert(g.p.translated.size() == 1 + g.e.stats.reads);
    assert(!g.e.pendingJobs() && !g.e.occupancy());
    // A wider configuration may only add the next lanes of the same line.
    assert(expected.size() == 17);
    auto stop = expected.begin();
    std::advance(stop, width + 1);
    assert(actual == std::set<Word>(expected.begin(), stop));
}

unsigned
smokeGrid()
{
    unsigned points = 0;
    for (unsigned distance = 1; distance <= 128; distance *= 2)
        for (unsigned depth = 1; depth <= 3; ++depth)
            for (unsigned width = 1; width <= 16; width *= 2)
                for (unsigned budget : {0, 1, 2, 4, 8}) {
                    smokePoint(distance, depth, width, budget);
                    ++points;
                }
    assert(points == 600);
    return points;
}
} // namespace

int main()
{
    stepAndDepth();
    lineAndFill();
    latencyAndTranslation();
    causalPrefix();
    pressureAndBudget();
    const unsigned n = smokeGrid();
    std::cout << n << " synthetic meter/traversal settings checked. ";
    std::cout << "M9 engine tests passed\n";
}

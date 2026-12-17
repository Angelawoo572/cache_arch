// Run in an otherwise empty test directory. No gem5 headers or trace inputs.
#include "../np_ext/brain_rob.hh"

#include <cassert>
#include <cstdio>
#include <iostream>

namespace {
using U = uint64_t;
using I = uint32_t;
using Row = std::array<I, 8>;
using Stats = std::map<std::string, U>;
constexpr U absent = ~U(0);

struct Reg {
    unsigned index;
    bool fixed = false, constant = false;
    bool isFixedMapping() const { return fixed; }
    bool isAlwaysReady() const { return constant; }
    unsigned flatIndex() const { return index; }
};

struct Inst {
    U seqNum, firstIssue, lastWakeDependents = absent;
    bool load = true, executed = true, squashed = false;
    std::vector<Reg> src, dst;
    Inst(U seq, U tick, std::vector<Reg> sources, std::vector<Reg> dests)
        : seqNum(seq), firstIssue(tick), src(sources), dst(dests) {}
    bool isLoad() const { return load; }
    bool isExecuted() const { return executed; }
    bool isSquashed() const { return squashed; }
    size_t numSrcRegs() const { return src.size(); }
    size_t numDestRegs() const { return dst.size(); }
    const Reg *renamedSrcIdx(size_t i) const { return &src.at(i); }
    const Reg *renamedDestIdx(size_t i) const { return &dst.at(i); }
};

void verify(std::initializer_list<Row> expected)
{
    std::ifstream input("rob_head.bin", std::ios::binary);
    for (const auto &want : expected) {
        Row actual{};
        input.read(reinterpret_cast<char*>(actual.data()), sizeof(actual));
        assert(input && actual == want);
    }
    assert(input.peek() == EOF);
}

void stalls()
{
    brain::Rob probe(".");
    Inst warm(1, 10, {}, {{0}});
    Inst first(2, 30, {{0}}, {{1}});
    probe.stall(&warm, 10);
    probe.writeback(&warm, 20);
    probe.commit(&warm, 30);
    probe.data(&first, 40);
    probe.writeback(&first, 50);
    first.lastWakeDependents = 50;
    probe.begin(60);
    probe.commit(&first, 60);

    Inst load(3, absent, {{1}}, {{2}});
    probe.stall(&load, 60); // Same cycle as a successful retirement.
    probe.stall(&load, 70);
    load.firstIssue = 80;
    load.executed = false;
    probe.writeback(&load, 80); // Strictly ordered request before execution.
    probe.stall(&load, 80);
    probe.stall(&load, 90);
    load.executed = true;
    probe.data(&load, 100);
    probe.stall(&load, 100);
    probe.writeback(&load, 110);
    probe.stall(&load, 110);
    probe.commit(&load, 120);

    Inst add(4, 120, {{2}}, {{3}});
    add.load = false;
    probe.stall(&add, 120);
    probe.stall(&add, 130);
    probe.writeback(&add, 140);
    probe.commit(&add, 150);

    Inst child(5, 150, {{1}, {3}, {3}}, {});
    probe.stall(&child, 150);
    probe.stall(&child, 160);
    probe.writeback(&child, 170); // Forwarding can omit a cache response.
    probe.stall(&child, 170);
    probe.commit(&child, 180);

    Inst discarded(6, 180, {}, {{2}});
    probe.stall(&discarded, 190);
    discarded.squashed = true;
    probe.data(&discarded, 200);
    probe.writeback(&discarded, 200);
    Inst after(7, 210, {{2}}, {});
    probe.writeback(&after, 220);
    probe.commit(&after, 230);
    Stats s;
    probe.report(s);

    // First load has a pre-ROI producer. Row three crosses the add, so
    // the two scheduling gaps are (120 - 110) + (150 - 140) ticks.
    verify({{0, 0, 0, 0, 0, 0, 0, 15},
            {1, 2, 2, 1, 1, 1, 30, 7},
            {0, 1, 1, 1, 2, 2, 20, 6},
            {0, 0, 0, 0, 2, 1, 100, 6}});
    assert(s.at("rob_loads") == 4 && s.at("rob_commit_cycles") == 4);
    assert(s.at("rob_zero") == 9 && s.at("rob_nonload") == 1);
    assert(s.at("rob_orphan") == 1 && s.at("rob_overlap_all") == 3);
    assert(s.at("rob_overlap") == 2 && s.at("rob_preissue") == 1);
    assert(s.at("rob_pending") == 3 && s.at("rob_returned") == 3);
    assert(s.at("rob_wake") == 1 && s.at("rob_parents") == 3);
    assert(s.at("rob_direct") == 2 && s.at("rob_slack_clipped") == 0);
}

void dependencies()
{
    brain::Rob probe(".");
    Inst left(1, 10, {}, {{0}});
    Inst right(2, 10, {}, {{1}});
    probe.writeback(&left, 20);
    probe.writeback(&right, 20);
    probe.begin(30);
    probe.commit(&left, 30);
    probe.commit(&right, 30);
    Inst tied(3, 30, {{0}, {1}}, {{2}});
    probe.writeback(&tied, 40);
    probe.commit(&tied, 50);

    // A tied input cannot identify a single latest writer. A fixed or
    // always-ready register cannot displace the true renamed parent.
    Inst direct(4, 50, {{0}, {1, true}, {2, false, true}}, {});
    probe.writeback(&direct, 60);
    probe.commit(&direct, 70);
    Inst backwards(5, 30, {{2}}, {});
    probe.writeback(&backwards, 80);
    probe.commit(&backwards, 90);
    Inst unknown(6, absent, {}, {{0}});
    probe.commit(&unknown, 100);
    Inst throughUnknown(7, 110, {{0}, {1}}, {});
    probe.writeback(&throughUnknown, 120);
    probe.commit(&throughUnknown, 130);

    constexpr I limit = std::numeric_limits<I>::max();
    const U late = U(limit) + 100;
    Inst clipped(8, late, {{1}}, {});
    probe.writeback(&clipped, late + 10);
    probe.commit(&clipped, late + 20);
    Stats s;
    probe.report(s);
    const Row none{0, 0, 0, 0, 0, 0, 0, 6};
    verify({none, none, none, {0, 0, 0, 0, 1, 1, 30, 6},
            none, Row{}, none, {0, 0, 0, 0, 2, 1, limit, 6}});
    assert(s.at("rob_slack_clipped") == 1 && s.at("rob_direct") == 2);
    assert(s.at("rob_commit_cycles") == 6 && s.at("rob_zero") == 0);
}
} // namespace

int main()
{
    stalls();
    dependencies();
    std::remove("rob_head.bin");
    std::cout << "ROB head, warmup, overlap and renamed load chains passed\n";
}

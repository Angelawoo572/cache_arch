// Integer parity for the live producer scorer. Input matches typed_b_fit.FRAME.
// With no model argument, exercise the hardware schedule and directed cases.
#include "typed_b.hh"

#include <array>
#include <cassert>
#include <iostream>

namespace {
using namespace typed_b;

void checkScores() {
    Offer f{};
    Net net;
    net.heads = 2;
    net.d = 1;
    net.lut[0] = 255;
    net.lut[1] = 128;
    f.q[0] = 32;
    f.keys[0].key[0] = 32;
    f.n = 2;
    for (I h = 0; h < net.heads; ++h) {
        net.weights[h].q[0][0] = 4;
        net.weights[h].k[0][0] = 16;
    }
    // The scores are 64, 0, 0. After rounding the three normalized
    // weights are 511, 257, 257. The null participates in every head.
    int margin;
    net.cut = 508;
    assert(net.rank(f, margin) == 0 && margin == 508);
    net.cut++;
    assert(net.rank(f, margin) == -1 && margin == 508);
    // Make the second head prefer the other key. Real-key ties go to
    // the first key, and a negative margin can still clear its cutoff.
    f.keys[1].key[1] = 32;
    net.weights[1].k[0][0] = 0;
    net.weights[1].k[1][0] = 16;
    net.cut = 254;
    assert(net.rank(f, margin) == 0 && margin == 254);
    for (auto &w : net.weights) {
        w.k[0][0] = w.k[1][0] = 0;
        w.null[0] = 16;
    }
    net.cut = -508;
    assert(net.rank(f, margin) == 0 && margin == -508);
    f.n = 0;
    assert(net.rank(f, margin) == -1 && margin == 0);
    // Preserve the original wide projections in a legacy model.
    f.q[0] = 127;
    net.weights[0].q[0][0] = 127;
    assert(net.dot(f.q, net.weights[0].q, 0) == 127);
    net.heads = 1;
    assert(net.dot(f.q, net.weights[0].q, 0) == 504);
}

void checkTiming() {
    Learner m;
    m.h = 1;
    m.required = 2;
    m.net.d = 2;
    m.net.heads = 2;
    m.net.lut[0] = 255;
    unsigned charges = 0;
    auto reserve = [&](I t, I macs, I ii, I latency) {
        assert(macs == 72 && ii == 36 && latency == 37);
        ++charges;
        return t + latency;
    };
    for (I i = 0; i < 3; ++i) {
        U value = 0x8000 + 128 * i;
        I t = 1 + 64 * i;
        m.step(t, 2 * i, 1, 0x1000 + 8 * i, 8, value, 1, 0, reserve);
        m.step(t + 1, 2 * i + 1, 2, value, 4, 0, 1, 0, reserve);
        if (i == 1) {
            m.publish(t + 1 + 37 + Verify);
            assert(!m.lookup(1, t + 1 + 37 + Verify).consumer);
            m.publish(t + 2 + 37 + Verify);
            assert(m.lookup(1, t + 2 + 37 + Verify).consumer == 2);
        }
    }
    assert(charges == 2 && m.fast == 1);
    auto narrow = m.net.cost(8);
    assert(narrow.macs == 324 && narrow.ii == 64 && narrow.latency == 65);
    m.net.heads = 4;
    m.net.d = 4;
    auto wide = m.net.cost(8);
    assert(wide.macs == 1296 && wide.ii == 148 && wide.latency == 149);
    m.net.heads = 1;
    auto legacy = m.net.cost(8);
    assert(legacy.macs == 324 && legacy.ii == 11 && legacy.latency == 12);
}

int parity(const std::string &model) {
    Learner m;
    m.load(model);
    struct Frame {
        Vec q, keys[History];
        uint8_t lag[History], labels[3 * History];
    } row;
    static_assert(sizeof(row) == 200);
    while (std::cin.read(reinterpret_cast<char *>(&row), sizeof(row))) {
        Offer f;
        f.q = row.q;
        for (I j = 0; j < m.h && row.lag[j] && row.lag[j] <= m.h; ++j)
            f.keys[f.n++].key = row.keys[j];
        int margin;
        const int pick = m.net.rank(f, margin);
        const std::array<int32_t, 2> answer{pick, margin};
        std::cout.write(reinterpret_cast<const char *>(answer.data()), sizeof(answer));
    }
    return std::cin.eof() && !std::cin.gcount() && std::cout ? 0 : 2;
}
} // namespace

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (argc == 2) return parity(argv[1]);
    if (argc != 1) return 1;
    checkScores();
    checkTiming();
    std::cout << "Producer scoring and publication timing passed\n";
}

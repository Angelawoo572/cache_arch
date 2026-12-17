// Standalone C++17 tests of the IMP tables and the boundary with the issuer.
#include "../sim/np_ext/imp_detector.hh"

#include <cassert>
#include <cstdint>
#include <iostream>

namespace {
using U = uint64_t;
using imp::Detector;
constexpr U Index = 0x1000, A = 0x2000, C = 0x3000, D = 0x4000;
constexpr U B = 0x400000;

void figure4()
{
    Detector d(16);
    // The first two accesses establish the previous byte delta.
    d.observe(Index, B, 0, 4, false);
    d.observe(Index, B + 4, 0, 4, false);
    d.observe(Index, B + 8, 1, 4, false);
    d.observe(A, 0x100, 0, 0, true);
    d.observe(C, 0x120, 0, 0, true);
    d.observe(Index, B + 12, 16, 4, false);
    d.observe(A, 0x13c, 0, 0, true);
    assert(d.stats.primary == 1 && !d.stats.matches);
    assert(!d.lookup(Index, B + 16, 4).count);

    // Confirmation works on hits, once per index, regardless of target PC.
    for (unsigned i = 0; i < 7; ++i) {
        U x = i + 21;
        d.observe(Index, B + 16 + 4 * i, x | (U(1) << 50), 4, false);
        d.observe(C, 0xfc + 4 * x, 0, 0, false);
        d.observe(C, 0xfc + 4 * x, 0, 0, false);
        assert(d.stats.matches == i + 1);
        assert(d.lookup(Index, B, 4).count == unsigned(i >= 2));
    }
    d.stats = {};
    d.observe(Index, B + 1024, 47, 4, false);
    auto p = d.lookup(Index, B + 1040, 4);
    assert(p.count == 1 && p.root == B + 1040 + 16 * 4);
    assert(p.first[0].producer == Index && p.first[0].consumer == A);
    assert(p.first[0].base == 0xfc && p.first[0].shift == 2);
    assert(p.first[0].bytes == 4 && p.first[0].serial == 0 && !p.second[0].bytes);
    assert(p.first[0].apply(312) == 0xfc + 4 * 312);
    assert(!d.lookup(Index + 65536, B, 4).count && !d.lookup(Index, B, 8).count);
    for (unsigned i = 1; i <= 5; ++i)
        d.observe(Index, B + 1024 + 4 * i, i, 4, false);
    assert(d.stats.misses == 5 && !d.lookup(Index, B, 4).count);
}

void twoWaysAndLevels()
{
    Detector d(32);
    constexpr U baseA = 0x900000, baseC = 0x1800000, baseD = 0x100000;
    for (U i = 0; i < 32; ++i) {
        U x = i * i * 53 + i * 11 + 3;
        U y = i * i * i * 17 + 9;
        d.observe(Index, B + 4 * i, x, 4, false);
        d.observe(A, baseA + 4 * x, y, 8, true);
        d.observe(C, baseC + 8 * x, 0, 0, true);
        d.observe(D, baseD + 8 * y, 0, 0, true);
    }
    auto p = d.lookup(Index, B + 128, 4);
    assert(p.count == 2 && p.root == B + 256);
    assert(p.first[0].apply(17) == baseA + 4 * 17);
    assert(p.first[1].apply(17) == baseC + 8 * 17);
    assert(p.first[1].producer == Index && p.first[1].consumer == C);
    assert(p.second[0].producer == A && p.second[0].consumer == D);
    assert(p.second[0].bytes == 8 && p.second[0].apply(63) == baseD + 8 * 63);
    assert(!p.second[1].bytes && d.stats.ways == 1 && d.stats.levels == 1);

    // The second-level prediction aliases the very load that supplies it.
    // Even then it needs a distinct demand to count as a hit.
    d.stats = {};
    U x = 242, va = baseA + 4 * x, y = (va - baseD) / 8;
    assert(p.second[0].apply(y) == va);
    d.observe(Index, B + 128, x, 4, false);
    d.observe(A, va, y, 8, false);
    assert(d.stats.matches == 1);
    d.observe(D, va, 0, 0, false);
    assert(d.stats.matches == 2);

    // Reusing all PT slots also retires secondary links and pending trials.
    for (unsigned i = 0; i < 16; ++i)
        d.observe(0xa000 + i, B, 0, 8, false);
    assert(d.stats.evictions && !d.lookup(Index, B + 128, 4).count);
    d.observe(Index, B, 0, 4, false);
    assert(!d.lookup(Index, B, 4).count);
}

void missFiltering()
{
    Detector d(16);
    // A matching hit alone cannot establish a transform. The fifth miss
    // falls outside the first-index sample budget.
    for (U i = 0; i < 64; ++i) {
        U x = 73 * i + 2;
        d.observe(Index, B + i * 4, x, 4, false);
        d.observe(A, 0x800000 + 4 * x, 0, 0, false);
        for (U j = 0; j < 4; ++j) d.observe(C, 0x2000, j, 0, true);
        d.observe(D, 0x1000000 + 8 * x, 0, 0, true);
    }
    assert(d.stats.failures && d.stats.allocations < 20 && !d.stats.primary);
    Detector constant(16);
    for (U i = 0; i < 24; ++i) {
        constant.observe(Index, B + i * 4, 13, 4, false);
        constant.observe(A, 0x91234, 0, 0, true);
    }
    assert(!constant.stats.primary);
}

void pressureAndBitsets()
{
    Detector d(8);
    for (U n = 0; n < 5; ++n)
        for (U i = 0; i < 3; ++i)
            d.observe(Index + n, B + 4 * i, i, 4, false);
    assert(d.stats.full == 1);
    Detector reverse(8);
    for (U i = 0; i < 20; ++i) {
        U x = i * 211 + 9;
        reverse.observe(Index, B - 4 * i, x, 4, false);
        reverse.observe(A, 0x900000 + (x >> 3), 0, 0, true);
    }
    auto p = reverse.lookup(Index, B, 4);
    assert(p.root == B - 4 * 8 && p.count == 1);
    assert(p.first[0].shift == -3 && p.first[0].apply(17) == 0x900002);
}
} // namespace

int main()
{
    figure4();
    twoWaysAndLevels();
    missFiltering();
    pressureAndBitsets();
    std::cout << "IMP stream, IPD and linked PT tests passed\n";
}

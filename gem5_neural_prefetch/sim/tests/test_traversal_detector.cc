// Standalone C++17 checks. No simulator, Python packages or raw traces needed.
#include "../np_ext/m9_detector.hh"

#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <type_traits>

using m9::Detector;
using m9::Relation;

namespace
{
constexpr uint64_t P = 0x404438, C = 0x40443f;
constexpr uint64_t B = 0x82bc50;

uint64_t
sample(uint64_t i)
{
    // Reproducible irregular 20-bit graph indices.
    i ^= i >> 5;
    i *= 0x9e3779b97f4a7c15ULL;
    return (i ^ (i >> 37)) & 0xfffff;
}

unsigned
count(const Detector &d)
{
    unsigned n = 0;
    d.all([&](const Relation &r) { assert(r.id()); ++n; });
    return n;
}

Relation
find(const Detector &d, uint64_t producer, uint64_t consumer, uint64_t base,
     int shift, unsigned bytes)
{
    Relation result;
    d.all([&](const Relation &r) {
        if (r.producer == producer && r.consumer == consumer &&
            r.base == base && r.shift == shift && r.bytes == bytes) {
            assert(!result.id());
            result = r;
        }
    });
    return result;
}

void
pairs(Detector &d, unsigned start, unsigned stop, uint64_t base, int shift)
{
    for (unsigned i = start; i < stop; ++i) {
        uint64_t x = sample(i);
        d.observe(P, 0x400000 + 4 * i, x | 0xdeadbeef00000000ULL, 4);
        uint64_t target = shift >= 0 ? x << shift :
            (x >> -shift) << (-shift - 3);
        d.observe(C, base + target, sample(i + 491), 8);
    }
}

void
forms()
{
    for (int shift : {0, 1, 2, 3, -6, -5, -3}) {
        Detector d;
        const uint64_t base = (shift == 0) ? 0 - uint64_t(16) : B;
        pairs(d, 0, 15, base, shift);
        assert(!count(d)); // No activation after just one coincidence.
        pairs(d, 15, 1536, base, shift);
        auto r = find(d, P, C, base, shift, 4);
        assert(r.id());
        assert(r.apply(0xffff0000000000ffULL) == base +
               (shift >= 0 ? 255u << shift : (255u >> -shift) << (-shift - 3)));
    }
    // The next-pointer producer and consumer can have the same PC.
    Detector d;
    for (unsigned i = 0; i < 4096; ++i) {
        const auto addr = [](unsigned j) {
            return 0x7ffff0000000ULL + (sample(j) << 6);
        };
        d.observe(P, addr(i), addr(i + 1), 8);
    }
    assert(find(d, P, P, 0, 0, 8).id());
}

void
aliases()
{
    Detector constant, stride, two, random;
    for (unsigned i = 0; i < 4096; ++i) {
        constant.observe(P, B + 4*i, 77, 4);
        constant.observe(C, 0x2000, 0, 8);
        // Two unrelated lockstep streams satisfy the same arithmetic.
        stride.observe(P, 0x5000 + 4*i, i + 1, 4);
        stride.observe(C, B + 4*i, 0, 4);
        uint64_t x = (i & 3) ? 13 : 29;
        two.observe(P, B + i, x, 1);
        two.observe(C, 0x123400 + x, 0, 8);
        random.observe(P, B + i, sample(i), 4);
        random.observe(C, 0x900000 + 4*sample(i + 15009), 0, 4);
    }
    assert(!count(constant) && !count(stride));
    assert(!count(two) && !count(random));
}

void
phases()
{
    Detector d;
    // Two bases for one producer and consumer, in short clusters.
    for (unsigned i = 0; i < 4096; ++i)
        pairs(d, i, i + 1, (i / 13) % 2 ? 0xc2bc00 : 0xc4bc10, -6);
    auto a = find(d, P, C, 0xc2bc00, -6, 4);
    auto b = find(d, P, C, 0xc4bc10, -6, 4);
    assert(a.id() && b.id() && a.id() != b.id());
    auto head = [&]() {
        uint64_t first = 0;
        d.each(P, [&](const Relation &r) { if (!first) first = r.id(); });
        return first;
    };
    for (unsigned i = 0; i < 20; ++i) {
        d.feedback(a.id(), true);
        d.feedback(b.id(), false);
    }
    assert(head() == a.id());
    for (unsigned i = 0; i < 20; ++i) {
        d.feedback(a.id(), false);
        d.feedback(b.id(), true);
    }
    assert(head() == b.id());
    pairs(d, 4096, 8192, B, 2);
    assert(find(d, P, C, B, 2, 4).id());
    assert(!find(d, P, C, a.base, -6, 4).id());
    assert(!find(d, P, C, b.base, -6, 4).id());
    // A stale feedback token must not affect an unrelated allocation.
    uint64_t before = head();
    d.feedback(a.id(), true);
    d.feedback(0, false);
    assert(head() == before);
    for (unsigned i = 0; i < 131072; ++i)
        d.observe(0, 0, 0, 16);
    assert(!count(d));
}

void
limits()
{
    Detector d;
    for (unsigned i = 0; i < 4096; ++i) {
        uint64_t v = sample(i);
        d.observe(P, 0x40000 + 4*i, v, 4);
        for (unsigned j = 0; j < 5; ++j)
            d.observe(C + j, 0x90000 + 8*v + j, 0, 8);
    }
    unsigned fanout = 0;
    d.each(P, [&](const Relation &r) { assert(r.producer == P); ++fanout; });
    assert(fanout == Detector::Fanout);
    assert(count(d) == 5);
    // A dependent load 34 loads after its producer in a software pipeline.
    // One producer and one consumer per iteration with a guard load.
    Detector lag;
    for (unsigned i = 0; i < 4096; ++i) {
        lag.observe(P, 0x10000 + 4*i, sample(i + 11), 4);
        lag.observe(C, B + 4*sample(i), 0, 8);
        lag.observe(0, 0, 0, 16);
    }
    assert(find(lag, P, C, B, 2, 4).id());
    // Unsupported bytes never enter the ring as a valid producer.
    Detector bad;
    for (unsigned i = 0; i < 4096; ++i) {
        bad.observe(P, 0x10000 + 4*i, sample(i), 16);
        bad.observe(C, B + 4*sample(i), 0, 8);
    }
    assert(count(bad) == 0);

    // More live PC pairs than storage. Old allocations must age out
    // and free slots for a new phase.
    Detector full;
    for (unsigned j = 0; j < 2 * Detector::Capacity; ++j) {
        for (unsigned i = 0; i < 256; ++i) {
            full.observe(P + 8*j, B + 4*i, sample(i + j), 4);
            full.observe(C + 8*j, B + 4*sample(i + j), sample(i + 111), 4);
        }
        assert(count(full) <= Detector::Capacity);
    }
    assert(count(full) == Detector::Capacity);
    for (unsigned i = 0; i < 131072; ++i)
        full.observe(0, 0, 0, 16);
    pairs(full, 0, 1024, B, 3);
    assert(find(full, P, C, B, 3, 4).id());
}

} // namespace

int
main()
{
    static_assert(std::is_trivially_copyable_v<Detector>);
    forms();
    aliases();
    phases();
    limits();
    std::cout << "M9 detector tests passed\n";
}

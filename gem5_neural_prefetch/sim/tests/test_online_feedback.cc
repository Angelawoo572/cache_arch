// Standalone provenance checks independent of gem5 and its lifecycle logs.
#include "../np_ext/online_feedback.hh"
#include <cassert>
#include <cstdint>
#include <iostream>

using Directory = online::FeedbackDirectory;

int main() {
    constexpr uint64_t even = 0x8000, odd = even + 64, alias = even + 4096;
    Directory d;
    auto hit = [&](unsigned level, uint64_t pa) {
        return d.observe(level, pa, false, true, true, true);
    };
    auto miss = [&](unsigned level, uint64_t pa) {
        return d.observe(level, pa, true, true, true, false);
    };

    // An untracked L2 read miss remains visible without provenance.
    assert(miss(1, even).flags == 0);
    assert(miss(2, even).flags == (1 | 16));
    assert(miss(2, odd).flags == (1 | 32));
    assert(!d.observe(2, odd, true, true, false, false).flags);

    // A previously issued request is too late once the demand merges.
    d.issue(1, odd, Directory::Stride);
    assert(miss(1, odd).flags == (2 | 32));
    d.fill(1, odd, Directory::Stride);
    assert(!hit(1, odd).flags);
    d.issue(2, even, Directory::Spp);
    assert(miss(2, even).flags == (1 | 2 | 16));
    d.issue(2, odd, Directory::Learned);
    assert(miss(2, odd).flags == (1 | 32));
    d.fill(2, odd, Directory::Learned);
    assert(!hit(2, odd).rescued);

    // The same physical line can have distinct level-local owners.
    d.issue(1, even, Directory::Stride);
    d.issue(2, even, Directory::Spp);
    d.fill(1, even, Directory::Stride);
    d.fill(2, even, Directory::Spp);
    assert(hit(2, even).flags == 8);
    assert(hit(1, even).flags == 4);
    assert(!hit(2, even).flags && !hit(1, even).flags);
    assert(!d.conflicts);

    // An LLC use can return credit but never fabricates an L2 first use.
    d.issue(3, even, Directory::Learned);
    d.fill(3, even, Directory::Learned);
    assert(miss(2, even).flags == (1 | 16));
    assert(hit(3, even).rescued && !hit(3, even).rescued);
    d.issue(3, odd, Directory::Learned);
    assert(!miss(3, odd).flags);
    d.fill(3, odd, Directory::Learned);
    assert(!hit(3, odd).rescued);

    // A stale fill or eviction cannot consume a replacement, including a
    // replacement whose source and within-page line offset happen to match.
    d.issue(2, even, Directory::Learned);
    d.issue(2, alias, Directory::Learned);
    assert(d.conflicts == 1);
    d.fill(2, even, Directory::Learned);
    d.discard(2, even, false);
    assert(!hit(2, even).rescued);
    d.fill(2, alias, Directory::Learned);
    d.discard(2, even, true);
    assert(hit(2, alias).rescued && !hit(2, alias).rescued);

    // A failed issue, invalidation, wrong fill or diverted use kills credit.
    d.issue(1, even, Directory::Stride);
    d.discard(1, even, false);
    d.fill(1, even, Directory::Stride);
    assert(!hit(1, even).flags);
    d.issue(2, even, Directory::Spp);
    d.fill(2, even, Directory::Spp);
    d.discard(2, even, true);
    assert(!hit(2, even).flags);
    d.issue(2, even, Directory::Learned);
    d.fill(2, even, Directory::Spp);
    assert(!hit(2, even).rescued);
    d.issue(2, even, Directory::Learned);
    d.fill(2, even, Directory::Learned);
    assert(!d.observe(2, even, false, false, true, true).rescued);
    assert(!hit(2, even).rescued);
    d.issue(2, even, Directory::Spp);
    d.fill(2, even, Directory::Spp);
    assert(!d.observe(2, even, false, true, true, false).flags);
    assert(!hit(2, even).flags);

    // On a split load whose base line has odd parity, a second-only L2
    // miss sets the even bit even if a page crossing changes frame number.
    constexpr uint64_t first = 0x2fc0, second = 0xa000;
    assert(miss(2, first).flags == (1 | 32));
    assert(miss(2, second).flags == (1 | 16));
    assert(((miss(2, first).flags | miss(2, second).flags) >> 4) == 3);
    std::cout << "Bounded online feedback tests passed\n";
}

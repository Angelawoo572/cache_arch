// Standalone provenance checks independent of gem5 and its lifecycle logs.
#include "../np_ext/online_feedback.hh"
#include "../np_ext/brain_outcomes.hh"
#include <cassert>
#include <cstdint>
#include <iostream>

using Directory = online::FeedbackDirectory;

static void checkTiming() {
    brain::LoadTiming t;
    t.commit(1,100,false,0);
    t.complete(2,106,true);
    t.complete(2,108,false);
    t.begin(110);
    assert(t.commit(2,110,true,101)==6); // warm-up wait, excluded from ROI
    t.miss(3,115);
    t.miss(3,117); // second fragment does not start another interval
    t.miss(5,121);
    t.miss(4,125);
    t.complete(5,128,true); // squashed, never commits
    t.complete(4,135,true);
    t.complete(3,140,true);
    t.miss(6,140);
    assert(t.commit(3,145,true,114)==30);
    assert(t.commit(4,147,true,120)==0); // fully overlapped
    t.complete(6,160,true);
    assert(t.commit(6,162,true,136)==13);
    t.complete(7,174,false);
    assert(t.commit(7,175,true,166)==12);
    assert(t.commit(8,180,true,175)==0); // no observed data
    t.complete(9,191,false);
    assert(t.commit(9,194,true,0)==11); // issue unavailable
    std::map<std::string,uint64_t> f;
    t.report(f);
    assert(f.at("load_commits")==7 && f.at("load_cache_returns")==4);
    assert(f.at("load_fallback_returns")==2 && f.at("load_missing_returns")==1);
    assert(f.at("load_wait_count")==5 && f.at("load_wait_ticks")==72);
    assert(f.at("load_wait_roi_ticks")==66 && f.at("load_wait_preissue_ticks")==8);
    assert(f.at("load_wait_unsplit_ticks")==11 && f.at("load_invalid_issue")==1);
    assert(f.at("load_service_ticks")==73 && f.at("load_service_exposed_ticks")==47);
    assert(f.at("l2_miss_loads")==3 && !f.at("l2_miss_invalid"));
    assert(f.at("l2_miss_service_ticks")==55 && f.at("l2_miss_wait_ticks")==38);
    assert(f.at("l2_miss_busy_ticks")==45 && f.at("l2_miss_parallel_ticks")==10);
    assert(f.at("l2_miss_peak")==2);

    // Commit order can lag the first observed L2 miss across a sweep batch.
    brain::LoadTiming many;
    many.begin(1);
    for (uint64_t i=0;i<400;++i) {
        many.miss(i+1,4+2*i);
        if(i==0)many.miss(401,5);
        many.complete(i+1,5+2*i,true);
        many.commit(i+1,6+2*i,true,3+2*i);
    }
    many.complete(401,806,true);
    many.commit(401,808,true,3);
    many.report(f);
    assert(f.at("l2_miss_service_ticks")==1201 && f.at("l2_miss_busy_ticks")==802);
    assert(f.at("l2_miss_parallel_ticks")==399 && f.at("l2_miss_peak")==2);
}

int main() {
    checkTiming();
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

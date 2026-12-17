// Host-side measurements only. No state is exposed to the predictors.
// The pinned single-thread O3 core notifies CommitStall *after* commit()
// and markCompletedInsts(). A nonready head can follow useful retirement
// in that cycle. Count those callbacks separately from zero-retire cycles.
#pragma once

#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace brain {

class Rob {
    using U = uint64_t;
    using I = uint32_t;
    static constexpr U Absent = std::numeric_limits<U>::max();

    struct Seen {
        U wb = 0;
        bool data = false;
        I preissue = 0, pending = 0, returned = 0, overlap = 0;
        U zero() const { return U(preissue) + pending + returned; }
    };
    // The nearest measured load on a path of uniquely latest observed
    // register writers. Accumulate issue gaps in simulator ticks, including
    // time spent waiting for dispatch, execution ports or a memory dependence.
    struct Path {
        I parent = 0, depth = 0;
        U slack = 0;
    };
    struct Writer {
        U seq = 0, wb = 0;
        Path path;
    };
    std::map<U, Seen> live;
    std::vector<Writer> regs;
    const std::string dir;
    std::ofstream out;
    bool active = false;
    U previous = 0, commits = 0, zero = 0, overlap = 0, nonload = 0;
    U loads = 0, pre = 0, pending = 0, returned = 0, shared = 0;
    U parents = 0, direct = 0, wakes = 0, clipped = 0;

    // Resolve physical sources in *commit* order. Squashed writers never
    // enter this table. Destination updates happen after source reads.
    // This is a register dataflow path, not a causal critical-path test.
    template<class Inst>
    Path incoming(const Inst &inst) const
    {
        const Writer *last = nullptr;
        bool tied = false;
        for (size_t i = 0; i < inst->numSrcRegs(); ++i) {
            const auto reg = inst->renamedSrcIdx(i);
            if (!reg || reg->isFixedMapping() || reg->isAlwaysReady()) continue;
            const size_t id = reg->flatIndex();
            if (id >= regs.size() || !regs[id].seq) continue;
            const auto &w = regs[id];
            if (!w.wb) return {};
            if (!last || w.wb > last->wb) {
                last = &w;
                tied = false;
            } else if (w.wb == last->wb && w.seq != last->seq) {
                tied = true;
            }
        }
        const U issue = inst->firstIssue;
        if (!last || tied || !last->path.parent || issue == Absent ||
            issue < last->wb) return {};
        Path path = last->path;
        ++path.depth;
        path.slack += issue - last->wb;
        return path;
    }

    template<class Inst>
    void destinations(const Inst &inst, const Seen &s, Path path)
    {
        for (size_t i = 0; i < inst->numDestRegs(); ++i) {
            const auto reg = inst->renamedDestIdx(i);
            if (!reg || reg->isFixedMapping() || reg->isAlwaysReady()) continue;
            const size_t id = reg->flatIndex();
            if (id >= regs.size()) regs.resize(id + 1);
            regs[id] = {inst->seqNum, s.wb, path};
        }
    }

  public:
    explicit Rob(const std::string &folder) : dir(folder) {}

    void begin(U now)
    {
        previous = now;
        out.open(dir + "/rob_head.bin", std::ios::binary);
        if (!out) throw std::runtime_error("cannot open ROB stream");
        active = true;
    }

    // Keep observations across the warm-up boundary for in-flight loads.
    // ToCommit precedes the IQ wakeup. Ignore requests sent to commit
    // before execution, such as strictly ordered accesses awaiting release.
    template<class Inst>
    void writeback(const Inst &inst, U now)
    {
        if (inst->isExecuted() && !inst->isSquashed()) live[inst->seqNum].wb = now;
    }

    template<class Inst>
    void data(const Inst &inst, U)
    {
        if (!inst->isSquashed()) live[inst->seqNum].data = true;
    }

    template<class Inst>
    void stall(const Inst &inst, U now)
    {
        if (!active) return;
        auto &s = live[inst->seqNum];
        if (now == previous) {
            ++overlap;
            ++s.overlap;
            return;
        }
        ++zero;
        if (inst->firstIssue == Absent || inst->firstIssue > now) ++s.preissue;
        else if (!s.data && !s.wb) ++s.pending;
        else ++s.returned;
    }

    template<class Inst>
    void commit(const Inst &inst, U now)
    {
        const U seq = inst->seqNum;
        // Lower sequence numbers that never committed cannot emit a row.
        while (!live.empty() && live.begin()->first < seq) live.erase(live.begin());
        Seen s;
        if (!live.empty() && live.begin()->first == seq) {
            s = live.begin()->second;
            live.erase(live.begin());
        }
        if (active) {
            commits += previous != now;
            previous = now;
        }
        Path path;
        if (active && (inst->isLoad() || inst->numDestRegs())) path = incoming(inst);
        if (active && inst->isLoad()) {
            ++loads;
            const U limit = std::numeric_limits<I>::max();
            if (loads > limit) throw std::overflow_error("ROB load ordinal");
            const bool woke = inst->lastWakeDependents != Absent;
            const I flags = I(s.data) | (I(s.wb != 0) << 1) |
                (I(inst->firstIssue != Absent && inst->firstIssue <= now) << 2) |
                (I(woke) << 3);
            // One little-endian row on the pinned x86 host per outcomes.bin
            // record. The parent is one-based, with zero for no resolved link.
            // Slack >= UINT32_MAX is right-censored at that value.
            const std::array<I, 8> row{
                s.preissue, s.pending, s.returned, s.overlap, path.parent,
                path.depth, I(path.slack >= limit ? limit : path.slack), flags
            };
            out.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
            pre += s.preissue;
            pending += s.pending;
            returned += s.returned;
            shared += s.overlap;
            parents += path.parent != 0;
            direct += path.depth == 1;
            wakes += woke;
            clipped += path.slack >= limit;
            path = {I(loads), 0, 0};
        } else if (active) {
            nonload += s.zero();
        }
        destinations(inst, s, path);
    }

    void report(std::map<std::string, U> &f)
    {
        active = false;
        out.close();
        if (!out) throw std::runtime_error("ROB stream failed");
        f["rob_loads"] = loads;
        f["rob_preissue"] = pre;
        f["rob_pending"] = pending;
        f["rob_returned"] = returned;
        f["rob_overlap"] = shared;
        f["rob_parents"] = parents;
        f["rob_direct"] = direct;
        f["rob_wake"] = wakes;
        f["rob_slack_clipped"] = clipped;
        // Count distinct commit ticks minus one for the half-open ROI.
        f["rob_commit_cycles"] = commits;
        f["rob_zero"] = zero;
        f["rob_nonload"] = nonload;
        f["rob_orphan"] = zero - pre - pending - returned - nonload;
        f["rob_overlap_all"] = overlap;
    }
};
} // namespace brain

// In the pinned O3 build LSQUnit::writeback calls IEW::instToCommit
// immediately after completeAcc. Delay that call alone. Memory, predictor
// feedback and the DataAccessComplete probe retain the original return tick.
#include "np_ext/brain_hold.hh"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <vector>

#include "base/logging.hh"
#include "cpu/o3/cpu.hh"
#include "cpu/o3/dyn_inst.hh"
#include "cpu/o3/iew.hh"
#include "sim/cur_tick.hh"
#include "sim/eventq.hh"

namespace gem5::hold
{

using Inst = o3::DynInstPtr;
using U = uint64_t;
using I = uint32_t;

// The linker redirects undefined references from lsq_unit.o. The first
// argument of this nonvirtual member function is its IEW instance.
#define IEW_COMMIT "_ZN4gem52o33IEW12instToCommitERKNS_14RefCountingPtrINS0_7DynInstEEE"
extern "C" void realCommit(o3::IEW *, const Inst &) asm("__real_" IEW_COMMIT);
extern "C" void wrapCommit(o3::IEW *, const Inst &) asm("__wrap_" IEW_COMMIT);
#undef IEW_COMMIT

namespace
{

constexpr U Missing = std::numeric_limits<U>::max();

struct Target
{
    U ordinal, pc, va, cycles;

    bool matches(const Inst &inst) const
    {
        return pc == inst->pcState().instAddr() && va == inst->effAddr;
    }
};
static_assert(sizeof(Target) == 32);

struct Sample
{
    Tick data = Missing, wb = Missing;
    U index = Missing;
    bool scheduled = false;
    I delay = 0;
};

class Observer
{
  public:
    const char *const mode = std::getenv("NP_HOLD");
    bool active = false, finished = false;
    U last = 0, loads = 0, next = 0;
    U issued = 0, responses = 0, writebacks = 0;
    U plannedCycles = 0, zero = 0, aliases = 0;
    U scheduled = 0, released = 0, releasedCycles = 0;
    U squashed = 0, squashedReleased = 0;
    U applied = 0, appliedCycles = 0, missed = 0, missedCycles = 0;
    std::vector<Target> plan;
    std::map<U, Sample> live;
    std::ofstream log;

    bool enabled() const { return mode && *mode && !finished; }

    void readPlan()
    {
        if (std::string(mode) == "observe") return;
        panic_if(*mode != '/', "NP_HOLD needs an absolute path or observe");
        std::ifstream in(mode, std::ios::binary);
        panic_if(!in, "Cannot open NP_HOLD plan %s", mode);
        Target r;
        while (in.read(reinterpret_cast<char *>(&r), sizeof(r))) {
            panic_if((!plan.empty() && r.ordinal <= plan.back().ordinal) ||
                     r.cycles > std::numeric_limits<I>::max(),
                     "Invalid NP_HOLD entry at ordinal %llu", r.ordinal);
            plan.push_back(r);
            plannedCycles += r.cycles;
            zero += !r.cycles;
        }
        panic_if(!in.eof() || in.gcount(), "Short NP_HOLD plan %s", mode);
    }

    // Only the measurement apparatus predicts an ordinal. A wrong-path
    // instruction can match a target, so never consume a row here.
    U match(const Inst &inst)
    {
        const auto &flight = inst->cpu->instList;
        if (!active || next == plan.size() ||
            plan[next].ordinal >= loads + flight.size()) return Missing;

        U ordinal = loads;
        for (const auto &older : flight) {
            if (older->seqNum >= inst->seqNum) break;
            if (older->seqNum > last && !older->isCommitted() &&
                !older->isSquashed() && older->isLoad()) ++ordinal;
        }
        auto it = std::lower_bound(plan.begin() + next, plan.end(), ordinal,
            [](const Target &r, U n) { return r.ordinal < n; });
        if (it == plan.end() || it->ordinal != ordinal) return Missing;
        if (!it->matches(inst)) {
            ++aliases;
            return Missing;
        }
        return it->cycles ? U(it - plan.begin()) : Missing;
    }

    void discard(const Sample &s)
    {
        if (s.scheduled) {
            ++squashed;
            squashedReleased += s.delay != 0;
        }
    }

    // Normal retirement removes the prefix in sequence order. Also trim
    // wrong-path samples during extended stalls, including warm-up.
    void trim(const Inst &inst)
    {
        const auto &flight = inst->cpu->instList;
        if (live.size() <= 2 * flight.size()) return;
        auto pos = flight.begin();
        for (auto it = live.begin(); it != live.end();) {
            while (pos != flight.end() && (*pos)->seqNum < it->first) ++pos;
            if (pos == flight.end() || (*pos)->seqNum != it->first ||
                (*pos)->isSquashed()) {
                discard(it->second);
                it = live.erase(it);
            } else ++it;
        }
    }

    void release(o3::IEW *stage, const Inst &inst)
    {
        auto it = live.find(inst->seqNum);
        if (inst->isSquashed()) {
            if (it != live.end()) {
                discard(it->second);
                live.erase(it);
            }
            return;
        }
        if (active) {
            panic_if(it == live.end(), "Missing held load at release");
            auto &s = it->second;
            Tick delta = curTick() - s.data;
            Tick period = inst->cpu->clockPeriod();
            panic_if(delta != plan[s.index].cycles * period,
                     "Held writeback released at the wrong tick");
            s.delay = delta / period;
            ++released;
            releasedCycles += s.delay;
        }
        inst->cpu->wakeCPU();
        realCommit(stage, inst);
        inst->cpu->activityThisCycle();
    }

    bool defer(o3::IEW *stage, const Inst &inst)
    {
        if (!active || next == plan.size() || !inst->isLoad() ||
            !inst->isExecuted() || inst->isSquashed() ||
            inst->getFault() != NoFault) return false;
        auto it = live.find(inst->seqNum);
        if (it == live.end() || it->second.index == Missing) return false;
        auto &s = it->second;
        panic_if(s.scheduled || s.data != curTick(),
                 "Unexpected LSQ writeback for a targeted load");
        const U cycles = plan[s.index].cycles;
        const Tick period = inst->cpu->clockPeriod();
        panic_if(cycles > (Missing - curTick()) / period, "Hold tick overflow");
        s.scheduled = true;
        ++scheduled;
        // Keep the dynamic instruction alive until the default-priority
        // event, before the CPU tick. Writeback ports arbitrate as usual.
        auto *event = new EventFunctionWrapper(
            [this, stage, inst] { release(stage, inst); }, "load_hold", true);
        inst->cpu->schedule(event, curTick() + cycles * period);
        return true;
    }

    void retire(const Inst &inst, const Sample &s)
    {
        bool planned = next < plan.size() && plan[next].ordinal == loads;
        if (planned) {
            const auto &target = plan[next];
            panic_if(!target.matches(inst),
                     "NP_HOLD PC/VA mismatch at load %llu", loads);
            if (target.cycles && !s.scheduled) {
                ++missed;
                missedCycles += target.cycles;
            }
        }
        if (s.scheduled) {
            panic_if(!planned || s.index != next || !s.delay ||
                     s.wb == Missing || s.wb < s.data + s.delay * inst->cpu->clockPeriod(),
                     "NP_HOLD delivery mismatch at load %llu", loads);
            ++applied;
            appliedCycles += s.delay;
        }
        if (planned) ++next;
        ++loads;

        Tick issue = inst->firstIssue;
        bool valid = issue != Missing && issue <= curTick() &&
                     issue <= s.data && issue <= s.wb;
        const Tick period = inst->cpu->clockPeriod();
        auto elapsed = [&](Tick tick) -> I {
            if (!valid || tick == Missing) return 0;
            Tick delta = tick - issue;
            U cycles = delta / period + (delta % period != 0);
            panic_if(cycles > std::numeric_limits<I>::max(), "Hold duration overflow");
            return cycles;
        };
        issued += valid;
        responses += s.data != Missing;
        writebacks += s.wb != Missing;
        I flags = I(s.data != Missing) | (I(s.wb != Missing) << 1) |
                  (I(valid) << 2) | (I(planned) << 3) | (I(s.scheduled) << 4);
        const std::array<I, 4> row{elapsed(s.data), elapsed(s.wb), s.delay, flags};
        log.write(reinterpret_cast<const char *>(row.data()), sizeof(row));
    }
};

Observer obs;

} // anonymous namespace

extern "C" void
wrapCommit(o3::IEW *stage, const Inst &inst)
{
    if (!obs.defer(stage, inst)) realCommit(stage, inst);
}

void
begin(const std::string &dir)
{
    if (!obs.enabled()) return;
    obs.readPlan();
    obs.log.open(dir + "/hold.bin", std::ios::binary);
    panic_if(!obs.log, "Cannot open hold stream");
    obs.active = true;
}

void
data(const Inst &inst)
{
    if (!obs.enabled() || inst->isSquashed() || inst->isCommitted() ||
        !inst->isLoad()) return;
    obs.trim(inst);
    auto &s = obs.live[inst->seqNum];
    if (s.data == Missing) {
        s.data = curTick();
        s.index = obs.match(inst);
    }
}

void
writeback(const Inst &inst)
{
    if (!obs.enabled() || !inst->isLoad() || !inst->isExecuted() ||
        inst->isSquashed() || inst->isCommitted()) return;
    obs.trim(inst);
    auto &s = obs.live[inst->seqNum];
    if (s.wb == Missing) s.wb = curTick();
}

void
commit(const Inst &inst)
{
    if (!obs.enabled()) return;
    obs.last = inst->seqNum;
    auto &live = obs.live;
    while (!live.empty() && live.begin()->first < obs.last) {
        obs.discard(live.begin()->second);
        live.erase(live.begin());
    }
    if (!inst->isLoad()) return;
    Sample s;
    if (!live.empty() && live.begin()->first == obs.last) {
        s = live.begin()->second;
        live.erase(live.begin());
    }
    if (obs.active) obs.retire(inst, s);
}

void
report(std::map<std::string, U> &fields)
{
    if (!obs.active) return;
    obs.active = false;
    obs.finished = true;
    obs.log.close();
    panic_if(!obs.log, "Failed to write hold stream");
    panic_if(obs.next != obs.plan.size(), "Unretired NP_HOLD target");
    fields["hold_loads"] = obs.loads;
    fields["hold_data"] = obs.responses;
    fields["hold_writebacks"] = obs.writebacks;
    fields["hold_issued"] = obs.issued;
    fields["hold_planned"] = obs.plan.size();
    fields["hold_planned_cycles"] = obs.plannedCycles;
    fields["hold_zero"] = obs.zero;
    fields["hold_aliases"] = obs.aliases;
    fields["hold_scheduled"] = obs.scheduled;
    fields["hold_released"] = obs.released;
    fields["hold_released_cycles"] = obs.releasedCycles;
    fields["hold_applied"] = obs.applied;
    fields["hold_applied_cycles"] = obs.appliedCycles;
    fields["hold_missed"] = obs.missed;
    fields["hold_missed_cycles"] = obs.missedCycles;
    fields["hold_squashed"] = obs.squashed;
    fields["hold_squashed_released"] = obs.squashedReleased;
    fields["hold_pending"] = obs.scheduled - obs.squashed - obs.applied;
    fields["hold_identity_errors"] = 0; // A mismatch aborts at retirement.
}

} // namespace gem5::hold

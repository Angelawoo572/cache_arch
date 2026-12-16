/*
 * Commit-ordered differential matching for M9. No future outcomes, offline
 * slices, cache residency, or conventional candidates are predictor inputs.
 * See measurement/traversal/detector.md for the sampling and port assumptions.
 */
#ifndef NP_EXT_M9_DETECTOR_HH
#define NP_EXT_M9_DETECTOR_HH

#include <array>
#include <cstdint>

namespace m9
{

struct Relation
{
    uint64_t producer = 0;
    uint64_t consumer = 0;
    uint64_t base = 0;
    unsigned bytes = 0; // Width of a field at the producer, not the target.
    int shift = 0;
    uint32_t serial = 0;
    bool drop = false;
    uint64_t decision = 0; // Absolute cycle for the child mask, after a shared root.

    static uint64_t offset(uint64_t v, int s)
    {
        // Same seven forms and unsigned modular arithmetic as np_relations.py.
        if (s >= 0)
            return v << s;
        unsigned k = -s;
        return (v >> k) << (k - 3);
    }

    uint64_t apply(uint64_t v) const
    {
        if (bytes < 8)
            v &= (uint64_t(1) << (8 * bytes)) - 1;
        return base + offset(v, shift);
    }

    uint64_t id() const { return serial; }
};

class Detector
{
  public:
    // The caller schedules delayed events. These methods do not own a clock.
    static constexpr unsigned LookupCycles = 2;
    static constexpr unsigned ObserveCycles = 4;
    static constexpr unsigned FeedbackCycles = 1;
    static constexpr unsigned Capacity = 16;
    static constexpr unsigned History = 64;
    static constexpr unsigned MaxLag = 40;
    static constexpr unsigned Fanout = 3;

    void observe(uint64_t pc, uint64_t va, uint64_t value, unsigned bytes)
    {
        // Never put the current value into the ring before testing producers.
        // Unsupported widths leave a hole so distances stay in load units.
        if (bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8) {
            Context &c = context(pc);
            validate(c, va);
            discover(c, va);
            c.va = va;
            c.stamp = clock;
            c.valid = true;
            if (bytes < 8)
                value &= (uint64_t(1) << (8 * bytes)) - 1;
            ring[clock % History] = {pc, value, bytes};
        } else {
            ring[clock % History] = {};
        }
        if ((++clock & 1023u) == 0) {
            for (auto &s : slots)
                weaken(s);
        }
    }

    template<class F>
    void each(uint64_t pc, F fn) const
    {
        std::array<const Slot *, Fanout> best{};
        for (const auto &s : slots) {
            if (!s.active || s.rel.producer != pc)
                continue;
            const Slot *candidate = &s;
            for (auto &p : best) {
                if (!p || better(*candidate, *p)) {
                    const Slot *old = p;
                    p = candidate;
                    candidate = old;
                    if (!candidate)
                        break;
                }
            }
        }
        for (const Slot *s : best) {
            if (s)
                fn(s->rel);
        }
    }

    template<class F>
    void all(F fn) const
    {
        for (const auto &s : slots) {
            if (s.active)
                fn(s.rel);
        }
    }

    void feedback(uint64_t id, bool useful)
    {
        if (!id)
            return;
        for (auto &s : slots) {
            if (s.confidence && s.rel.id() == id) {
                if (useful && s.use < 7)
                    ++s.use;
                if (!useful && s.use)
                    --s.use;
                return;
            }
        }
    }

  private:
    struct Sample
    {
        uint64_t pc = 0, value = 0;
        unsigned bytes = 0;
    };

    struct Context
    {
        uint64_t pc = 0, va = 0;
        uint32_t stamp = 0;
        unsigned nextLag = 0, validateAt = 0;
        bool valid = false;
    };

    struct Slot
    {
        Relation rel;
        unsigned lag = 0, confidence = 0, use = 3;
        uint16_t distinct = 0;
        uint8_t firstDelta = 0;
        bool varied = false, active = false;
    };

    std::array<Sample, History> ring{};
    std::array<Context, 16> contexts{};
    std::array<Slot, Capacity> slots{};
    uint32_t clock = 0, serial = 0;

    static bool better(const Slot &a, const Slot &b)
    {
        if (a.use != b.use)
            return a.use > b.use;
        if (a.confidence != b.confidence)
            return a.confidence > b.confidence;
        return a.lag < b.lag;
    }

    Context &context(uint64_t pc)
    {
        // Two ways. Instructions on x86 can start at any byte.
        unsigned i = 2 * ((pc ^ (pc >> 3) ^ (pc >> 9)) & 7);
        Context &a = contexts[i], &b = contexts[i + 1];
        if (a.valid && a.pc == pc)
            return a;
        if (b.valid && b.pc == pc)
            return b;
        Context &c = (!a.valid || (b.valid &&
                        clock - a.stamp >= clock - b.stamp)) ? a : b;
        c = {};
        c.pc = pc;
        return c;
    }

    static uint8_t fold(uint64_t x)
    {
        x ^= x >> 32;
        x ^= x >> 16;
        x ^= x >> 8;
        return static_cast<uint8_t>(x);
    }

    static uint16_t fingerprint(uint64_t va)
    {
        uint8_t f = fold(va);
        return uint16_t(1) << ((f ^ (f >> 4)) & 15);
    }

    static void weaken(Slot &s)
    {
        if (s.confidence)
            --s.confidence;
        if (s.confidence < 32)
            s.active = false;
    }

    void validate(Context &c, uint64_t va)
    {
        // One existing candidate per consumer occurrence. A failed match
        // costs a quarter of a match to allow conditional fan-out.
        for (unsigned i = 0; i < Capacity; ++i) {
            unsigned index = (c.validateAt + i) % Capacity;
            Slot &s = slots[index];
            if (!s.confidence || s.rel.consumer != c.pc)
                continue;
            c.validateAt = (index + 1) % Capacity;
            const Sample &p = ring[(clock - s.lag) % History];
            if (p.pc != s.rel.producer || p.bytes != s.rel.bytes ||
                s.rel.apply(p.value) != va) {
                weaken(s);
                return;
            }
            s.confidence = s.confidence >= 123 ? 127 : s.confidence + 4;
            s.distinct |= fingerprint(va);
            if (c.valid && c.va != va && fold(va - c.va) != s.firstDelta)
                s.varied = true;
            if (!s.varied || __builtin_popcount(s.distinct) < 4) {
                // Do not pin the table with perfectly lockstep streams
                // or repeated constants that could never be promoted.
                if (s.confidence > 31)
                    s.confidence = 31;
            } else if (s.confidence >= 64) {
                s.active = true;
            }
            return;
        }
    }

    void discover(Context &c, uint64_t va)
    {
        if (!c.valid || va == c.va)
            return;
        // Probe 1..40, then repeat the common lags 1..8 three more times.
        // Differential discovery needs two prior samples at the same lag.
        unsigned k = c.nextLag;
        c.nextLag = (k + 1) % 64;
        unsigned lag = 1 + (k < MaxLag ? k : k % 8);
        if (clock - c.stamp > History - lag)
            return;
        const Sample &p = ring[(clock - lag) % History];
        const Sample &q = ring[(c.stamp - lag) % History];
        if (!p.bytes || p.pc != q.pc || p.bytes != q.bytes)
            return;
        const uint64_t delta = va - c.va;
        constexpr int shifts[] = {0, 1, 2, 3, -6, -5, -3};
        for (int shift : shifts) {
            uint64_t x = Relation::offset(p.value, shift);
            if (x - Relation::offset(q.value, shift) == delta) {
                install({p.pc, c.pc, va - x, p.bytes, shift, 0}, lag,
                        va, c.va);
                return;
            }
        }
    }

    void install(Relation r, unsigned lag, uint64_t va, uint64_t oldVa)
    {
        Slot *victim = &slots.front();
        for (auto &s : slots) {
            // One slot per transform. A second base can coexist for the
            // same PC pair, e.g. alternating BFS frontier bitmaps.
            if (s.confidence && s.rel.producer == r.producer &&
                s.rel.consumer == r.consumer && s.rel.bytes == r.bytes &&
                s.rel.base == r.base && s.rel.shift == r.shift)
                return;
            if (s.confidence < victim->confidence ||
                (s.confidence == victim->confidence && s.use < victim->use))
                victim = &s;
        }
        // Protect trained slots. Score decay eventually admits new phases.
        if (victim->confidence >= 32)
            return;
        if (++serial == 0)
            ++serial;
        r.serial = serial;
        *victim = {};
        victim->rel = r;
        victim->lag = lag;
        victim->confidence = 8;
        victim->firstDelta = fold(va - oldVa);
        victim->distinct = fingerprint(va) | fingerprint(oldVa);
    }
};

} // namespace m9
#endif

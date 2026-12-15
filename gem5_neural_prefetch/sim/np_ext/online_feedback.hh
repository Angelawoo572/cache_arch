// Finite, physical-line provenance for online predictor inputs. The simulator's
// detailed issue and lifecycle logs are independent of these direct maps.
// The third map is active only when an LLC ML port is configured.
#pragma once

#include <array>
#include <cstdint>

namespace online {
class FeedbackDirectory {
    using U = uint64_t;
    static constexpr unsigned Entries = 64;
    struct Slot {
        U tag = 0;
        unsigned source = 0;
        bool filled = false;
    };
    std::array<std::array<Slot, Entries>, 3> levels{};

    Slot& lookup(unsigned level, U pa) {
        return levels[level - 1][(pa >> 6) & (Entries - 1)];
    }
    static bool matches(const Slot& slot, U pa) {
        return slot.source && slot.tag == (pa >> 12);
    }

  public:
    enum Source : unsigned { Stride = 1, Spp = 2, Learned = 16 };
    struct Result {
        unsigned flags = 0;
        bool rescued = false;
    };
    U conflicts = 0;

    void issue(unsigned level, U pa, Source source) {
        auto& slot = lookup(level, pa);
        conflicts += slot.source && !matches(slot, pa);
        slot = {pa >> 12, source, false};
    }
    void fill(unsigned level, U pa, unsigned source) {
        auto& slot = lookup(level, pa);
        if (!matches(slot, pa) || slot.filled) return;
        if (source == slot.source) slot.filled = true;
        else slot = {};
    }
    void discard(unsigned level, U pa, bool filled) {
        auto& slot = lookup(level, pa);
        if (matches(slot, pa) && slot.filled == filled) slot = {};
    }

    // Bits 0..3 follow the committed training stream. Bits 4..5 record which
    // of two adjacent lines actually missed. Physical and virtual parity agree
    // within a page and across page boundaries, including nonadjacent frames.
    Result observe(unsigned level, U pa, bool miss, bool demand, bool read, bool marked) {
        auto& slot = lookup(level, pa);
        const bool load = demand && read;
        Result out;
        if (load && level == 2 && miss) out.flags |= 1;
        if (matches(slot, pa)) {
            if (miss && demand && !slot.filled) {
                if (load && slot.source != Learned) out.flags |= 2;
                slot = {}; // late merge consumes the tag before the fill
            } else if (!miss && slot.filled) {
                if (load && marked) {
                    if (slot.source == Learned) out.rescued = true;
                    else out.flags |= slot.source == Stride ? 4u : 8u;
                }
                // Includes diversion by another prefetch or an unmarked hit.
                slot = {};
            }
        }
        if (out.flags & 3) out.flags |= 16u << ((pa >> 6) & 1);
        return out;
    }
};
} // namespace online

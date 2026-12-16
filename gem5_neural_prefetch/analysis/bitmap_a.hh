// Spatial filter shared by trace replay and gem5. All scores use Q7 inputs,
// signed byte weights and a common accumulator scale set during training.
#pragma once
#include "distance_core.hh"

#include <array>
#include <fstream>
#include <stdexcept>
#include <string>

namespace bitmap {
struct Plan {
    unsigned n = 0;
    std::array<int, 4> delta{};
};

struct Head {
    dist::Shape bank{};
    unsigned macs = 0, ii = 0, latency = 0, degree = 0, kernel = 0;
    bool counts = false, ramp = false;
    int position = 0, service = 0;
    int cut = 0;
    std::array<int, 5> taps{};
    std::array<int, 3> context{};

    void load(const std::string &file) {
        std::ifstream f(file);
        std::string version;
        f >> version >> bank.bins >> bank.width >> bank.stride >> bank.depth
          >> bank.decay >> bank.slots >> bank.horizon >> kernel >> degree
          >> macs >> ii >> latency >> cut;
        bank.check();
        ramp = version == "A2";
        if (!f || (!ramp && version != "A1") || !degree || degree > Plan{}.delta.size() ||
            !kernel || !(kernel & 1) || kernel > taps.size() || bank.stride != bank.width)
            throw std::runtime_error("invalid spatial filter " + file);
        for (unsigned k = 0; k < kernel; ++k) f >> taps[k];
        for (int &weight : context) f >> weight;
        position = service = 0;
        if (ramp) f >> position >> service;
        if (!f) throw std::runtime_error("short spatial filter " + file);
        if (ramp && (position < -127 || position > 127 || service < -127 || service > 127))
            throw std::runtime_error("invalid spatial slope " + file);
    }

    Plan predict(const int8_t *x, uint64_t baseLine, const dist::Recent &recent) const {
        int shift = 0;
        if (!counts)
            for (unsigned i = 0; i < context.size(); ++i)
                shift += context[i] * x[bank.bins + i];
        // A2 keeps the calibrated cutoff in units of BINS times the A1
        // score. Compute one slope per trigger, then step it across bins.
        const int slope = ramp && !counts ? 127 * position + service * x[bank.bins + 2] : 0;
        int offset = (1 - int(bank.bins)) * slope;
        std::array<int, dist::MaxBins> scores{};
        for (unsigned b = 0; b < bank.bins; ++b) {
            if (counts) {
                scores[b] = x[b];
                continue;
            }
            scores[b] = shift;
            for (unsigned k = 0; k < kernel; ++k) {
                const int j = int(b + k) - int(kernel / 2);
                if (j >= 0 && j < int(bank.bins))
                    scores[b] += taps[k] * x[j];
            }
            if (ramp) {
                scores[b] = int(bank.bins) * scores[b] + offset;
                offset += 2 * slope;
            }
        }
        return select(scores,baseLine,recent);
    }

    template<size_t N>
    Plan select(std::array<int,N> scores, uint64_t baseLine, const dist::Recent &recent) const {
        Plan result;
        // Zero padding, stable distance-order ties. An unavailable bin consumes
        // its ranking position but never takes a slot from the shared issuer.
        for (unsigned rank = 0; rank < std::min<unsigned>(degree, result.delta.size()); ++rank) {
            auto winner = std::max_element(scores.begin(), scores.begin() + bank.bins);
            if (*winner < (counts ? 1 : cut)) break;
            const int d = recent.choose(bank, baseLine, unsigned(winner - scores.begin()));
            *winner = INT32_MIN;
            if (d) result.delta[result.n++] = d;
        }
        return result;
    }
};
} // namespace bitmap

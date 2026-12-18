// A field candidate names a real word within a line. This neural stage
// receives published features and returns signed Q10 logits, never addresses.
#pragma once
#include "retain_models.hh"

namespace qfield {
using Tokens = std::array<std::array<int8_t,14>,4>;
using Scores = std::array<int,4>;

// The branch predictor uses the same fixed-point datapaths as the earlier
// jump ranker. Its training target, input meanings and weights are separate.
struct Model {
    retain::Scorer field;

    void load(std::istream &in) { field.load(in); }
    bool active() const { return field.active(); }
    unsigned macs(unsigned n) const { return field.macs(n); }
    unsigned latency(unsigned n) const { return field.latency(n); }

    Scores score(const Tokens &features, unsigned n) const {
        // The first six nibbles are one common query. Remaining nibbles
        // describe a pointer field in the same stable order as in training.
        pathmem::Snapshot x;
        x.n = n;
        for (unsigned i=0; i<n; ++i)
            std::copy(features[i].begin(), features[i].end(), x.features[i].begin());
        const auto logits = field.scores(x);
        Scores out;
        std::copy_n(logits.begin(), out.size(), out.begin());
        return out;
    }
};
} // namespace qfield

#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>

namespace enc {
// Dense INT8 weights, signed Q5 inputs, Q5 hidden units, Q4 output logits.
// Hidden residuals join the dot product before ties-to-even rounding.
struct Layer {
    unsigned rows, cols;
    int shift;
    std::vector<int> weight, bias;
    void load(std::istream &in, unsigned d, unsigned n, bool last = false) {
        rows = d;
        cols = n;
        int exp;
        if (!(in >> exp) || exp > 0 || exp < -40)
            throw std::runtime_error("invalid distance encoder exponent");
        shift = int(last) - exp;
        weight.resize(d * n);
        bias.resize(n);
        for (auto &v : weight) in >> v;
        for (auto &v : bias) in >> v;
    }
    int round(int64_t v) const {
        if (!shift) return int(v);
        int64_t a = v < 0 ? -v : v;
        int64_t whole = a >> shift;
        int64_t frac = a - (whole << shift);
        int64_t half = int64_t(1) << (shift - 1);
        whole += frac > half || (frac == half && (whole & 1));
        return int(v < 0 ? -whole : whole);
    }
    void apply(const int *x, int *out, bool skip = false, bool last = false) const {
        std::copy(bias.begin(), bias.end(), out);
        for (unsigned i = 0; i < rows; ++i)
            for (unsigned j = 0; j < cols; ++j)
                out[j] += x[i] * weight[i * cols + j];
        for (unsigned j = 0; j < cols; ++j) {
            int64_t v = out[j];
            if (skip) v += int64_t(x[j]) << shift;
            out[j] = last ? std::clamp(round(v), -128, 128) : std::clamp(round(v), 0, 127);
        }
    }
};

struct Eval {
    static constexpr unsigned Steps = 8;
    unsigned bins, fields, width, channels;
    int cutoff;
    bool deep, residual, spatial, temporal;
    Layer conv[3], first, second, final;
    std::vector<int8_t> history;
    std::vector<int> query, a, b, scores;

    void load(std::istream &in) {
        std::string kind;
        unsigned slots;
        if (!(in >> kind >> bins >> width >> channels >> slots >> cutoff))
            throw std::runtime_error("missing distance encoder specification");
        residual = kind == "residual";
        deep = residual || kind == "deep";
        spatial = kind == "cnn";
        temporal = kind == "tcn";
        if (!deep && !spatial && !temporal && kind != "mlp")
            throw std::runtime_error("unknown distance encoder");
        fields = bins + 3;
        unsigned joined = fields;
        if (spatial) {
            conv[0].load(in, 3, channels);
            joined += bins * channels;
        }
        if (temporal) {
            for (unsigned j = 0; j < 3; ++j)
                conv[j].load(in, 2 * (j ? channels : fields), channels);
            joined += channels;
            history.assign(slots * Steps * fields, 0);
        }
        first.load(in, joined, width);
        if (deep) second.load(in, width, width);
        final.load(in, width, bins + 1, true);
        if (!in) throw std::runtime_error("incomplete distance encoder");
        query.resize(joined);
        a.resize(std::max({width, Steps * fields, Steps * channels}));
        b.resize(a.size());
        scores.resize(bins + 1);
    }

    static int q5(int x) {
        // Divide by 127, so halfway ties are impossible.
        return (x * 32 + (x < 0 ? -63 : 63)) / 127;
    }

    int choose(const int8_t *x, unsigned index, bool reset) {
        for (unsigned i = 0; i < fields; ++i)
            query[i] = q5(x[i]);
        if (spatial) {
            for (unsigned j = 0; j < bins; ++j) {
                int taps[] = {j ? query[j-1] : 0, query[j], j+1 < bins ? query[j+1] : 0};
                conv[0].apply(taps, query.data() + fields + j * channels);
            }
        }
        if (temporal) {
            auto *h = history.data() + index * Steps * fields;
            if (reset) std::fill_n(h, Steps * fields, 0);
            std::copy_n(h, Steps * fields, a.data());
            std::move(h + fields, h + Steps * fields, h);
            std::copy_n(query.data(), fields, h + (Steps-1) * fields);
            // The dot products see only the eight snapshots preceding this query.
            for (unsigned j = 0; j < 3; ++j) {
                for (unsigned k = 0; k < (Steps >> (j+1)); ++k)
                    conv[j].apply(a.data() + k * conv[j].rows, b.data() + k * channels);
                a.swap(b);
            }
            std::copy_n(a.data(), channels, query.data() + fields);
        }
        first.apply(query.data(), a.data());
        if (deep) second.apply(a.data(), b.data(), residual);
        final.apply(deep ? b.data() : a.data(), scores.data(), false, true);
        int best = std::max_element(scores.begin(), scores.end()-1) - scores.begin();
        return scores[best] - scores[bins] >= cutoff ? best : int(bins);
    }
};
} // namespace enc

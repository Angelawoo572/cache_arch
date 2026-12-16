// Rank possible future elements of one producer. A decision returns a lead in
// producer steps. The traversal engine still computes the root and child VAs.
#pragma once

#include "route_head.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace position {

struct Head {
    unsigned macs = 0, ii = 0, latency = 0, n = 0;

  private:
    static constexpr unsigned Max = 16;
    using Query = std::array<int8_t, 15>;
    using Key = std::array<int8_t, 8>;
    using Scores = std::array<int, Max>;
    template<std::size_t Rows, std::size_t Cols>
    using Matrix = std::array<std::array<int8_t, Cols>, Rows>;

    enum Mode { Fixed, Mlp, One, Two } mode = Fixed;
    unsigned reference = 0, constant = 0;
    std::array<unsigned, Max> leads{};
    std::array<Key, Max> base{};

    Matrix<15, 4> current{};
    Matrix<8, 4> candidate{};
    std::array<int, 4> bias{};
    std::array<int8_t, 4> output{};
    int shift = 0;

    struct Reader {
        int rq = 0, rk = 0, right = 0;
        Matrix<15, 2> q{};
        Matrix<8, 2> k{};
    };
    std::array<Reader, 2> heads{};
    std::array<uint8_t, 128> lut{};

    // Match NumPy's add-half then arithmetic shift, including negative ties.
    static int64_t scaled(int64_t x, int r) {
        if (r <= 0) return x * (int64_t{1} << -r);
        x += int64_t{1} << (r - 1);
        return x < 0 ? -1 - ((-1 - x) >> r) : x >> r;
    }

    template<std::size_t In, std::size_t Out>
    static std::array<int, Out> dot(const std::array<int8_t, In> &x,
                                    const Matrix<In, Out> &w) {
        std::array<int, Out> sum{};
        for (unsigned i = 0; i < In; ++i)
            for (unsigned j = 0; j < Out; ++j)
                sum[j] += x[i] * w[i][j];
        return sum;
    }

    template<std::size_t In>
    static std::array<int, 2> project(const std::array<int8_t, In> &x,
                                      const Matrix<In, 2> &w, int r) {
        auto z = dot(x, w);
        for (auto &v : z)
            v = int(std::clamp<int64_t>(scaled(v, r), -127, 127));
        return z;
    }

    // Converting signed offsets to unsigned before masking also handles
    // descending strides. The line comparison is equivalent to floor(a / 64).
    Key features(unsigned i, int64_t addr, uint64_t refLine, int gap) const {
        auto key = base[i];
        const unsigned offset = uint64_t(addr) & 63;
        key[3] = int8_t(brain_c::scale(offset, 63));
        key[4] = (uint64_t(addr) >> 6) == refLine ? 32 : 0;
        key[5] = offset == 0 ? 32 : 0;
        key[6] = int8_t(std::clamp(key[1] + gap, -32, 32));
        return key;
    }

    void rankMlp(const Query &x, const std::array<Key, Max> &keys, Scores &scores) const {
        const auto shared = dot(x, current);
        for (unsigned i = 0; i < n; ++i) {
            const auto local = dot(keys[i], candidate);
            int score = 0;
            for (unsigned j = 0; j < shared.size(); ++j) {
                const int64_t z = int64_t(bias[j]) + shared[j] + local[j];
                score += int(std::clamp<int64_t>(scaled(z, shift), 0, 127)) * output[j];
            }
            scores[i] = score;
        }
    }

    void rankAttention(const Query &x, const std::array<Key, Max> &keys, Scores &scores) const {
        std::array<std::array<uint8_t, Max>, 2> weights;
        int total[2]{};
        for (unsigned h = 0; h < 2; ++h) {
            const Reader &r = heads[h];
            const auto q = project(x, r.q, r.rq);
            for (unsigned i = 0; i < n; ++i) {
                const auto k = project(keys[i], r.k, r.rk);
                scores[i] = q[0] * k[0] + q[1] * k[1];
            }
            // Softmax preserves the ordering for a single head.
            if (mode == One) return;
            const int peak = *std::max_element(scores.begin(), scores.begin() + n);
            const auto high = scaled(peak, r.right);
            for (unsigned i = 0; i < n; ++i) {
                const auto diff = high - scaled(scores[i], r.right);
                weights[h][i] = lut[std::min<int64_t>(diff, 127)];
                total[h] += weights[h][i];
            }
        }
        // Drop the common denominator of the mean of normalized head weights.
        for (unsigned i = 0; i < n; ++i)
            scores[i] = weights[0][i] * total[1] + weights[1][i] * total[0];
    }

  public:
    void load(const std::string &file) {
        std::ifstream in(file);
        std::string tag, kind;
        in >> tag >> n >> reference;
        if (!in || tag != "positions1" || !n || n > Max)
            throw std::runtime_error("invalid position header " + file);
        unsigned largest = 1;
        for (unsigned i = 0; i < n; ++i) {
            in >> leads[i];
            largest = std::max(largest, leads[i]);
        }
        in >> macs >> ii >> latency >> tag;
        if (tag == "fixed1") {
            if (!(in >> constant))
                throw std::runtime_error("missing constant lead " + file);
            mode = Fixed;
            macs = ii = latency = 0;
            return;
        }
        if (!(in >> kind) || tag != "field1")
            throw std::runtime_error("invalid position model " + file);
        for (unsigned i = 0; i < n; ++i) {
            const auto d = leads[i];
            base[i][0] = int8_t(brain_c::scale(d, largest));
            base[i][1] = int8_t(brain_c::lg(d));
            base[i][2] = d == reference ? 0 : d < reference ? -32 : 32;
            base[i][7] = d == reference ? 32 : 0;
        }
        auto readBytes = [&](auto &row) {
            for (auto &v : row) {
                int value;
                if (!(in >> value) || value < -128 || value > 127)
                    throw std::runtime_error("invalid position weight " + file);
                v = int8_t(value);
            }
        };
        auto readShift = [&]() {
            int value;
            if (!(in >> value) || value < -24 || value > 62)
                throw std::runtime_error("invalid position shift " + file);
            return value;
        };
        if (kind == "mlp") {
            mode = Mlp;
            shift = readShift();
            for (auto &row : current) readBytes(row);
            for (auto &row : candidate) readBytes(row);
            for (auto &v : bias) in >> v;
            readBytes(output);
        } else {
            if (kind == "one") mode = One;
            else if (kind == "two") mode = Two;
            else throw std::runtime_error("unknown position model " + file);
            for (unsigned h = 0; h < (mode == Two ? 2u : 1u); ++h) {
                auto &r = heads[h];
                r.rq = readShift();
                r.rk = readShift();
                r.right = readShift();
                for (auto &row : r.q) readBytes(row);
                for (auto &row : r.k) readBytes(row);
            }
            if (mode == Two) {
                for (auto &v : lut) {
                    unsigned value;
                    if (!(in >> value) || value > 255)
                        throw std::runtime_error("invalid position table " + file);
                    v = uint8_t(value);
                }
            }
        }
    }

    unsigned choose(const ::route::Vector &raw, uint64_t va, int stride) const {
        if (mode == Fixed) return constant;
        if (n == 1) return leads[0];
        Query x;
        // Feature 4 is the previous policy's lead. The candidate supplies it.
        for (unsigned i = 0; i < x.size(); ++i) x[i] = raw[i + (i >= 4)];
        const int64_t offset = va & 63;
        const uint64_t refLine = uint64_t(offset + int64_t(stride) * reference) >> 6;
        std::array<Key, Max> keys;
        for (unsigned i = 0; i < n; ++i) {
            const int64_t addr = offset + int64_t(stride) * leads[i];
            keys[i] = features(i, addr, refLine, raw[2] - raw[9]);
        }
        Scores scores;
        if (mode == Mlp) rankMlp(x, keys, scores);
        else rankAttention(x, keys, scores);
        auto winner = std::max_element(scores.begin(), scores.begin() + n);
        return leads[winner - scores.begin()];
    }
};

} // namespace position

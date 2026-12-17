// The same encoder reads each consumer's published history. Each active
// consumer queries both encoded rows and gets a score for every producer lead.
#pragma once

#include "route_head.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

namespace dual {

struct Head {
    unsigned width = 0, heads = 0, n = 0;

  private:
    static constexpr unsigned Width = 8, Leads = 16;
    using Hidden = std::array<int8_t, Width>;
    using Pair = std::array<int32_t, 2>;
    using Logits = std::array<int32_t, Leads>;
    using Scores = std::array<Logits, 2>;

    template<std::size_t Rows, std::size_t Cols>
    using Matrix = std::array<std::array<int8_t, Cols>, Rows>;

    struct Reader {
        int rq = 0, rk = 0, right = 0;
        Matrix<Width, 2> q{}, k{};
        Matrix<Width, Leads> value{};
    };

    int encoderShift = 0;
    Matrix<16, Width> encoder{};
    std::array<int32_t, Width> bias{};
    Matrix<Width, Leads> direct{};
    std::array<uint8_t, 128> lut{};
    std::array<Reader, 2> readers{};

    // Add half, then round down, including for negative ties.
    static int64_t scaled(int64_t z, int shift) {
        if (shift <= 0) return z * (int64_t{1} << -shift);
        const auto x = z + (int64_t{1} << (shift - 1));
        return x < 0 ? -1 - ((-1 - x) >> shift) : x >> shift;
    }

    Hidden encode(const ::route::Vector &x) const {
        Hidden row{};
        for (unsigned j = 0; j < width; ++j) {
            int64_t z = bias[j];
            for (unsigned i = 0; i < x.size(); ++i) z += x[i] * encoder[i][j];
            row[j] = int8_t(std::clamp<int64_t>(scaled(z, encoderShift), 0, 127));
        }
        return row;
    }

    Pair project(const Hidden &x, const Matrix<Width, 2> &w, int shift) const {
        Pair pair{};
        for (unsigned j = 0; j < 2; ++j) {
            int32_t z = 0;
            for (unsigned i = 0; i < width; ++i) z += x[i] * w[i][j];
            pair[j] = int32_t(std::clamp<int64_t>(scaled(z, shift), -127, 127));
        }
        return pair;
    }

    Logits decode(const Hidden &x, const Matrix<Width, Leads> &w) const {
        Logits row{};
        for (unsigned i = 0; i < width; ++i)
            for (unsigned j = 0; j < n; ++j)
                row[j] += x[i] * w[i][j];
        return row;
    }

  public:
    void load(const std::string &path) {
        std::ifstream in(path);
        std::string tag;
        in >> tag >> heads >> width >> n;
        if (!in || tag != "dual1" || heads > readers.size() ||
            !width || width > Width || !n || n > Leads)
            throw std::runtime_error("invalid dual model header " + path);

        auto shift = [&]() {
            int v;
            if (!(in >> v) || v < -24 || v > 62)
                throw std::runtime_error("invalid dual model shift " + path);
            return v;
        };
        auto readMatrix = [&](auto &w, unsigned rows, unsigned cols) {
            for (unsigned i = 0; i < rows; ++i) {
                for (unsigned j = 0; j < cols; ++j) {
                    int v;
                    if (!(in >> v) || v < -128 || v > 127)
                        throw std::runtime_error("invalid dual model weight " + path);
                    w[i][j] = int8_t(v);
                }
            }
        };
        encoderShift = shift();
        readMatrix(encoder, 16, width);
        for (unsigned i = 0; i < width; ++i)
            if (!(in >> bias[i])) throw std::runtime_error("missing dual model bias " + path);
        readMatrix(direct, width, n);
        if (heads) {
            for (auto &entry : lut) {
                int v;
                if (!(in >> v) || v < 0 || v > 255)
                    throw std::runtime_error("invalid dual model table " + path);
                entry = uint8_t(v);
            }
        }
        for (unsigned h = 0; h < heads; ++h) {
            auto &r = readers[h];
            r.rq = shift();
            r.rk = shift();
            r.right = shift();
            readMatrix(r.q, width, 2);
            readMatrix(r.k, width, 2);
            readMatrix(r.value, width, n);
        }
    }

    Scores score(const std::array<::route::Vector, 4> &edges, unsigned count) const {
        if (count != 1 && count != 2)
            throw std::runtime_error("dual scoring requires one or two consumers");

        std::array<Hidden, 2> x{};
        Scores out{};
        for (unsigned i = 0; i < count; ++i) {
            x[i] = encode(edges[i]);
            out[i] = decode(x[i], direct);
            for (unsigned j = 0; j < n; ++j) out[i][j] *= 256;
        }
        for (unsigned h = 0; h < heads; ++h) {
            const auto &r = readers[h];
            const auto first = decode(x[0], r.value);
            // With a single consumer its attention weight is exactly one.
            if (count == 1) {
                for (unsigned j = 0; j < n; ++j) out[0][j] += 256 * first[j];
                continue;
            }
            const auto second = decode(x[1], r.value);
            const auto k0 = project(x[0], r.k, r.rk);
            const auto k1 = project(x[1], r.k, r.rk);
            for (unsigned i = 0; i < count; ++i) {
                const auto q = project(x[i], r.q, r.rq);
                // For two keys, softmax depends only on their logit difference.
                const auto delta = scaled(q[0] * (k0[0] - k1[0]) +
                                          q[1] * (k0[1] - k1[1]), r.right);
                const auto mag = delta < 0 ? -delta : delta;
                const int small = lut[std::min<int64_t>(mag, 127)];
                const int w = delta < 0 ? small : 256 - small;
                for (unsigned j = 0; j < n; ++j)
                    out[i][j] += 256 * second[j] + w * (first[j] - second[j]);
            }
        }
        return out;
    }
};

} // namespace dual

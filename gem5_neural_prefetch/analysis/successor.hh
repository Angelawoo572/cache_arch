// Temporal A. A demand can consult old paths before its value is available.
// Only retired loads write history. No teaching signal enters this header.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace successor {
using U = uint64_t;
using B = uint8_t;
constexpr unsigned Ways = 3, Q = 6, D = Q + 8;
constexpr unsigned Lags[Ways] = {1, 2, 4};
using Input = std::array<B, D>;

inline B logbin(U v) {
    return v ? std::min(15, 64 - __builtin_clzll(v)) : 0;
}

// XOR-fold byte addresses and PC tags. Selection and row index use disjoint bits.
inline uint32_t hash(U pc, U va) {
    U x = (va >> 6) ^ (va << 11) ^ (va >> 19) ^ (pc << 5) ^ (pc >> 7);
    return uint32_t(x ^ (x >> 23) ^ (x << 7) ^ (x >> 11));
}

struct Proposal {
    std::array<U, Ways> lines{};
    std::array<Input, Ways> features{};
};

class History {
    struct Observation { U pc, va, at; B cost; };
    struct Row {
        U va = 0;
        uint16_t pc = 0;
        bool valid = false;
        B cost = 0;
        uint32_t stamp = 0;
        std::array<U, Ways> lines{};
        std::array<B, Ways> costs{}, stability{}, spacing{};
        bool matches(U p, U a) const {
            return valid && va == a && pc == uint16_t(p);
        }
    };
    struct Write { U time, idx; Row value; };
    std::vector<Row> rows;
    std::deque<Observation> path;
    std::deque<Write> writes;
    U sample = 0, lastRead = 0;

    bool select(U h) const { return !(h & (sample - 1)); }
    U index(U h) const { return (h / sample) & (rows.size() - 1); }
    void publish(U now) {
        while (!writes.empty() && writes.front().time < now) {
            const auto &w = writes.front();
            rows[w.idx] = w.value;
            writes.pop_front();
        }
    }

  public:
    U drops = 0, collisions = 0;
    void setup(unsigned slots, unsigned rate) {
        if (!slots || (slots & (slots - 1)) || !rate || (rate & (rate - 1)))
            throw std::runtime_error("Expected power-of-two temporal geometry");
        rows.resize(slots);
        sample = rate;
    }
    bool active() const { return sample != 0; }

    // Collapse adjacent loads of the same line. The next field of a node
    // cannot count as a successful forecast of the next node.
    void retire(U now, U pc, U va, U service) {
        publish(now);
        if (!path.empty() && (path.back().va >> 6) == (va >> 6)) return;
        path.push_back({pc, va, now, logbin(service)});
        if (path.size() <= Lags[Ways - 1]) return;
        const auto src = path.front();
        auto h = hash(src.pc, src.va);
        if (select(h)) {
            auto slot = index(h);
            const auto &old = rows[slot];
            Row v;
            v.pc = uint16_t(src.pc);
            v.va = src.va;
            v.cost = src.cost;
            v.stamp = uint32_t(now);
            v.valid = true;
            for (unsigned i = 0; i < Ways; ++i) {
                const auto &dst = path[Lags[i]];
                v.lines[i] = dst.va >> 6;
                v.costs[i] = dst.cost;
                v.spacing[i] = logbin(dst.at - src.at);
                if (old.matches(src.pc, src.va) && old.lines[i] == v.lines[i])
                    v.stability[i] = std::min(15, old.stability[i] + 1);
            }
            if (writes.size() < 8) {
                U t = writes.empty() ? now + 3 : std::max(now + 3, writes.back().time + 1);
                writes.push_back({t, slot, v});
            } else ++drops;
        }
        path.pop_front();
    }

    bool read(U now, U pc, U va, Proposal &out) {
        publish(now);
        auto h = hash(pc, va);
        if (!select(h)) return false;
        if (lastRead == now) { ++collisions; return false; }
        lastRead = now;
        const auto &v = rows[index(h)];
        if (!v.matches(pc, va)) return false;
        out.lines = v.lines;
        B age = logbin(uint32_t(now - v.stamp) >> 8);
        B peak = *std::max_element(v.costs.begin(), v.costs.end());
        B best = *std::max_element(v.stability.begin(), v.stability.end());
        B worst = *std::min_element(v.stability.begin(), v.stability.end());
        B repeated = v.lines[0] == v.lines[1] || v.lines[0] == v.lines[2] ||
                     v.lines[1] == v.lines[2] ? 15 : 0;
        for (unsigned i = 0; i < Ways; ++i) {
            out.features[i] = {v.cost, age, peak, best, worst, repeated,
                B(i==0 ? 15 : 0), B(i==1 ? 15 : 0), B(i==2 ? 15 : 0),
                v.costs[i], v.stability[i], v.spacing[i],
                B((v.lines[i] >> 6) == (va >> 12) ? 15 : 0),
                logbin((v.lines[i] ^ (va >> 6)) & 65535)};
        }
        return true;
    }
};

// Two single-hidden-layer integer models. Gate sees only the query prefix.
// The shared additive scorer sees the same query with each successor key.
struct Mlp {
    unsigned n = 0, hidden = 0;
    int cut = 0;
    std::array<int,8> b{}, head{};
    std::array<std::array<int,D>,8> w{};
    void load(std::istream &in, unsigned inputs) {
        n = inputs;
        if (!(in >> hidden >> cut) || hidden == 0 || hidden > w.size())
            throw std::runtime_error("Invalid temporal weights");
        for (unsigned j=0; j<hidden; ++j) {
            in >> b[j] >> head[j];
            for (unsigned i=0; i<n; ++i) in >> w[j][i];
        }
        if (!in) throw std::runtime_error("Short temporal image");
    }
    int score(const Input &x) const {
        int y = 0;
        for (unsigned j=0; j<hidden; ++j) {
            int v = b[j];
            for (unsigned i=0; i<n; ++i) v += w[j][i]*x[i];
            y += std::clamp((v + 16) >> 5, 0, 127)*head[j];
        }
        return y;
    }
    unsigned macs(unsigned k) const { return k*hidden*(n+1); }
    unsigned rounds(unsigned k) const {
        return (k*hidden*n+31)/32 + (k*hidden+31)/32;
    }
    unsigned latency(unsigned k) const { return rounds(k)+3; }
};

struct Model {
    History history;
    Mlp gate, rank;
    unsigned degree = 0;
    void load(const std::string &file) {
        std::ifstream f(file);
        unsigned slots, rate;
        if (!(f >> slots >> rate >> degree) || !degree || degree > Ways)
            throw std::runtime_error("Invalid temporal policy "+file);
        history.setup(slots, rate);
        gate.load(f, Q);
        rank.load(f, D);
    }
};
} // namespace successor

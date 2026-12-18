// Gate A scores when to start a query. Share the past-state projection
// across possible leads, then combine it with the lead before the ReLU.
#pragma once

#include "successor.hh"

namespace qgate {

using Input = std::array<int8_t, 12>;
inline constexpr std::array<int, 6> leads{{0, 1, 2, 4, 8, 16}};
using Scores = std::array<int, leads.size()>;

struct Model {
    successor::Mlp net;
    bool extended=false;
    static constexpr std::array<int,8> wide{{0,1,2,4,8,16,32,64}};

    std::array<int,8> wideScores(const Input &x) const {
        std::array<int,8> y{};
        for (unsigned j=0;j<net.hidden;++j) {
            int state=net.b[j];
            for (unsigned i=0;i+1<x.size();++i)state+=x[i]*net.w[j][i];
            for (unsigned k=0;k<wide.size();++k) {
                int z=state+int(2*k)*net.w[j][x.size()-1];
                y[k]+=std::clamp((z+16)>>5,0,127)*net.head[j];
            }
        }
        return y;
    }

    void load(std::istream &in) {
        net.load(in, Input{}.size());
    }

    Scores scores(const Input &x) const {
        Scores y{};
        for (unsigned j = 0; j < net.hidden; ++j) {
            int state = net.b[j];
            for (unsigned i = 0; i + 1 < x.size(); ++i)
                state += x[i] * net.w[j][i];
            for (unsigned k = 0; k < leads.size(); ++k) {
                int z = state + std::min(15, leads[k]) * net.w[j][x.size() - 1];
                y[k] += std::clamp((z + 16) >> 5, 0, 127) * net.head[j];
            }
        }
        return y;
    }

    int choose(const Input &x) const {
        if(extended){
            auto y=wideScores(x);
            auto best=std::max_element(y.begin(),y.end());
            return *best<net.cut?-1:wide[best-y.begin()];
        }
        auto y = scores(x);
        auto best = std::max_element(y.begin(), y.end());
        return *best < net.cut ? -1 : leads[best - y.begin()];
    }

    unsigned macs() const {
        return net.hidden * (Input{}.size() - 1 + 2 * (extended ? wide.size() : leads.size()));
    }

    // Charge separate rounds for the shared projection, the lead term,
    // eight activation lanes, the final projection and a 3-stage max tree.
    unsigned latency() const {
        unsigned h = net.hidden, t = (extended ? wide.size() : leads.size()) * h;
        return ((Input{}.size() - 1) * h + 31) / 32 + 2 * ((t + 31) / 32)
             + (t + 7) / 8 + 3;
    }
};

} // namespace qgate

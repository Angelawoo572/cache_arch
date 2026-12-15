// Geometric control for attention's closest-operand proxy and a paired
// consumer audit of the independently exported discovery streams.
#include "discover_features.hh"
#include <iostream>
using namespace discover;

std::vector<Edge> minimum(const std::vector<Load>& x, U period, U base, int history) {
    Engine m;
    for (I i = 0; i < x.size(); ++i) {
        const auto& e = x[i];
        I at = I(ceilDiv(e.commit, period) - base);
        m.publish(at, i, 0);
        int n;
        unsigned mask = m.valid(e, at, history, n);
        if (mask) {
            const unsigned ties = closest(m, e, mask);
            m.queue(e, at + 4, mask, __builtin_ctz(ties));
        }
        m.push(e, i, at, 0, 2, {});
    }
    return std::move(m.edges);
}

int main(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("window period enable [tags...]");
    std::string w = argv[1], dir = "raw/plan/" + w + "/";
    U period = std::stoull(argv[2]), base = std::stoull(argv[3]) / period / 16 * 16;
    auto x = read<Load>("raw/m11/" + w + "/load.bin");
    auto small = minimum(x, period, base, 4);
    std::ofstream f(dir + "edges_minimum.bin", std::ios::binary);
    f.write(reinterpret_cast<const char*>(small.data()), sizeof(Edge) * small.size());
    f.close();
    if (!f) throw std::runtime_error("failed minimum export");
    std::cerr << w << " " << small.size() << " exported\n";

    std::vector<Byte> control(x.size()), reached(x.size());
    auto audit = [&](std::string tag, const std::vector<Edge>& edges) {
        U linked = 0, exact = 0, gaps = 0, unique = 0, common = 0;
        std::fill(reached.begin(), reached.end(), 0);
        for (const auto& edge : edges) {
            const auto& a = x[edge.ordinal];
            for (size_t j = edge.ordinal + 1; j < x.size() && j <= edge.ordinal + 16; ++j) {
                const auto& d = x[j];
                if (d.commit > a.commit + period * 1024 || d.pc == a.pc) break;
                if (d.pc != edge.consumer) continue;
                ++linked;
                if (a.value + edge.displacement == d.va) {
                    ++exact;
                    if (d.gap()) {
                        ++gaps;
                        if (!reached[j]) {
                            reached[j] = 1;
                            ++unique;
                            common += control[j];
                        }
                    }
                }
                break;
            }
        }
        if (tag == "minimum") {
            control = reached;
            common = unique;
        }
        U baseline = std::count(control.begin(), control.end(), 1);
        std::cout << w << ',' << tag << ',' << edges.size() << ',' << linked << ',' << exact
                  << ',' << gaps << ',' << unique << ',' << common << ',' << unique-common
                  << ',' << baseline-common << '\n';
    };
    audit("minimum", small);
    audit("minimum16", minimum(x, period, base, 16));
    for (int i = 4; i < argc; ++i) {
        std::string tag = argv[i];
        audit(tag, read<Edge>(dir + "edges_" + tag + ".bin"));
    }
}

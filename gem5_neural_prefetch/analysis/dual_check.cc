// One record is two rows of 16 signed bytes followed by the active lane count.
// Emit both rows of int32 logits, including zeros for an unused sibling.
#include "dual_head.hh"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    dual::Head model;
    model.load(argv[1]);

    std::array<uint8_t, 33> buf;
    std::array<route::Vector, 4> edges{};
    while (std::cin.read(reinterpret_cast<char *>(buf.data()), buf.size())) {
        std::memcpy(edges[0].data(), buf.data(), 16);
        std::memcpy(edges[1].data(), buf.data() + 16, 16);
        const auto scores = model.score(edges, buf.back());
        for (const auto &row : scores) {
            for (unsigned i = 0; i < model.n; ++i) {
                const auto bits = static_cast<uint32_t>(row[i]);
                for (unsigned j = 0; j < 4; ++j)
                    std::cout.put(static_cast<char>(bits >> (8 * j)));
            }
        }
    }
    return std::cin.eof() && !std::cin.gcount() && std::cout ? 0 : 2;
}

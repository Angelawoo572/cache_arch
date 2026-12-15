// Compare every logit and choice on logged snapshots and interleaved event streams.
#include "distance_layers.hh"
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) throw std::runtime_error("usage: test_distance_encoders model");
    std::ifstream model(argv[1]);
    enc::Eval e;
    e.load(model);
    std::vector<int8_t> x(e.fields);
    std::vector<int16_t> row(e.bins + 2);
    char mode;
    while (std::cin.get(mode)) {
        unsigned index = uint8_t(std::cin.get());
        if (mode == 's') {
            if (e.temporal) {
                for (unsigned i = 0; i < e.fields * e.Steps; ++i) {
                    e.history[i] = e.q5(int8_t(std::cin.get()));
                }
            } else std::cin.ignore(e.fields * e.Steps);
        }
        if (!std::cin.read(reinterpret_cast<char *>(x.data()), e.fields))
            throw std::runtime_error("short encoder fixture");
        row.back() = e.choose(x.data(), index, mode == 'r');
        std::copy(e.scores.begin(), e.scores.end(), row.begin());
        std::cout.write(reinterpret_cast<char *>(row.data()), 2 * row.size());
    }
}

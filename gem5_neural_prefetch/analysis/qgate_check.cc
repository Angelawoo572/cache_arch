// Compare every lead logit and final choice with the Python integer export.
#include "qgate.hh"
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    std::ifstream in(argv[1]);
    qgate::Model model;
    model.load(in);
    unsigned macs, latency, cases;
    if (!(std::cin >> macs >> latency >> cases) ||
        macs != model.macs() || latency != model.latency()) return 3;
    for (unsigned i = 0; i < cases; ++i) {
        qgate::Input x{};
        qgate::Scores wanted{};
        int choice;
        for (auto &v : x) {
            int a;
            if (!(std::cin >> a)) return 4;
            v = a;
        }
        for (auto &v : wanted)
            if (!(std::cin >> v)) return 5;
        if (!(std::cin >> choice)) return 6;
        if (model.scores(x) != wanted || model.choose(x) != choice) {
            std::cerr << "Gate A mismatch at row " << i << "\n";
            return 1;
        }
    }
}

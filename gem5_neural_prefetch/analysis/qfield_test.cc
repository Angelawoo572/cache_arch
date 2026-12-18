// Stream length-prefixed feature matrices from qfield.py. Emit signed
// integer logits including padding and report the per-length cost ledger.
#include "qfield.hh"
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    std::ifstream in(argv[1]);
    qfield::Model model;
    model.load(in);
    for (unsigned n=1; n<=4; ++n)
        std::cerr << model.macs(n) << " " << model.latency(n) << "\n";
    qfield::Tokens tokens{};
    static_assert(sizeof(tokens)==56);
    char count;
    while (std::cin.get(count)) {
        if (count<1 || count>4) return 2;
        if (!std::cin.read(reinterpret_cast<char*>(&tokens), sizeof(tokens))) return 3;
        auto logits = model.score(tokens,count);
        static_assert(sizeof(logits)==16);
        std::cout.write(reinterpret_cast<const char*>(&logits), sizeof(logits));
    }
    return std::cin.eof() && std::cout ? 0 : 4;
}

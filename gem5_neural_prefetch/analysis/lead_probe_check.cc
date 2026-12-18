// Verify all eight integer logits, the chosen distance and cost against Python.
#include "qgate.hh"
#include <iostream>

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    std::ifstream in(argv[1]);
    qgate::Model gate;
    gate.extended = true;
    gate.load(in);
    unsigned macs, latency, samples;
    if(!(std::cin >> macs >> latency >> samples) ||
       macs != gate.macs() || latency != gate.latency()) return 3;
    for(unsigned i=0; i<samples; ++i) {
        qgate::Input x{};
        for(auto& f : x) {
            int v;
            if(!(std::cin >> v)) return 4;
            f = v;
        }
        for(auto y : gate.wideScores(x)) {
            int expected;
            if(!(std::cin >> expected) || expected!=y) return 5;
        }
        int choice;
        if(!(std::cin >> choice) || choice!=gate.choose(x)) return 6;
    }
}

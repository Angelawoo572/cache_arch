// Read synthetic feature vectors and return ranked offsets for Python parity.
#include "bitmap_a.hh"
#include <cassert>
#include <iostream>

int main() {
    using namespace bitmap;
    Head head;
    head.bank = {8, 4, 4, 16, 4, 32, 1024};
    head.degree = 4;
    head.kernel = 1;
    head.taps[0] = 1;
    head.cut = 127;
    int8_t x[dist::MaxInputs]{127, 127, 127, 127, 127};
    dist::Recent recent;
    auto p = head.predict(x, 100, recent);
    assert(p.n == 4 && p.delta[0] == 1 && p.delta[3] == 13);
    for (int d = 1; d <= 4; ++d) recent.push(100 + d);
    p = head.predict(x, 100, recent);
    assert(p.n == 3 && p.delta[0] == 5);
    head.degree = 1;
    assert(!head.predict(x, 100, recent).n);
    assert(!head.predict(x, (uint64_t(1) << 41) - 1, recent).n);
    head.cut = 128;
    assert(!head.predict(x, 120, recent).n);
    head.context[0] = 1;
    x[head.bank.bins] = 1;
    assert(head.predict(x, 120, recent).delta[0] == 1);

    std::string path;
    unsigned n;
    while (std::cin >> path >> n) {
        Head model;
        model.load(path);
        for (unsigned i = 0; i < n; ++i) {
            for (unsigned j = 0; j < model.bank.bins + 3; ++j) {
                int feature;
                std::cin >> feature;
                x[j] = int8_t(feature);
            }
            auto result = model.predict(x, 100, {});
            for (int delta : result.delta) std::cout << delta << ' ';
            std::cout << '\n';
        }
    }
}

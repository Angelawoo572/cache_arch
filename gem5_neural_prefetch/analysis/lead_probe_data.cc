// Capture candidate contexts and later hops from the training traces.
// The stream detector sees a committed reference load sequence in order.
#include "qdiscover.hh"
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace qwalk;
using Record = std::array<U, 10>;

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    std::ofstream out(argv[2]);
    if(!in || !out || in.tellg() <= 0) throw std::runtime_error("missing file");
    std::vector<Record> loads(size_t(in.tellg()) / sizeof(Record));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(loads.data()), loads.size()*sizeof(Record))) return 3;
    History detector;
    U split = loads[loads.size()*3/4][4];
    for (const auto& r: loads) {
        detector.observe(r[4],r[0],r[1],r[9],8,r[6],[&](const History& v) {
            out << "key " << v.at << ' ' << r[6] << ' ' << r[1] << ' ' << r[0] << ' '
                << v.stride << ' ' << v.ready() << ' ' << (v.at >= split);
            const auto context = v.gate();
            for (unsigned i=0; i+1<context.size(); ++i) out << ' ' << int(context[i]);
            out << '\n';
        },[&](const History&, Byte) {
            out << "hop " << r[5] << ' ' << r[6] << ' ' << r[7] << '\n';
        });
    }
}

// Replay measured arrivals against the first issue of each retired load.
// Demand hits consume one prefetch. Time gaps and physical lines stay intact.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {
using Word = uint64_t;
using Byte = uint8_t;
constexpr Word Tag = 63;  // Sources occupy the low six bits of a 64-byte line.

struct Input { Word tick, pa, group; };
struct Fill { Word tick, tagged; };
struct Demand { Word tick, pa, ordinal; };
struct Result { Byte isolated = 0, intact = 0; };
static_assert(sizeof(Input) == 24 && sizeof(Fill) == 16 && sizeof(Result) == 2);

template<class Row>
std::vector<Row> read(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    const std::streamoff bytes = f.tellg();
    if (bytes % sizeof(Row)) throw std::runtime_error("incomplete input row");
    std::vector<Row> rows(bytes / sizeof(Row));
    f.seekg(0);
    if (bytes) f.read(reinterpret_cast<char *>(rows.data()), bytes);
    return rows;
}

// Exact membership for an isolated slice. Each bitmap covers 64 lines.
// A physical line can belong to multiple independent slices.
struct Lines {
    std::unordered_map<Word, Word> pages;
    void add(Word pa) { pages[pa >> 12] |= Word(1) << ((pa >> 6) & Tag); }
    bool contains(Word pa) const {
        auto i = pages.find(pa >> 12);
        return i != pages.end() && ((i->second >> ((pa >> 6) & Tag)) & 1);
    }
};

struct Cache {
    const size_t sets, ways;
    std::vector<Word> data;
    std::vector<size_t> count;
    Word arrivals = 0, consumed = 0, evicted = 0, refreshed = 0;

    Cache(size_t n, size_t w) : sets(n), ways(w), data(n * w), count(n) {}

    // A new fill goes to MRU. Repeated arrivals replace the old source.
    void insert(Word tagged) {
        ++arrivals;
        const Word pa = tagged & ~Tag;
        const size_t set = (pa >> 6) % sets;
        auto *row = data.data() + set * ways;
        auto &n = count[set];
        size_t i = 0;
        while (i < n && (row[i] & ~Tag) != pa) ++i;
        if (i < n) {
            ++refreshed;
        } else if (n == ways) {
            ++evicted;
            --i;
        } else {
            ++n;
        }
        if (i) std::move_backward(row, row + i, row + i + 1);
        row[0] = tagged;
    }

    Byte take(Word pa) {
        const size_t set = (pa >> 6) % sets;
        auto *row = data.data() + set * ways;
        auto &n = count[set];
        for (size_t i = 0; i < n; ++i) {
            if ((row[i] & ~Tag) != pa) continue;
            const Byte source = row[i] & Tag;
            std::move(row + i + 1, row + n, row + i);
            --n;
            ++consumed;
            return source;
        }
        return 0;
    }

    void report(const std::string &name, size_t demands) const {
        Word resident = 0;
        for (auto n : count) resident += n;
        if (consumed + evicted + refreshed + resident != arrivals)
            throw std::logic_error("inconsistent fill accounting");
        std::cout << name << ',' << demands << ',' << arrivals << ',' << consumed << ','
                  << evicted << ',' << refreshed << ',' << resident << '\n';
    }
};

void replay(const std::string &name, size_t sets, size_t ways,
            const std::vector<Demand> &trace, const std::vector<Fill> &fills,
            const Lines *filter, std::vector<Result> &out) {
    Cache cache(sets, ways);
    auto f = fills.begin();
    auto admit = [&]() {
        if (!filter || filter->contains(f->tagged & ~Tag)) cache.insert(f->tagged);
        ++f;
    };
    for (const auto &d : trace) {
        // All loads at this tick see the cache before this tick's fills.
        while (f != fills.end() && f->tick < d.tick) admit();
        auto &r = out[d.ordinal];
        (filter ? r.isolated : r.intact) = cache.take(d.pa);
    }
    // Count the unused tail without giving any earlier demand a hit.
    while (f != fills.end()) admit();
    cache.report(name, trace.size());
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 7)
        throw std::runtime_error("demand.bin fills.bin groups sets ways output.bin");
    const size_t groups = std::stoull(argv[3]), sets = std::stoull(argv[4]),
                 ways = std::stoull(argv[5]);
    if (!groups || !sets || !ways) throw std::runtime_error("empty geometry");

    std::vector<Demand> trace;
    std::vector<Word> labels;
    std::vector<size_t> sizes(groups);
    {
        const auto input = read<Input>(argv[1]);
        labels.resize(input.size());
        trace.reserve(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            const auto &r = input[i];
            if (!r.tick) continue;
            if ((r.pa & Tag) || r.group >= groups)
                throw std::runtime_error("invalid demand");
            trace.push_back({r.tick, r.pa, i});
            labels[i] = r.group;
            ++sizes[r.group];
        }
    }
    std::sort(trace.begin(), trace.end(), [](const Demand &a, const Demand &b) {
        return std::tie(a.tick, a.ordinal) < std::tie(b.tick, b.ordinal);
    });
    const auto fills = read<Fill>(argv[2]);
    Word last = 0;
    for (const auto &f : fills) {
        const Word source = f.tagged & Tag;
        if (f.tick < last || !source || source > 6)
            throw std::runtime_error("invalid fill order or source");
        last = f.tick;
    }

    std::vector<Result> out(labels.size());
    std::cout << "group,demands,arrivals,consumed,evicted,refreshed,resident\n";
    for (size_t g = 0; g < groups; ++g) {
        std::vector<Demand> slice;
        slice.reserve(sizes[g]);
        Lines lines;
        for (const auto &d : trace) {
            if (labels[d.ordinal] != g) continue;
            slice.push_back(d);
            lines.add(d.pa);
        }
        replay(std::to_string(g), sets, ways, slice, fills, &lines, out);
    }
    replay("intact", sets, ways, trace, fills, nullptr, out);
    std::ofstream f(argv[6], std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    if (!out.empty()) f.write(reinterpret_cast<const char *>(out.data()), out.size() * sizeof(Result));
    f.close();
}

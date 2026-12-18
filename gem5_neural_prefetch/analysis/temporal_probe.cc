// Probe the same bounded history as gem5, with offline labels kept separate.
// Usage: probe trace.bin examples.bin slots rate horizon
#include "path_memory.hh"
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>

namespace {
using successor::U;
struct Load {
    U pc, va, callback, miss, commit, issue, service, residual, stall, value;
};
static_assert(sizeof(Load) == 10 * sizeof(U));
using Issue = std::array<U, 3>; // line, cycle, retirement index
using Row = std::array<U, 7 + successor::D>;

// The label belongs to the *first* future demand on this line. A nearer
// non-residual must not be skipped in order to reward a later residual.
void label(Row &row, U line, U horizon, const std::vector<Issue> &issues,
           const std::vector<Load> &loads) {
    const auto now = row[1];
    const Issue key{line, now, UINT64_MAX};
    const auto next = std::upper_bound(issues.begin(), issues.end(), key);
    if (next == issues.end() || (*next)[0] != line || (*next)[1] - now > horizon)
        return;
    const U id = (*next)[2];
    const auto &dst = loads[id];
    row[2] = id + 1;
    row[3] = dst.issue - now;
    row[4] = dst.service;
    row[5] = dst.residual;
    row[6] = dst.stall;
}
// A capacity diagnostic. Store every observed transition, with identical
// lookahead and publication delay, but ideal ports and conflict-free storage.
struct Ideal {
    using Key = std::pair<U,U>;
    struct KeyHash {
        size_t operator()(const Key &k) const { return successor::hash(k.first,k.second); }
    };
    using Lines = std::array<U,successor::Ways>;
    struct Update { U at; Key key; Lines lines; };
    std::deque<Load> path;
    std::deque<Update> pending;
    std::unordered_map<Key,Lines,KeyHash> table;
    U rate;
    explicit Ideal(U r):rate(r) {}
    void retire(const Load &r) {
        if (!path.empty() && (r.va >> 6) == (path.back().va >> 6)) return;
        path.push_back(r);
        if (path.size() <= successor::Lags[successor::Ways-1]) return;
        auto &s=path.front();
        if (!(successor::hash(s.pc,s.va)&(rate-1))) {
            Update w{r.commit+3,{s.pc,s.va},{}};
            for (unsigned i=0;i<successor::Ways;++i)
                w.lines[i] = path[successor::Lags[i]].va >> 6;
            pending.push_back(w);
        }
        path.pop_front();
    }
    bool read(const Load &r, successor::Proposal &q) {
        while (!pending.empty() && pending.front().at < r.callback) {
            const auto &w=pending.front();
            table[w.key]=w.lines;
            pending.pop_front();
        }
        auto it=table.find({r.pc,r.va});
        if (it==table.end()) return false;
        q.lines=it->second;
        return true;
    }
};

void verify(const char *model,const char *data,const char *scores) {
    successor::Model m;
    m.load(model);
    std::ifstream f(data,std::ios::binary);
    std::ofstream out(scores,std::ios::binary);
    Row row;
    while (f.read(reinterpret_cast<char *>(row.data()),sizeof(row))) {
        successor::Input input;
        std::copy(row.begin()+7,row.end(),input.begin());
        int32_t result[2]={m.gate.score(input),m.rank.score(input)};
        out.write(reinterpret_cast<char *>(result),sizeof(result));
    }
    if (!f.eof() || !out) throw std::runtime_error("Failed integer verification");
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 5 && std::string(argv[1]) == "verify") {
        verify(argv[2],argv[3],argv[4]);
        return 0;
    }
    if (argc != 6 && argc != 10) throw std::runtime_error("probe trace.bin examples.bin slots rate horizon");
    successor::History history;
    auto slots=std::stoul(argv[3]), rate=std::stoul(argv[4]);
    Ideal ideal(rate);
    pathmem::Memory paths;
    unsigned length=successor::Ways;
    if(argc==10){
        pathmem::Config cfg;
        std::istringstream stream(std::string(argv[3])+" "+argv[6]+" "+argv[7]+" "+
                                  argv[8]+" "+argv[4]+" "+argv[9]);
        cfg.read(stream);
        paths.setup(cfg);
        if(const char *image=std::getenv("RETAIN_IMAGE")){
            std::ifstream policy(image);
            paths.loadRetention(policy);
        }
        length=cfg.length;
    }else if (slots) history.setup(slots, rate);
    const U horizon = std::stoull(argv[5]);
    std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
    const std::streamoff bytes = input.tellg();
    if (bytes <= 0 || bytes % sizeof(Load)) throw std::runtime_error("Invalid trace");
    std::vector<Load> loads(bytes / sizeof(Load));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(loads.data()), bytes))
        throw std::runtime_error("Short trace");
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);

    std::vector<Issue> issues;
    std::vector<U> misses;
    for (U i = 0; i < loads.size(); ++i) {
        const auto &r = loads[i];
        if (i && r.commit < loads[i - 1].commit)
            throw std::runtime_error("Trace is out of retirement order");
        if (r.issue) issues.push_back({r.va >> 6, r.issue, i});
        if (r.callback && r.miss) misses.push_back(i);
    }
    std::sort(issues.begin(), issues.end());
    std::stable_sort(misses.begin(), misses.end(), [&](U a, U b) {
        return loads[a].callback < loads[b].callback;
    });

    U retired = 0, hits = 0, masked = 0;
    auto retire = [&]() {
        const auto &r = loads[retired++];
        if(paths.active()) paths.retire(r.commit,r.pc,r.va,r.value,r.service);
        else if (slots) history.retire(r.commit, r.pc, r.va, r.service);
        else ideal.retire(r);
    };
    for (U id : misses) {
        const auto &src = loads[id];
        while (retired < loads.size() && loads[retired].commit < src.callback)
            retire();
        pathmem::Snapshot proposal;
        bool hit;
        if(paths.active())hit=paths.read(src.callback,src.pc,src.va,proposal);
        else{
            successor::Proposal old;
            hit=slots?history.read(src.callback,src.pc,src.va,old):ideal.read(src,old);
            proposal.n=successor::Ways;
            std::copy(old.lines.begin(),old.lines.end(),proposal.lines.begin());
            std::copy(old.features.begin(),old.features.end(),proposal.features.begin());
        }
        if (!hit) continue;
        ++hits;
        const auto &lines = proposal.lines;
        for (unsigned k = 0; k < length; ++k) {
            // Preserve the query prefix even if the first key is masked.
            Row row{id + 1, src.callback};
            const auto &x = proposal.features[k];
            std::copy(x.begin(), x.end(), row.begin() + 7);
            const auto end = lines.begin() + k;
            if (k>=proposal.n || lines[k] == (src.va >> 6) || std::find(lines.begin(), end, lines[k]) != end) {
                row[2] = UINT64_MAX;
                ++masked;
            } else {
                label(row, lines[k], horizon, issues, loads);
            }
            out.write(reinterpret_cast<const char *>(row.data()), sizeof(row));
        }
    }
    while (retired < loads.size()) retire();
    out.close();
    std::cout << "{\"loads\":" << loads.size() << ",\"misses\":" << misses.size()
              << ",\"hits\":" << hits << ",\"masked\":" << masked
              << ",\"collisions\":" <<(history.collisions+paths.collisions)
              << ",\"updates\":"<<paths.updates<<",\"retained\":"<<paths.retained
              << ",\"overflow\":"<<paths.overflow
              << ",\"drops\":" << (history.drops+paths.drops) << "}\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}

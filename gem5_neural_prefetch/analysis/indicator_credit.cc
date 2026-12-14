// Offline labels for repeated opportunities. Only the final credit rows
// leave this stage. No occurrence counts enter the indicator's features.
#define M12_LABEL_TEST
#include "indicator_labels.cc"
#include <cmath>
#include <iomanip>

struct Contribution {
    I anchor, target;
    bool fixed, observed;
};
struct Counts { I fixed=0, observed=0; };
struct Credit { float fixed=0, observed=0; };
static_assert(sizeof(Credit)==8 && std::numeric_limits<float>::is_iec559);

int main(int argc,char **argv) {
    if (argc!=5) throw std::runtime_error("M11_window M12_window period M11_options");
    std::string src=std::string(argv[1])+"/", dest=std::string(argv[2])+"/";
    U period=std::stoull(argv[3]);
    Profile cfg{};
    std::ifstream options(argv[4]);
    while (cfg.next(options) && cfg.name!="compact_unlimited") {}
    if (cfg.name!="compact_unlimited" || cfg.service!=128 || cfg.routes!=41)
        throw std::runtime_error("M11 compact action space required");
    labels::Rules rules(cfg,period);
    auto loads=read<Load>(src+"load.bin");
    auto anchors=read<Header>(dest+"anchors.bin");
    auto base=read<labels::Row>(dest+"labels.bin");
    assert(anchors.size()==base.size() && anchors.size()<=UINT32_MAX);
    std::vector<Counts> counts(loads.size());
    std::vector<Contribution> pairs;
    std::ifstream in(src+"events.bin",std::ios::binary);
    in.exceptions(std::ios::badbit|std::ios::failbit);
    Header e;
    std::vector<Match> batch;
    I i=0;
    while (in.peek()!=std::char_traits<char>::eof()) {
        in.read(reinterpret_cast<char*>(&e),sizeof e);
        batch.resize(e.size);
        in.read(reinterpret_cast<char*>(batch.data()),sizeof(Match)*e.size);
        while (i<anchors.size() &&
               (anchors[i].tap!=e.tap || anchors[i].ordinal!=e.ordinal)) ++i;
        assert(i<anchors.size() && anchors[i].tick==e.tick && anchors[i].commits==e.commits);
        for (auto &m:batch) {
            if ((e.tap==Commit && m.kind!=Direct) ||
                (e.tap==Producer && m.kind!=Scalar) ||
                (e.tap==Fill && m.kind!=Typed)) continue;
            I id=m.target>=loads.size()?m.target-loads.size():m.target;
            const auto &x=loads.at(id);
            auto f=times(rules.fixed,e,m,x,period);
            auto o=times(rules.observed,e,m,x,period);
            if (f.ready>f.last && o.ready>o.last) continue;
            // Fragments for this dynamic demand occur together. Credit a
            // trigger once per timing policy, even when it can help both.
            if (pairs.empty() || pairs.back().anchor!=i || pairs.back().target!=id)
                pairs.push_back({i,id,false,false});
            auto &p=pairs.back();
            if (!p.fixed && f.ready<=f.last) {
                ++counts[id].fixed;
                p.fixed=true;
            }
            if (!p.observed && o.ready<=o.last) {
                ++counts[id].observed;
                p.observed=true;
            }
        }
        ++i;
    }
    U uniqueF=0,uniqueO=0,totalF=0,totalO=0,sharedF=0,sharedO=0;
    for (const auto &n:counts) {
        uniqueF+=n.fixed>0; uniqueO+=n.observed>0;
        totalF+=n.fixed; totalO+=n.observed;
        sharedF+=n.fixed>1; sharedO+=n.observed>1;
    }
    double sumF=0,sumO=0;
    const auto sample=read<I>(dest+"sample.bin");
    std::vector<Credit> result;
    result.reserve(sample.size());
    auto p=pairs.begin();
    for (I j=0;j<anchors.size();++j) {
        double fixed=0,observed=0;
        Counts n;
        while (p!=pairs.end() && p->anchor==j) {
            auto &freq=counts[p->target];
            if (p->fixed) { fixed+=1.0/freq.fixed; ++n.fixed; }
            if (p->observed) { observed+=1.0/freq.observed; ++n.observed; }
            ++p;
        }
        assert(n.fixed==base[j].timely128 && n.observed==base[j].timelyObs);
        Credit y{float(fixed),float(observed)};
        sumF+=y.fixed; sumO+=y.observed;
        if (result.size()<sample.size() && sample[result.size()]==j)
            result.push_back(y);
    }
    assert(result.size()==sample.size());
    std::ofstream out(dest+"sample_credit.part",std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(Credit));
    out.close();
    assert(p==pairs.end() && std::llround(sumF)==(long long)uniqueF &&
           std::llround(sumO)==(long long)uniqueO);
    std::cout<<std::setprecision(16)<<anchors.size()<<','<<totalF<<','<<totalO
             <<','<<sharedF<<','<<sharedO<<','<<uniqueF<<','<<uniqueO
             <<','<<sumF<<','<<sumO<<'\n';
}

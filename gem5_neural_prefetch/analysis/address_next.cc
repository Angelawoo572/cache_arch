// Offline baselines for the first later issue and first later Fast gap.
// A valid target has the same PC and falls inside the prediction horizon.
#include "trigger_common.hh"
#include <unordered_map>
using namespace study;
using Schedule=std::vector<std::pair<U,I>>;
struct Targets { int16_t access, gap; };
static_assert(sizeof(Targets)==4);
int main(int argc,char**argv) {
    if(argc!=6) throw std::runtime_error("load anchors gate horizon_ticks output");
    auto l=read<Load>(argv[1]);
    auto h=read<Header>(argv[2]);
    auto gate=read<Byte>(argv[3]);
    U span=std::stoull(argv[4]);
    std::unordered_map<U,Schedule> all, gaps;
    for(I i=0;i<l.size();++i) {
        if (!l[i].issue) continue;
        all[l[i].pc].emplace_back(l[i].issue,i);
        if(l[i].gap()) gaps[l[i].pc].emplace_back(l[i].issue,i);
    }
    for(auto *set:{&all,&gaps}) for(auto &kv:*set) std::sort(kv.second.begin(),kv.second.end());
    std::ofstream out(argv[5],std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    for(size_t i=0;i<h.size();++i) {
        if(h[i].tap!=Commit || gate.at(i)!=7) continue;
        auto &x=l.at(h[i].ordinal);
        if(x.commit!=h[i].tick) throw std::runtime_error("misaligned anchor");
        auto delta=[&](const Schedule &list)->int16_t {
            auto it=std::upper_bound(list.begin(),list.end(),std::make_pair(x.commit,UINT32_MAX));
            if(it==list.end() || it->first>x.commit+span) return 0;
            int64_t diff=int64_t(l[it->second].va>>6)-int64_t(x.va>>6);
            return std::abs(diff)<=64 ? diff:0;
        };
        Targets row{delta(all[x.pc]),delta(gaps[x.pc])};
        out.write(reinterpret_cast<char*>(&row),sizeof row);
    }
    out.close();
}

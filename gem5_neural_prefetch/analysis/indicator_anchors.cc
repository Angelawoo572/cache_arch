// Keep every observation, including those with no M11 action. This pass
// does not open the offline graph, later target masks, or other executions.
#define M11_TEST
#include "trigger_events.cc"
#include <map>
namespace {
struct Signal {
    U pc, address, consumer, value;
    I service;
    Byte outcome, width, relations, form;
};
static_assert(sizeof(Signal)==40);
struct Future {I lead,service;};
}
int main(int argc,char** argv) {
    if(argc!=6) throw std::runtime_error("source dest period enable_tick horizon");
    std::string src=std::string(argv[1])+"/", dst=std::string(argv[2])+"/";
    U period=std::stoull(argv[3]), begin=std::stoull(argv[4]), span=period*std::stoull(argv[5]);
    auto l=read<Load>(src+"load.bin");
    auto f=read<Line>(src+"fill.bin");
    Front front(period,l);
    std::vector<std::pair<U,I>> returns;
    for (I i=0;i<l.size();++i) {
        U t=l[i].issue+l[i].service;
        if (l[i].whole() && l[i].service && t>=begin) returns.emplace_back(t,i);
    }
    std::sort(returns.begin(),returns.end());
    std::ofstream meta(dst+"anchors.bin",std::ios::binary), signal(dst+"signals.bin",std::ios::binary);
    std::array<I,3> events{};
    I c=0,p=0,h=0;
    while(c<l.size() || p<returns.size() || h<f.size()) {
        U ct=c<l.size()?l[c].commit:Never, pt=p<returns.size()?returns[p].first:Never;
        U ft=h<f.size()?f[h].tick:Never, now=std::min({ct,pt,ft});
        unsigned tap=now==ft?Fill:(now==pt?Producer:Commit);
        I id=tap==Fill?h++:(tap==Producer?returns[p++].second:c++);
        const Load *x=tap==Fill?nullptr:&l[id];
        front.publish(now);
        if(tap==Commit) front.retire(id);
        Signal s{};
        if(x) {
            s.pc=x->pc; s.address=x->va; s.value=x->bytes?x->value:0;
            s.width=x->bytes; s.service=ceilDiv(x->service,period);
            if(tap==Commit) {s.consumer=x->pc; s.outcome=x->flags&15;}
        } else s.address=f[id].pa;
        for(const auto &r:front.active) {
            const auto &a=front.slot(r.producer);
            if(tap==Commit && x->pc!=r.consumer) continue;
            if(tap==Producer && (x->pc!=r.producer || x->bytes!=r.bytes)) continue;
            if(tap==Fill && (a.pc!=r.producer || a.bytes!=r.bytes || a.pa==Never ||
                              (a.pa>>12)!=(f[id].pa>>12))) continue;
            if(!s.relations) {
                s.form=Byte(r.shift+8);
                s.consumer=r.consumer;
                if(tap==Fill) {
                    s.pc=r.producer; s.width=r.bytes;
                    s.value=field(f[id],0,r.bytes);
                }
            }
            ++s.relations;
        }
        if(tap==Producer && !s.relations) continue;
        I stream=s.consumer?I(s.consumer)|0x80000000u:0;
        assert((stream==0)==(tap==Fill&&!s.relations));
        Header record{now,events[tap]++,c,stream,tap};
        meta.write(reinterpret_cast<char*>(&record),sizeof record);
        signal.write(reinterpret_cast<char*>(&s),sizeof s);
    }
    signal.close();meta.close();
    if(!meta || !signal) throw std::runtime_error(dst);
    // Separate label pass. The earliest future issue on the selected consumer
    // is a risk target even if it is outside the address vocabulary.
    std::unordered_map<U,std::vector<std::pair<U,I>>> byPC;
    for(I i=0;i<l.size();++i)
        if(l[i].gap() && l[i].issue) byPC[l[i].pc].emplace_back(l[i].issue,i);
    for(auto &kv:byPC) std::sort(kv.second.begin(),kv.second.end());
    std::ifstream m(dst+"anchors.bin",std::ios::binary), sig(dst+"signals.bin",std::ios::binary);
    std::ofstream future(dst+"risk.bin",std::ios::binary);
    Header row;Signal visible;
    while(m.read(reinterpret_cast<char*>(&row),sizeof row)) {
        sig.read(reinterpret_cast<char*>(&visible),sizeof visible);
        Future label{};
        auto it=byPC.find(visible.consumer);
        if(it!=byPC.end()) {
            const auto &v=it->second;
            auto k=std::upper_bound(v.begin(),v.end(),std::make_pair(row.tick,UINT32_MAX));
            if(k!=v.end() && k->first-row.tick<=span) {
                label.lead=ceilDiv(k->first-row.tick,period);
                label.service=ceilDiv(l[k->second].service,period);
            }
        }
        future.write(reinterpret_cast<char*>(&label),sizeof label);
    }
    if(!future || !sig) throw std::runtime_error("label streams");
    std::cout<<dst<<" "<<events[0]<<" "<<events[1]<<" "<<events[2]<<"\n";
}

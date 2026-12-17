// Replay discovery alone. Later root words are read ONLY in Audit::score,
// never by the causal predictor. Timing uses two logged service observations.
#include "typed_b.hh"
#include "trigger_common.hh"
#include <unordered_map>
namespace {
using namespace typed_b;
using study::Load;
using study::ceilDiv;
constexpr unsigned Levels=8;
struct Counts {
    U plans=0,roots=0,lines=0,gaps=0,timely=0,exact=0;
    void emit() const {
        std::cout<<','<<plans<<','<<roots<<','<<lines<<','<<gaps<<','<<timely<<','<<exact;
    }
};
struct Audit {
    const std::vector<Load> &x;
    U period,delay;
    using Jumps=std::array<I,Levels>;
    std::vector<Jumps> next;
    std::vector<I> seen;
    Counts stats[Transforms][Levels]{};
    Audit(const std::vector<Load>&v,U t,U d):x(v),period(t),delay(d),next(v.size()+1),seen(v.size()){
        // Binary lifting yields the 1st, 2nd, 4th ... following instance.
        std::unordered_map<U,I> idx;
        I end=x.size();
        next[end].fill(end);
        for(I i=end;i-->0;){
            auto &last=idx[x[i].pc];
            next[i][0]=last?last:end;
            last=i;
            for(I k=1;k<Levels;k++)next[i][k]=next[next[i][k-1]][k-1];
        }
    }
    void clear(){
        for(auto &a:stats)for(auto &r:a)r={};
        std::fill(seen.begin(),seen.end(),0);
    }
    void score(I i,const Edge &e,bool grid){
        auto &load=x[i];
        U end=load.commit+period*Horizon;
        for(I k=0;k<Levels;k++){
            if(!grid && e.distance!=(1u<<k))continue;
            auto &v=stats[e.form()][k];
            ++v.plans;
            I j=next[i][k];
            if(j==x.size()||x[j].commit>end)continue;
            auto &r=x[j];
            if(r.bytes!=e.width||!r.whole()||r.va!=load.va+(U(e.stride)<<k))continue;
            ++v.roots;
            U dest=e.apply(r.value);
            for(I a=j+1;a<=j+History && a<x.size() && x[a].commit<=end;++a){
                const auto &c=x[a];
                if(c.pc!=e.consumer||!c.whole()||c.va/64!=dest/64)continue;
                ++v.lines;
                if(!c.gap())continue;
                ++v.gaps;
                if(c.issue<load.commit+period*delay+r.service+c.service)continue;
                I mask=1u<<(e.form()*Levels+k);
                if(!(seen[a]&mask)){
                    ++v.timely;
                    v.exact+=c.va==dest;
                    seen[a]|=mask;
                }
                break;
            }
        }
    }
};

struct Budget {
    U mac=0;
    I freeAt=0;
    I operator()(I at,I cost,I rounds,I lag){
        if(freeAt>at+Pending)return UINT32_MAX;
        I begin=std::max(at,freeAt);
        freeAt=begin+rounds;
        mac+=cost;
        return begin+lag;
    }
};

void play(Audit &a,const std::string &w,const std::string &file,I support,int mode,U cut){
    Learner m;
    m.load(file);
    if(mode!=0 && mode!=2)throw std::runtime_error("invalid typed B transform set");
    m.pointersOnly=mode==2;
    if(support)m.required=support;
    a.clear();
    Budget chip;
    U start=cut>Horizon*a.period?cut-Horizon*a.period:0;
    auto &x=a.x;
    auto begin=std::lower_bound(x.begin(),x.end(),start,[](const Load &l,U t){return l.commit<t;});
    I count=0;
    for(I i=begin-x.begin();i<x.size();i++){
        auto &l=x[i];
        auto e=m.step(ceilDiv(l.commit,a.period),i,l.pc,l.va,l.whole()?l.bytes:0,
                      l.value,ceilDiv(l.service,a.period),l.flags,chip);
        if(l.commit<cut)continue;
        ++count;
        if(e.consumer)a.score(i,e,support!=0);
    }
    for(I form=0;form<Transforms;form++){
        for(I k=0;k<Levels;k++){
            if(!support && m.leads[form]!=(1u<<k))continue;
            std::cout<<w<<','<<file<<','<<mode<<','<<m.required<<','<<form<<','<<(1u<<k)
                     <<','<<count<<','<<chip.mac<<','<<m.queries<<','<<m.discards<<','<<m.full
                     <<','<<m.rejected<<','<<m.fast;
            a.stats[form][k].emit();
            std::cout<<'\n';
        }
    }
}
}
int main(int argc,char **argv){
    if(argc<8 || (argc-5)%3)return 1;
    std::string w=argv[1];
    U period=std::stoull(argv[2]),cut=std::stoull(argv[3]),delay=std::stoull(argv[4]);
    auto x=study::read<Load>("raw/m11/"+w+"/load.bin");
    Audit a(x,period,delay);
    for(int i=5;i<argc;i+=3)
        play(a,w,argv[i],std::stoul(argv[i+1]),std::stoi(argv[i+2]),cut);
}

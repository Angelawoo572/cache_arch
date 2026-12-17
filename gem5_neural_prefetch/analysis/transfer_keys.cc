// Rank the same causal offer with each frozen B and with minimum displacement.
// Future data is confined to scoring. Nothing learned from a match is published.
#include "typed_b.hh"

#include <iostream>
#include <map>
#include <vector>

namespace {
using namespace typed_b;

// From transfer_keys.py, one record per committed load, including invalid operands.
struct Load {
    U pc,va,value,tick;
    I service;
    uint8_t width,miss,pad[2];
};
static_assert(sizeof(Load)==40);
struct Evidence { I tried=0,exact=0,miss=0; };

// The delayed test from typed_b_sample.cc. A key can have many confirming
// repetitions but each offer gets at most one vote per selected key.
Evidence verify(const std::vector<Load> &loads,I index,U period,const Offer &offer){
    Evidence e;
    const auto &source=loads[index];
    for(I j=0;j<offer.n;j++){
        const auto &p=offer.keys[j];
        const I bit=1u<<j;
        for(I k=index+1;k+p.lag<=index+2*Ring && k+p.lag<loads.size();k++){
            const auto &root=loads[k],&child=loads[k+p.lag];
            if(child.tick-source.tick>Horizon*period)break;
            if(root.pc!=p.producer || root.width!=p.width || root.va==p.root)continue;
            U v=field(root.value,p.width);
            if(v==p.value)continue;
            e.tried|=bit;
            if(child.pc!=source.pc || child.width!=source.width ||
               p.base+offset(v,p.shift)!=child.va)continue;
            e.exact|=bit;
            if(child.miss){e.miss|=bit;break;}
        }
    }
    return e;
}

struct Score {
    U frames=0,anyTrial=0,positive=0,abstain=0,skipPositive=0,skipGeo=0;
    U changed=0,both=0,attentionOnly=0,geometryOnly=0;
    U paired=0,pairedA=0,pairedG=0;
    U split=0,answeredSplit=0,splitA=0,splitG=0;
    void add(I valid,I tried,I hit,int pick,int geo){
        ++frames;
        anyTrial+=tried!=0;
        positive+=hit!=0;
        // Every key had a future trial and exactly a proper subset matched.
        bool distinguishable=tried==valid && hit && hit!=valid;
        split+=distinguishable;
        I g=1u<<geo;
        if(pick<0){
            ++abstain;
            skipPositive+=hit!=0;
            skipGeo+=bool(hit & g);
            return;
        }
        I a=1u<<pick;
        bool x=hit & a, y=hit & g;
        changed+=a!=g;
        both+=x && y;
        attentionOnly+=x && !y;
        geometryOnly+=y && !x;
        if((tried & a) && (tried & g)){
            ++paired;
            pairedA+=x;
            pairedG+=y;
        }
        if(distinguishable){
            ++answeredSplit;
            splitA+=x;
            splitG+=y;
        }
    }
    void emit() const {
        for(auto n:{frames,anyTrial,positive,abstain,skipPositive,skipGeo,
                    changed,both,attentionOnly,geometryOnly,paired,pairedA,pairedG,
                    split,answeredSplit,splitA,splitG})std::cout<<','<<n;
        std::cout<<'\n';
    }
};

struct Site {
    U loads=0,misses=0,eligible=0,offers=0,multi=0,multiMiss=0,cross=0,crossMiss=0,keys=0;
    // First dimension separates multiple lags at one producer PC from
    // genuinely different PCs. The second separates byte and miss labels.
    using Stats=std::array<std::array<Score,2>,2>;
    std::vector<Stats> scores;
    explicit Site(size_t fits):scores(fits){}
    void emit(U pc) const {
        std::cout<<"site,"<<pc;
        for(auto n:{loads,misses,eligible,offers,multi,multiMiss,cross,crossMiss,keys})
            std::cout<<','<<n;
        std::cout<<'\n';
        for(size_t s=0;s<scores.size();s++)for(int d=0;d<2;d++)for(int l=0;l<2;l++){
            std::cout<<"choice,"<<pc<<','<<s<<','<<d<<','<<l;
            scores[s][d][l].emit();
        }
    }
};
} // namespace

int main(int argc,char **argv){
    if(argc<4)return 1;
    std::ios::sync_with_stdio(false);
    U period=std::stoull(argv[1]);
    std::vector<Load> loads(std::stoull(argv[2]));
    std::vector<Learner> models(argc-3);
    for(size_t s=0;s<models.size();s++){
        models[s].load(argv[3+s]);
        if(models[s].h!=models[0].h)throw std::runtime_error("different key histories");
    }
    if(!std::cin.read(reinterpret_cast<char*>(loads.data()),loads.size()*sizeof(Load)))
        throw std::runtime_error("short transfer stream");
    std::vector<int> picks(models.size());
    std::map<U,Site> sites;
    Stream history;
    for(I i=0;i<loads.size();i++){
        const auto &x=loads[i];
        auto &site=sites.try_emplace(x.pc,models.size()).first->second;
        ++site.loads;
        site.misses+=x.miss;
        if(loads.back().tick-x.tick<period*Horizon)continue;
        ++site.eligible;
        auto &c=history.find(x.pc,i);
        I at=(x.tick+period-1)/period;
        Offer f;
        history.generate(c,at,i,x.va,x.width,x.service,x.miss,models[0].h,false,f);
        history.retire(c,at,i,x.va,x.width,x.value,x.service);
        if(!f.n)continue;
        ++site.offers;
        site.keys+=f.n;
        if(f.n<2)continue;
        ++site.multi;
        site.multiMiss+=x.miss;
        bool distinct=false;
        for(I j=1;j<f.n;j++)distinct|=f.keys[j].producer!=f.keys[0].producer;
        site.cross+=distinct;
        site.crossMiss+=distinct && x.miss;
        const int geo=f.geometric();
        for(size_t s=0;s<models.size();s++){
            int margin;
            picks[s]=models[s].net.rank(f,margin);
        }
        const auto e=verify(loads,i,period,f);
        for(size_t s=0;s<models.size();s++){
            auto &scores=site.scores[s][distinct];
            scores[0].add((1u<<f.n)-1,e.tried,e.exact,picks[s],geo);
            scores[1].add((1u<<f.n)-1,e.tried,e.miss,picks[s],geo);
        }
    }
    for(const auto &[pc,site]:sites)site.emit(pc);
}

// Replay the same causal directory as gem5. Only after a lookup do we use
// the current search's measured path to construct supervision.
#include "compact_dir.hh"
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>
using namespace cmpwalk;
struct Pivot {
    U qid,depth,index,va,value,at,key,writer,pc,memory,wb,retired;
    U lo,hi,scale,support,field,prior,predicted,less,greater,flip,comparison,epoch;
};
struct Trace {
    U pc,va,line,seq,commit,issue,service,residual,waiting,value;
};
template<class Row> auto records(const char *file){
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    if(!f || size_t(f.tellg())%sizeof(Row))throw std::runtime_error(file);
    std::vector<Row> x(size_t(f.tellg())/sizeof(Row));
    f.seekg(0);
    if(!f.read(reinterpret_cast<char*>(x.data()),x.size()*sizeof(Row)))
        throw std::runtime_error("incomplete recording");
    return x;
}

int main(int argc,char **argv){
    if(argc!=5)return 2;
    auto events=records<Pivot>(argv[1]);
    auto trace=records<Trace>(argv[2]);
    std::vector<size_t> roots;
    for(size_t i=0;i<events.size();++i){
        auto &v=events[i];
        assert(v.va==trace.at(v.index).va);
        if(!v.depth)roots.push_back(i);
        assert(v.qid==roots.size());
    }
    auto n=roots.size();
    roots.push_back(events.size());
    std::ifstream plan(argv[3]);
    if(!plan)throw std::runtime_error("missing plan");
    bool examples=std::string(argv[4])=="examples";
    std::cout<<"split,bits,banks,precision,bytes,queries,hit,multi,disagree,candidates,deepest,oracle,latest,writes,drops\n";
    std::ofstream fs[3];
    const char *names[]={"train","valid","test"};
    if(examples)for(unsigned s=0;s<3;++s)fs[s].open(std::string(names[s])+".csv");
    unsigned b,k,p,serial=0;
    size_t cut[]={0,n*3/5,n*4/5,n};
    while(plan>>b>>k>>p){
        for(unsigned s=examples?0:1;s<(examples?3u:2u);++s){
            unsigned drops=0,writes=0,hits=0,multi=0,diff=0,total=0,deepest=0,oracle=0,latest=0;
            Directory dir;
            dir.setup(b,k,p);
            for(size_t q=cut[s];q<cut[s+1];++q){
                auto first=roots[q],end=roots[q+1];
                const auto &r=events[first];
                U key=r.key^r.flip;
                Offer o;
                if(q>cut[s] && r.support && r.epoch==events[roots[q-1]].epoch)
                    o=dir.lookup(r.at,key,r.epoch,r.memory,trace[r.index].service);
                else dir.clear(r.epoch);
                if(o.n){
                    ++hits;
                    multi+=(o.n>1);
                    total+=o.n;
                    unsigned utility[4]={};
                    for(unsigned j=0;j<o.n;++j){
                        auto i=first;
                        while(i<end && line(events[i].va)!=o.line[j])++i;
                        // A known path is the supervision source. No future
                        // address can become a feature or a stored pointer.
                        if(i==end)continue;
                        U arrival=r.at+4;
                        for(auto a=i;a<end && a<=i+16;++a){
                            auto &t=trace[events[a].index];
                            if(!t.service)break;
                            if(t.residual && arrival+t.service<=t.issue)++utility[j];
                            arrival+=t.service+5;
                        }
                    }
                    auto u=std::minmax_element(utility,utility+o.n);
                    diff+=*u.first!=*u.second;
                    deepest+=*std::max_element(o.depth.begin(),o.depth.begin()+o.n);
                    oracle+=*u.second;
                    latest+=utility[0];
                    if(examples && o.n>1){
                        fs[s]<<++serial<<","<<o.n;
                        for(auto v:utility)fs[s]<<","<<v;
                        for(auto &t:o.token)for(auto v:t)fs[s]<<","<<int(v);
                        fs[s]<<"\n";
                    }
                }
                for(auto a=first+1;a<end;++a){
                    auto &v=events[a];
                    if(v.support)writes+=dir.observe(v.at,key,v.epoch,{v.lo,v.hi},v.va,
                                                    v.depth,v.memory,drops);
                }
            }
            std::cout<<names[s]<<","<<b<<","<<k<<","<<p<<","
                <<8*((1u<<k)-1)*(1u<<b)<<","<<cut[s+1]-cut[s]<<","<<hits
                <<","<<multi<<","<<diff<<","<<total<<","<<deepest<<","<<oracle
                <<","<<latest<<","<<writes<<","<<drops<<"\n";
        }
    }
}

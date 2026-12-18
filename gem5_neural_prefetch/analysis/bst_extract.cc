// Join the hidden Fast labels only after the causal detector has emitted a node.
#include "bst_detect.hh"
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
using namespace cmpwalk;
int main(int argc,char **argv){
    if(argc!=5 && argc!=6)return 2;
    // Replay-only permutation of all word positions within the same line.
    const U swap=argc==6 ? std::stoul(argv[5]) : 0;
    if(swap>=64 || swap%8)return 2;
    std::ifstream ops(argv[1],std::ios::binary), trace(argv[2],std::ios::binary);
    std::ofstream out(argv[3],std::ios::binary);
    U period=std::stoul(argv[4]), rows=0, starts=0, edges=0;
    std::array<U,28> r;
    std::array<U,10> t;
    Detector d;
    std::map<U,U> id;
    if(!ops || !trace || !out)throw std::runtime_error("missing trace");
    while(ops.read(reinterpret_cast<char*>(r.data()),sizeof(r))){
        if(r[5]&1){
            if(!trace.read(reinterpret_cast<char*>(t.data()),sizeof(t)) ||
               t[0]!=r[1] || t[1]!=r[6] || t[9]!=r[7])throw std::runtime_error("load");
            id[r[0]]=rows++;
            d.load(r[0],r[6]^swap,r[7],r[8],unsigned(t[6]));
        }
        if(!(r[5]&2) || r[9]!=2) continue;
        Source src[2];
        for(unsigned j=0;j<2;++j){
            auto a=&r[10+j*6];
            src[j]={a[1],a[2],a[0],unsigned(a[5]&65535),bool(a[5]>>32)};
        }
        auto emit=[&](const Node &x,U field,U prior,U predicted){
            auto a=&r[src[0].seq==x.key.seq?10:16];
            const auto &m=d.relation[bool(d.flip)];
            U data[]={starts,d.depth,id.at(x.pivot.seq),x.pivot.va,x.pivot.value,x.at,
                x.key.value,x.key.seq,x.key.pc,x.key.load,a[3]/period,a[4]/period,
                d.bounds.lo,d.bounds.hi,d.bounds.scale(),m.support(),field,
                prior,predicted,m.word[0],m.word[1],d.flip,r[1],d.epoch};
            out.write(reinterpret_cast<char*>(data),sizeof(data));
        };
        unsigned was=d.relation[bool(d.flip)].support();
        auto old=d.relation[bool(d.flip)];
        d.comparison(r[4]/period,src,2,
            [&](const Node &x){++starts;emit(x,64,was,64);},
            [&](const Node &p,const Word &f,const Node &x){
                ++edges;
                emit(x,f.offset(),was,old.word[(p.key.value^d.flip)>(p.pivot.value^d.flip)]);
            });
    }
    if(trace.read(reinterpret_cast<char*>(t.data()),sizeof(t)))throw std::runtime_error("load count");
    std::cout<<argv[3]<<" "<<rows<<" loads, "<<starts<<" starts, "<<edges<<" edges\n";
}

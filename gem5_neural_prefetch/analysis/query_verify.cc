// Evaluate discovered fields on a committed stream independently of IPC.
// Perturb just the key association while keeping every memory address intact.
#include "qdiscover.hh"
#include <fstream>
#include <iostream>
#include <vector>
#include <random>
#include <cassert>

using namespace qwalk;
using Row=std::array<U,10>;

static void verify(const std::vector<Row> &x,const std::string &name,const std::string &kind,
                   const std::string &seed,const qfield::Model &model,bool blind){
    std::mt19937_64 random(std::stoul(seed));
    History h;
    U count=0,ready=0,links=0,seen=0,eligible=0,right=0,full=0,exact=0;
    bool chain=false,good=false;
    bool any=false;
    for(auto &r:x){
        // Only a key candidate's value is replaced. Pointer recognition
        // still uses the actual returned values of following loads.
        h.observe(r[4],r[0],r[1],r[9],8,r[6],[&](const History &v){
            if(chain && any){++full;exact+=good;}
            any=false;
            ++count;
            chain=good=v.ready();
            if(chain)++ready;
            if(blind)h.key=random();
        },[&](const History &v,Byte w){
            ++links;
            any=true;
            auto &layer=v.level[v.depth];
            auto q=layer.offer(v.key,v.depth);
            if(q.n<2 || !layer.mask()){good=false;return;}
            ++eligible;
            auto z=model.score(q.tokens,q.n);
            unsigned sel=std::max_element(z.begin(),z.begin()+q.n)-z.begin();
            if(std::find(q.word.begin(),q.word.begin()+q.n,w)!=q.word.begin()+q.n)++seen;
            right+=(q.word[sel]==w);
            good=good && q.word[sel]==w;
        });
    }
    std::cout<<name<<','<<kind<<','<<seed<<','<<blind<<','<<count<<','<<ready<<','<<links
             <<','<<eligible<<','<<seen<<','<<right<<','<<full<<','<<exact<<'\n';
}

int main(int argc,char **argv){
    if(argc<5)return 2;
    std::ifstream model(argv[3]);
    qfield::Model selector;
    selector.load(model);
    for(int i=4;i<argc;i++){
        std::string name=argv[i];
        std::ifstream in("raw/brain/temporal/"+name+"/trace.bin",std::ios::binary|std::ios::ate);
        assert(in && in.tellg()>0);
        std::vector<Row> rows(size_t(in.tellg())/sizeof(Row));in.seekg(0);
        in.read(reinterpret_cast<char*>(rows.data()),rows.size()*sizeof(Row));
        assert(in);
        for(bool b:{false,true})verify(rows,name,argv[1],argv[2],selector,b);
    }
}

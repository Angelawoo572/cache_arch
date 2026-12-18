// Offline targets refer only to the next distinct visit. Lookup state sees
// commits strictly before the source miss, including the publication delay.
#include "relay.hh"
#include <iostream>
#include <numeric>

struct Load {
    uint64_t pc,va,at,miss,commit,issue,service,residual,pending,value;
};
static_assert(sizeof(Load)==80);

int main(int argc,char **argv) {
    if(argc!=3)return 2;
    std::ifstream f(argv[1],std::ios::ate|std::ios::binary);
    if(!f || f.tellg()<=0 || f.tellg()%sizeof(Load))return 3;
    std::vector<Load> t(size_t(f.tellg())/sizeof(Load));
    f.seekg(0);
    if(!f.read(reinterpret_cast<char*>(t.data()),t.size()*sizeof(Load)))return 4;
    std::ofstream out(argv[2],std::ios::binary);
    std::vector<size_t> next(t.size()),queries;
    size_t i=0;
    while(i<t.size()){
        size_t j=i+1;
        while(j<t.size() && (t[j].va>>6)==(t[i].va>>6))++j;
        if(j<t.size() && t[i].at && t[i].miss){
            next[i]=j;
            queries.push_back(i);
        }
        i=j;
    }
    std::stable_sort(queries.begin(),queries.end(),[&](size_t a,size_t b){return t[a].at<t[b].at;});
    relay::History h;
    size_t retired=0,examples=0;
    auto split=t[t.size()*3/4].commit;
    for(auto id:queries){
        auto &s=t[id];
        while(retired<t.size() && t[retired].commit<s.at){
            const auto &p=t[retired++];
            h.retire(p.commit,p.pc,p.va,p.value,8);
        }
        auto q=h.read(s.at,s.pc,s.va);
        auto j=next[id];
        if(s.at<split && t[j].commit>=split)continue;
        for(unsigned k=0;k<q.n;++k){
            bool hit=false;
            for(size_t z=id;z<j && z<id+3;++z)
                hit|=(t[z].va&63)==q.word[k]*8 && t[z].value==t[j].va;
            uint8_t meta[4]={uint8_t(s.at>=split),uint8_t(hit && t[j].residual),
                             uint8_t(q.n>1),uint8_t(q.word[k])};
            out.write(reinterpret_cast<const char*>(meta),4);
            out.write(reinterpret_cast<const char*>(q.features[k].data()),relay::Features);
            ++examples;
        }
    }
    std::cout<<argv[1]<<" "<<examples<<" field labels\n";
    return !out || !examples;
}

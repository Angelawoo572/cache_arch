// Offline event collector. Use exactly the hardware stream detector. Only
// observers attached here can see reference residuals and target timestamps.
#include "qdiscover.hh"
#include <fstream>
#include <vector>
#include <iostream>
using namespace qwalk;
using Row=std::array<U,10>;
struct Demand {U issue,service,residual;};
struct Query {
    U start,service,va,pc,step;
    bool eligible;
    qgate::Input gate;
    std::vector<Demand> hops;
};
int main(int argc,char **argv){
    if(argc<4)return 2;
    std::ofstream train("train.csv"),val("validation.csv");
    std::ofstream gt("gate_train.csv"),gv("gate_validation.csv");
    for(auto f:{&gt,&gv}){
        *f<<"group,id,lead,gain,cost";
        for(int j=0;j<12;++j)*f<<",f"<<j;
        *f<<'\n';
    }
    std::ofstream log("discovery.csv");
    log<<"name,loads,streams,eligible,links,candidates,selected_bits,fields,first_ready,depth\n";
    for(int file=2;file<argc;++file){
        std::string name=argv[file];
        std::ifstream in("../temporal/"+name+"/trace.bin",std::ios::binary|std::ios::ate);
        if(!in || in.tellg()<=0)throw std::runtime_error(name);
        std::vector<Row> x(size_t(in.tellg())/sizeof(Row));in.seekg(0);
        if(!in.read(reinterpret_cast<char*>(x.data()),x.size()*sizeof(Row)))return 3;
        History h;
        std::vector<Query> samples;
        unsigned group=file-2,links=0,offered=0,eligible=0,first=0,deep=0;
        const bool fit=group<unsigned(std::stoi(argv[1]));
        const U boundary=x.size()*3/4;
        for(U i=0;i<x.size();++i){
            auto &r=x[i];
            h.observe(r[4],r[0],r[1],r[9],8,r[6],[&](const History &v){
                if(v.ready()){++eligible;if(!first)first=v.serial;}
                samples.push_back({v.at,r[6],r[1],r[0],v.stride,v.ready(),v.gate(),{}});
            },[&](const History &v,Byte w){
                ++links;
                samples.back().hops.push_back({r[5],r[6],r[7]});
                deep=std::max(deep,v.depth+1);
                auto o=v.level[v.depth].offer(v.key,v.depth);
                auto end=o.word.begin()+o.n;
                auto a=std::find(o.word.begin(),end,w);
                if(o.n<2 || a==end)return;
                ++offered;
                if(!fit)return;
                auto &out=i<boundary?train:val;
                out<<group<<','<<(a-o.word.begin())<<','<<o.n;
                for(auto &token:o.tokens)for(auto z:token)out<<','<<int(z);
                out<<'\n';
            });
        }
        log<<name<<','<<x.size()<<','<<samples.size()<<','<<eligible<<','<<links<<','<<offered
           <<','<<bits(h.level[0].mask())<<','<<unsigned(h.level[0].n)<<','<<first<<','<<deep<<'\n';
        std::cout<<name<<" keys "<<samples.size()<<" usable "<<eligible<<" fields "<<offered<<std::endl;
        if(!fit)continue;
        for(unsigned i=0;i+17<samples.size();++i){
            auto &s=samples[i];
            if(!s.eligible || s.hops.empty())continue;
            bool early=s.start<x[boundary][4];
            if(early && samples[i+17].start>=x[boundary][4])continue;
            auto &out=early?gt:gv;
            for(int lead:qgate::leads){
                const auto &t=samples[i+lead];
                // Supervise launch timing assuming correct edges. Average
                // optimistic and slower service, including a key operand.
                double gain=0;
                if(t.pc==s.pc && t.va==s.va+lead*s.step){
                    for(unsigned extra:{0,30}){
                        U at=s.start+12+extra+(lead?5+t.service:0);
                        for(auto &a:t.hops){
                            at+=23+a.service;
                            if(a.residual && a.issue && at<=a.issue)gain+=.5;
                        }
                    }
                }
                out<<group<<','<<i<<','<<lead<<','<<gain<<','<<(t.hops.size()+bool(lead));
                for(int j=0;j<11;++j)out<<','<<int(s.gate[j]);
                out<<','<<std::min(15,lead)<<'\n';
            }
        }
    }
}

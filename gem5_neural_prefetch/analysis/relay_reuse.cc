// Replay exact field decisions. A hit must match all eight 4-bit inputs per
// field, in candidate order. Reuse the two decisions, never the old pointer.
#include "relay.hh"
#include "path_memory.hh"
#include <cassert>
#include <iostream>

using relay::U;
struct Load { U pc,va,at,miss,commit,issue,service,residual,pending,value; };

struct Memo {
    struct Entry { U bits=0; unsigned n=0, permit=0; };
    struct Write { U due; unsigned index; Entry e; };
    std::array<Entry,16> rows{};
    std::deque<Write> writes;
    unsigned size;
    U hits=0, reused=0, drops=0;
    explicit Memo(unsigned slots):size(slots){}
    void query(U now,Entry x){
        if(!size)return;
        while(!writes.empty() && writes.front().due<now){
            auto &w=writes.front();
            rows[w.index]=w.e;
            writes.pop_front();
        }
        U h=x.bits;
        h^=h>>32; h^=h>>16; h^=h>>8; h^=h>>4;
        unsigned i=h&(size-1);
        auto &r=rows[i];
        if(r.n==x.n && r.bits==x.bits){
            assert(x.permit==r.permit);
            ++hits; reused+=x.n;
        }else if(writes.size()<8){
            U ready=writes.empty()?now+7:std::max(now+7,writes.back().due+1);
            writes.push_back({ready,i,x});
        }else ++drops;
    }
};

// Use the deployed geometry and every observed L1 miss, before neural
// filtering. Write actual predictions first. Python joins them to future
// visits for scoring. Never inject future links into the online state.
void paths(const std::vector<Load> &t,const std::vector<size_t> &queries,const char *image,
           const char *dest){
    std::ifstream file(image);
    pathmem::Config cfg;
    cfg.read(file);
    pathmem::Memory path;
    path.setup(cfg);
    std::ofstream log(dest,std::ios::binary);
    size_t k=0;
    for(auto i:queries){
        auto &r=t[i];
        while(k<t.size() && t[k].commit<r.at){
            auto &c=t[k++];
            path.retire(c.commit,c.pc,c.va,c.value,c.service);
        }
        pathmem::Snapshot a;
        if(!path.read(r.at,r.pc,r.va,a))continue;
        for(unsigned j=0;j<a.n;++j){
            U row[]={U(i),U(cfg.start+j),a.lines[j]};
            log.write(reinterpret_cast<const char*>(row),sizeof(row));
        }
    }
    if(!log)throw std::runtime_error("Cannot write candidate log");
}

int main(int argc,char**argv){
    if(argc!=6)return 2;
    std::ifstream f(argv[1],std::ios::binary|std::ios::ate),model(argv[2]);
    if(!f || f.tellg()<=0 || f.tellg()%sizeof(Load))return 3;
    std::vector<Load> t(size_t(f.tellg())/sizeof(Load));
    f.seekg(0);
    if(!f.read(reinterpret_cast<char*>(t.data()),t.size()*sizeof(Load)))return 4;
    successor::Mlp net;
    net.load(model,relay::Features);
    assert(net.hidden==2 && net.latency(2)+2==7);
    std::vector<size_t> q;
    for(size_t i=0;i<t.size();++i)if(t[i].miss && t[i].at)q.push_back(i);
    std::stable_sort(q.begin(),q.end(),[&](size_t a,size_t b){return t[a].at<t[b].at;});
    paths(t,q,argv[4],argv[5]);
    std::vector<Memo> memo;
    for(unsigned n:{0,1,2,4,8,16})memo.emplace_back(n);
    relay::History history;
    U k=0, events=0, fields=0;
    for(auto i:q){
        const auto &r=t[i];
        while(k<t.size() && t[k].commit<r.at){
            auto &c=t[k++];
            history.retire(c.commit,c.pc,c.va,c.value,8);
        }
        auto a=history.read(r.at,r.pc,r.va);
        if(!a.n)continue;
        ++events; fields+=a.n;
        Memo::Entry x{0,a.n,0};
        for(unsigned j=0;j<a.n;++j){
            for(unsigned z=0;z<relay::Features;++z)
                x.bits=(x.bits<<4)|a.features[j][z];
            x.permit|=unsigned(net.score(a.features[j])>=net.cut)<<j;
        }
        for(auto &m:memo)m.query(r.at,x);
    }
    for(auto &m:memo)std::cout<<argv[3]<<','<<m.size<<','<<t.size()<<','<<events
        <<','<<fields<<','<<m.hits<<','<<m.reused<<','<<m.drops<<','
        <<net.macs(fields-m.reused)<<','<<double(net.macs(fields-m.reused))/t.size()<<'\n';
}

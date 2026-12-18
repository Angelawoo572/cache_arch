// Extract an offer before replacement can censor the subsequent outcome.
// Each training opportunity gets the same dwell window in retired loads.
#include "path_memory.hh"
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace {
using pathmem::B;
using pathmem::U;
using pathmem::logbin;
struct Load {
    U pc,va,callback,miss,commit,issue,service,residual,stall,value;
};
struct Example {
    pathmem::Attributes x;
    B recurrence;
    std::array<B,2> credit;
};
static_assert(sizeof(Load)==80 && sizeof(Example)==11);
using Lookup=std::array<U,4>;  // 16-bit PC, VA, callback, row index
using Issue=std::array<U,3>;   // line, issue, row index
constexpr U infinity=std::numeric_limits<U>::max();

void probe(const std::vector<Load> &t,const pathmem::Config &cfg,U horizon,
           const std::array<U,2> &delay,std::ostream &out){
    const size_t dwell=t.size()/4, end=t.size()*3/4;
    const U split=t[end].commit;
    std::vector<Lookup> queries;
    std::vector<Issue> issues;
    std::vector<size_t> first;
    for(size_t i=0;i<end && t[i].commit<split;++i){
        const auto &l=t[i];
        if(l.callback && l.miss)queries.push_back({uint16_t(l.pc),l.va,l.callback,i});
        if(l.issue)issues.push_back({l.va>>6,l.issue,i});
        if(!i || (t[i-1].va>>6)!=(l.va>>6))first.push_back(i);
    }
    std::sort(queries.begin(),queries.end());
    std::sort(issues.begin(),issues.end());
    const unsigned depth=cfg.start+cfg.length-1;
    const int64_t limit=int64_t(1)<<(cfg.bits-1);
    for(size_t i=0;i+depth<first.size();++i){
        size_t final=first[i+depth];
        if(final+dwell>=end || t[final+dwell].commit+horizon>=split)break;
        const auto &src=t[first[i]];
        std::array<U,pathmem::Max> lines{};
        int32_t distance=0;
        B n=0,peak=0,initial=0,last=0,local=0;
        for(unsigned k=1;k<=depth;++k){
            const auto &dst=t[first[i+k]];
            bool linked=false;
            for(size_t j=first[i+k-1];j<first[i+k] && j<first[i+k-1]+3;++j)
                linked|=t[j].value==dst.va;
            if(!linked)break;
            if(k<cfg.start)continue;
            const int64_t delta=int64_t(dst.va>>6)-int64_t(src.va>>6);
            if(delta>=limit || delta< -limit)break;
            distance=int32_t(delta);
            last=logbin(dst.service);
            if(!n)initial=last;
            peak=std::max(peak,last);
            local+=(dst.va>>12)==(src.va>>12);
            lines[n++]=dst.va>>6;
        }
        if(!n)continue;
        auto gap=logbin(t[first[i+1]].commit-src.commit);
        Example e{pathmem::attributes(logbin(src.service),gap,n,last,initial,peak,distance,local),0,{}};
        U ready=t[final].commit+5;
        Lookup key{uint16_t(src.pc),src.va,ready,infinity};
        auto next=std::upper_bound(queries.begin(),queries.end(),key);
        if(next!=queries.end() && (*next)[0]==key[0] && (*next)[1]==key[1] &&
           (*next)[2]<=t[final+dwell].commit){
            e.recurrence=1;
            U at=(*next)[2];
            for(B j=0;j<n;++j){
                U line=lines[j];
                if(line==(src.va>>6) ||
                   std::find(lines.begin(),lines.begin()+j,line)!=lines.begin()+j)continue;
                Issue q{line,at,infinity};
                auto it=std::upper_bound(issues.begin(),issues.end(),q);
                if(it==issues.end() || (*it)[0]!=line || (*it)[1]>at+horizon)continue;
                const auto &target=t[(*it)[2]];
                if(!target.residual || !target.service)continue;
                for(unsigned d=0;d<delay.size();++d)
                    e.credit[d]+=target.issue>=at+target.service+delay[d];
            }
        }
        out.write(reinterpret_cast<const char*>(&e),sizeof(e));
    }
}
} // namespace

int main(int argc,char **argv){
    if(argc==4 && std::string(argv[1])=="verify"){
        std::ifstream image(argv[2]),data(argv[3],std::ios::binary);
        pathmem::Retention p;
        p.load(image);
        Example row;
        while(data.read(reinterpret_cast<char*>(&row),sizeof(row)))
            std::cout.put(char(p.score(row.x)));
        return !data.eof() || !std::cout;
    }
    if(argc!=7)return 2;
    std::ifstream f(argv[1],std::ios::ate|std::ios::binary);
    if(!f || f.tellg()<=0 || f.tellg()%sizeof(Load))return 3;
    std::vector<Load> t(size_t(f.tellg())/sizeof(Load));
    f.seekg(0);
    if(!f.read(reinterpret_cast<char*>(t.data()),t.size()*sizeof(Load)))return 4;
    std::istringstream geometry(argv[3]);
    pathmem::Config cfg;
    cfg.read(geometry);
    std::ofstream out(argv[2],std::ios::binary);
    probe(t,cfg,std::stoull(argv[4]),{std::stoull(argv[5]),std::stoull(argv[6])},out);
    return !out;
}

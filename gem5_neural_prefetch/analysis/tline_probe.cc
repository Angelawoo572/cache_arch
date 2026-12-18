// Replay callbacks against earlier retired loads. Only this file sees outcomes.
#include "tline_memory.hh"
#include <iostream>
#include <numeric>
#include <sstream>

using namespace tline;
struct Load {
    U pc,va,callback,miss,commit,issue,service,residual,stall,value;
};
struct Label {
    U id,lead,service,residual,marginal,wait;
};
struct Sample {
    U now,age;
    Vec x;
    Choices c;
    Links edges;
    std::array<B,6> pad;
    std::array<Label,4> targets;
};
static_assert(sizeof(Load)==80 && sizeof(Sample)==264);
using Demand=std::array<U,3>;

int main(int argc,char **argv){
    if(argc!=6)throw std::runtime_error("trace aux horizon list output_prefix");
    std::ifstream file(argv[1],std::ios::ate|std::ios::binary);
    if(!file || file.tellg()<=0 || size_t(file.tellg())%sizeof(Load))
        throw std::runtime_error("invalid trace");
    std::vector<Load> v(size_t(file.tellg())/sizeof(Load));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(Load));
    std::vector<B> mask(v.size());
    std::ifstream flags(argv[2],std::ios::binary);
    if(!flags.read(reinterpret_cast<char*>(mask.data()),mask.size()))throw std::runtime_error("aux");
    const U horizon=std::stoull(argv[3]);
    std::vector<std::pair<U,U>> reads;
    std::vector<Demand> targets;
    for(unsigned i=0;i<v.size();++i){
        auto &l=v[i];
        if(l.callback && l.miss)reads.emplace_back(l.callback,i);
        if(l.issue)targets.push_back({l.va>>6,l.issue,i});
    }
    std::sort(reads.begin(),reads.end());
    std::sort(targets.begin(),targets.end());
    std::ifstream in(argv[4]);
    std::string line;
    std::cout<<"tag,slots,first,spacing,replacement,split,lookups,matches,old,proposals,future,residual,unique,retained,writes,drops,conflicts\n";
    while(std::getline(in,line)){
        std::istringstream cfg(line);
        std::string tag;unsigned dump;
        if(!(cfg>>tag>>dump))throw std::runtime_error("bad config");
        Layout l;l.read(cfg);
        std::ofstream dest;
        if(dump)dest.open(std::string(argv[5])+tag+".bin",std::ios::binary);
        for(unsigned split=0;split<2;++split){
            const auto boundary=v[v.size()*3/4].commit;
            const U lo=split?boundary:0,hi=split?v.back().commit:boundary;
            auto i=std::lower_bound(v.begin(),v.end(),lo,[](const Load &a,U b){return a.commit<b;})-v.begin();
            Memory m;m.setup(l);
            std::vector<B> covered(v.size());
            U n=0,hits=0,old=0,proposals=0,future=0,residual=0,credit=0,prior=0;
            for(auto [time,id]:reads){
                if(time<lo || v[id].commit<lo)continue;
                if(time+horizon>=hi)break;
                // A miss at time t cannot read a retirement from time t.
                while(size_t(i)<v.size() && v[i].commit<time){
                    const auto &a=v[i++];
                    m.commit(a.commit,a.pc,a.va,a.value,a.service);
                }
                ++n;
                Match q;
                if(!m.lookup(time,v[id].pc,v[id].va,q))continue;
                m.accept(q);
                ++hits;
                old+=q.age>65536;
                Sample row{time,q.age,q.x,q.c,q.links,{},{}};
                row.pad[0]=B(split);
                for(unsigned j=0;j<4;++j){
                    const U line=q.line[j];
                    if(line==q.src || std::find(q.line.begin(),q.line.begin()+j,line)!=q.line.begin()+j)
                        continue;
                    row.pad[1]|=1u<<j;
                    ++proposals;
                    auto next=std::upper_bound(targets.begin(),targets.end(),Demand{line,time,~U(0)});
                    if(next==targets.end() || (*next)[0]!=line || (*next)[1]>time+horizon)continue;
                    auto k=(*next)[2];
                    auto &d=v[k];
                    if(d.commit>=hi)continue;
                    ++future;
                    row.targets[j]={k+1,d.issue-time,d.service,d.residual,mask[k],d.stall};
                    if(!d.service || !d.residual || d.issue<time+21+d.service)continue;
                    ++residual;
                    if(!covered[k]){
                        ++credit;prior+=mask[k];covered[k]=1;
                    }
                }
                if(dump)dest.write(reinterpret_cast<const char*>(&row),sizeof(row));
            }
            std::cout<<tag<<","<<l.slots<<","<<l.first<<","<<l.spacing<<","<<l.replacement
                     <<","<<split<<","<<n<<","<<hits<<","<<old<<","<<proposals<<","<<future
                     <<","<<residual<<","<<credit<<","<<prior<<","<<m.writes<<","<<m.dropped
                     <<","<<m.conflicts<<std::endl;
        }
    }
}

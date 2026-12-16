// Offline only. The probe supplies causal query features. Future values and
// issue times determine address labels and slack, never the set of queries.
#include "trigger_common.hh"
#include "route_head.hh"

#include <deque>
#include <sstream>
#include <unordered_map>

namespace {
using namespace study;
struct Clock { I at, issue, service; };

#pragma pack(push,1)
struct Query {
    route::Vector x;
    I ordinal;
    Byte split,lane,fanout,width,offset;
    int16_t stride;
    Byte pad;
};
#pragma pack(pop)

struct Target { I id=0; int32_t slack=INT32_MIN; };
struct Label { Target fast,residual; };
static_assert(sizeof(Clock)==12 && sizeof(Query)==28 && sizeof(Label)==16);

bool gap(Byte flags){return (flags&3)==1 || (flags&3)==2;}

struct Key {
    U pc,addr,width;
    bool operator==(const Key &k)const{
        return pc==k.pc && addr==k.addr && width==k.width;
    }
};
struct Hash {
    size_t operator()(Key k)const{
        return (k.pc*0x9e3779b97f4a7c15ULL) ^ k.addr ^ (k.width<<17);
    }
};

Key fieldKey(const Load &r){return {r.pc,r.va,r.bytes};}

// The first matching producer must be strictly later in retirement order.
// Advance a single lookahead window shared by every lane and lead.
struct Roots {
    std::unordered_map<Key,std::deque<I>,Hash> pending;
    I begin=1,end=1;
    void advance(I query,U last,const std::vector<Load> &ref,const std::vector<Clock> &time){
        while(begin<end && begin<=query){
            const auto &r=ref[begin++];
            if(!r.whole())continue;
            auto it=pending.find(fieldKey(r));
            it->second.pop_front();
            if(it->second.empty())pending.erase(it);
        }
        begin=query+1;
        end=std::max(begin,end);
        while(end<time.size() && time[end].at<=last){
            const auto &r=ref[end++];
            if(r.whole())pending[fieldKey(r)].push_back(end-1);
        }
    }
    I first(Key k)const{
        auto it=pending.find(k);
        return it==pending.end()?0:it->second.front();
    }
};

// Slack is the target deadline less trigger time and root service. Within
// one (consumer PC, line), the best deadline in a retirement interval can
// be found by two binary searches and a range maximum. Keep separate maxima
// for Fast gaps and gaps that the shadow execution also failed to cover.
class Consumers {
    struct Group {std::vector<I> ids; size_t base=0;};
    struct Best {I fast=0,residual=0;};
    std::unordered_map<Key,Group,Hash> groups;
    std::vector<int64_t> deadline;
    std::vector<Best> tree;
    const std::vector<Clock> &clock;

    I pick(I a,I b)const{
        if(!a || !b)return a?a:b;
        if(deadline[a]==deadline[b])return std::min(a,b);
        return deadline[a]>deadline[b]?a:b;
    }
    Best combine(Best a,Best b)const{
        return {pick(a.fast,b.fast),pick(a.residual,b.residual)};
    }
    void update(size_t node){tree[node]=combine(tree[node*2],tree[node*2+1]);}
    Best query(size_t l,size_t r)const{
        Best result{};
        while(l<r){
            if(l&1)result=combine(result,tree[l++]);
            if(r&1)result=combine(result,tree[--r]);
            l/=2;r/=2;
        }
        return result;
    }
    Target target(I id,int64_t cost)const{
        if(!id)return {};
        const auto slack=deadline[id]-cost;
        assert(slack>INT32_MIN && slack<=INT32_MAX);
        return {id,int32_t(slack)};
    }

  public:
    Consumers(const std::vector<Load> &ref,const std::vector<Byte> &fast,
              const std::vector<Byte> &shadow,const std::vector<Clock> &time,U period)
        :deadline(ref.size()),clock(time){
        size_t count=0;
        for(I j=1;j<ref.size();++j){
            const auto &r=ref[j];
            if(!gap(fast[j]) || !r.whole() || !clock[j].issue)continue;
            deadline[j]=int64_t(clock[j].issue)-int64_t(ceilDiv(r.service,period));
            groups[{r.pc,r.va>>6,0}].ids.push_back(j);
            ++count;
        }
        tree.resize(2*count);
        size_t p=count;
        for(auto &entry:groups){
            auto &g=entry.second;
            g.base=p;
            for(I j:g.ids)tree[p++]={j,gap(shadow[j])?j:0};
        }
        for(size_t k=count;k>1;--k)update(k-1);
    }

    Label find(U pc,U line,I root,I end,I start,U rootService){
        auto it=groups.find({pc,line,0});
        if(it==groups.end())return {};
        const auto &g=it->second;
        const auto &ids=g.ids;
        auto lo=std::upper_bound(ids.begin(),ids.end(),root);
        auto hi=std::lower_bound(lo,ids.end(),end);
        auto l=g.base+(lo-ids.begin()),r=g.base+(hi-ids.begin());
        for(;;){
            auto best=query(l,r);
            // Issue need only follow the trigger, even when the consumer
            // issued before the producer retired. Trigger times never move
            // backward, so each stale maximum is removed at most once.
            I stale=0;
            for(I j:{best.fast,best.residual})
                if(j && clock[j].issue<=start)stale=j;
            if(!stale){
                const int64_t cost=int64_t(start)+int64_t(rootService);
                return {target(best.fast,cost),target(best.residual,cost)};
            }
            size_t k=g.base+(std::lower_bound(lo,hi,stale)-ids.begin());
            tree[k]={};
            while(k>1){k/=2;update(k);}
        }
    }
};
}

int main(int argc,char **argv){
    if(argc!=11)throw std::runtime_error(
        "prefix fast-load fast-u8 shadow-u8 period split horizon scaled-lead distances output");
    const std::string prefix=argv[1];
    auto ref=read<Load>(argv[2]);
    auto fast=read<Byte>(argv[3]);
    auto shadow=read<Byte>(argv[4]);
    auto time=read<Clock>(prefix+".clock");
    const U period=std::stoull(argv[5]),split=std::stoull(argv[6]);
    const I horizon=std::stoul(argv[7]),lead=std::stoul(argv[8]);
    std::istringstream distances(argv[9]);
    std::vector<I> offsets;
    for(std::string token;std::getline(distances,token,',');)
        offsets.push_back(std::stoul(token));
    assert(period && lead && !offsets.empty() && split<time.size() && time.size()<UINT32_MAX);
    assert(ref.size()==time.size() && fast.size()==time.size() && shadow.size()==time.size());
    assert(std::is_sorted(time.begin(),time.end(),[](Clock a,Clock b){return a.at<b.at;}));

    std::ifstream in(prefix+".choices",std::ios::binary);
    std::ofstream out(argv[10],std::ios::binary);
    Roots roots;
    Consumers targets(ref,fast,shadow,time,period);
    std::vector<Label> labels(offsets.size());
    route::Candidate q{};
    while(in.read(reinterpret_cast<char*>(&q),sizeof(q))){
        if((q.lane!=1 && q.lane!=2) || q.shift<=0)continue;
        const I i=q.ordinal,start=time.at(i).at;
        const U last=U(start)+horizon;
        if(last>=time.back().at)break;
        if(i<split && last>=time[split].at)continue;
        const auto &r=ref[i];
        const int64_t delta=int64_t(q.root-r.va);
        const int64_t step=delta/lead;
        assert(step && step>=INT16_MIN && step<=INT16_MAX && step*lead==delta);
        assert(typed_b::valid(q.width) && q.shift<64 && i+1>=roots.begin);
        Query row{q.x,i,Byte(i>=split),q.lane,q.fanout,q.width,Byte(r.va&63),int16_t(step),0};
        roots.advance(i,last,ref,time);
        for(size_t k=0;k<offsets.size();++k){
            const U va=r.va+step*offsets[k];
            I j=roots.first({r.pc,va,q.width});
            labels[k]={};
            if(!j)continue;
            const auto &producer=ref[j];
            U value=typed_b::field(producer.value,q.width);
            U line=(q.base+typed_b::offset(value,q.shift))>>6;
            labels[k]=targets.find(q.consumer,line,j,roots.end,start,ceilDiv(producer.service,period));
        }
        out.write(reinterpret_cast<const char*>(&row),sizeof(row));
        out.write(reinterpret_cast<const char*>(labels.data()),sizeof(Label)*labels.size());
    }
    out.close();
    if(!out || in.bad() || (in.eof() && in.gcount()) || (in.fail() && !in.eof()))
        throw std::runtime_error("field label I/O");
}

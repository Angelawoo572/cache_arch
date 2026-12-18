// Diagnostic replay on the four ordered Fast streams. Offered subtrees come
// only from past comparisons. The current path is opened for scoring after
// the lookup. Shadow metadata here is never visible to the predictor.
#include "../sim/np_ext/bst_path.hh"
#include <cassert>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
using namespace cmpwalk;

struct Pivot {
    U qid,depth,index,va,value,at,key,writer,pc,memory,wb,retired;
    U lo,hi,scale,support,field,prior,predicted,less,greater,flip,comparison,epoch;
};
struct Trace {
    U pc,va,line,seq,commit,issue,service,residual,waiting,value;
};
template<class T> auto read(const char *file){
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    if(!f || size_t(f.tellg())%sizeof(T)) throw std::runtime_error(file);
    std::vector<T> v(size_t(f.tellg())/sizeof(T));
    f.seekg(0);
    if(!f.read(reinterpret_cast<char *>(v.data()),v.size()*sizeof(T)))
        throw std::runtime_error("short trace");
    return v;
}

struct Search {
    std::vector<Pivot> nodes;
    std::vector<Trace> trace;
    std::vector<size_t> roots;
    Search(const char *a,const char *b):nodes(read<Pivot>(a)),trace(read<Trace>(b)){
        for(size_t i=0;i<nodes.size();++i){
            const auto &v=nodes[i];
            assert(v.va==trace.at(v.index).va);
            if(!v.depth) roots.push_back(i);
            assert(v.qid==roots.size() && v.depth==i-roots.back());
        }
        roots.push_back(nodes.size());
    }
    // Same optimistic handoff model as compact_examples.cc. Charge the
    // actual selection latency but assume no compute or memory contention.
    unsigned timely(size_t i,size_t end,U arrival)const{
        unsigned n=0;
        for(size_t j=i;j<end && j<=i+16;++j){
            const auto &t=trace[nodes[j].index];
            if(!t.service) break;
            if(t.residual && arrival+t.service<=t.issue) ++n;
            arrival+=t.service+5;
        }
        return n;
    }
};

// Exact owner IDs and uncompressed ranges let us detect age aliasing,
// cross-search choices and any compact interval that accepts an invalid key.
struct Owners {
    struct Owner {U id=0,when=0,word=0; Interval range{};};
    struct Update {U due; unsigned set; Owner value;};
    std::vector<Owner> rows;
    std::deque<Update> pending;

    void remember(const PrefixBank &bank,const Pivot &v,unsigned time){
        const auto &w=bank.pending.back();
        pending.push_back({w.when,w.set,{v.qid,time,w.row,{v.lo,v.hi}}});
    }
    const Owner &source(U now,unsigned slot,U word){
        while(!pending.empty() && pending.front().due<now){
            auto &w=pending.front();
            rows[w.set]=w.value;
            pending.pop_front();
        }
        auto &x=rows.at(slot);
        assert(x.id && x.word==word);
        return x;
    }
};

struct Check {
    unsigned onPath=0,disagree=0,wrapped=0,distinct=0,misordered=0;
    unsigned deepest=0,latest=0;
    std::array<unsigned,4> ages{};
    std::array<size_t,4> positions{};
};

Check inspect(const Search &s,size_t q,const Offer &o,const Directory &d,Owners *audit){
    Check c;
    const auto &r=s.nodes[s.roots[q]];
    auto key=r.key^r.flip;
    U first=0;
    for(unsigned j=0;j<o.n;++j){
        unsigned bank=o.token[j][7]-d.first;
        const auto &b=d.banks.at(bank);
        unsigned slot=key>>(64-b.bits);
        const auto &a=audit[bank].source(r.at,slot,b.rows.at(slot));
        assert(a.id<r.qid && a.range.has(key));
        assert(line(o.line[j])==o.line[j]);
        assert(((a.word & PrefixBank::Tag)<<6)==o.line[j]);
        if(!j) first=a.id;
        c.distinct|=a.id!=first;
        c.ages[j]=d.time-a.when;
        assert((c.ages[j]&255)==o.age[j]);
        c.wrapped+=c.ages[j]>=256;
        if(c.ages[j]<c.ages[c.latest]) c.latest=j;
        if(o.depth[j]>o.depth[c.deepest]) c.deepest=j;
        c.disagree|=o.depth[0]!=o.depth[j];
        size_t i=s.roots[q],end=s.roots[q+1];
        while(i<end && line(s.nodes[i].va)!=o.line[j]) ++i;
        c.positions[j]=i;
        if(i<end){
            ++c.onPath;
            assert(std::min(U(31),s.nodes[i].depth)==o.depth[j]);
        }
    }
    c.misordered=c.latest!=0;
    return c;
}

struct Totals {
    U hits=0,aligned=0,valid=0,depth=0,ge21=0,maximum=0;
    U offers=0,verified=0,multi=0,distinct=0,different=0,sameDeep=0,deepSum=0;
    U wraps=0,chosenWrap=0,misordered=0,sameNewest=0;
    U rankCycles=0,rankMacs=0,launch=0,timely=0;
    U changed=0,distinctChanged=0,tiedUtility=0,better=0,worse=0,commonCredit=0;
    std::array<U,32> bins{};

    void accept(const Search &s,size_t q,U addr,size_t pos,unsigned delay){
        ++hits;
        aligned+=line(addr)==addr;
        launch+=delay;
        if(pos==s.roots[q+1]) return;
        const auto &node=s.nodes[pos];
        assert(line(node.va)==addr);
        ++valid;
        depth+=node.depth;
        ++bins[std::min(U(31),node.depth)];
        ge21+=node.depth>=21;
        maximum=std::max(maximum,node.depth);
        timely+=s.timely(pos,s.roots[q+1],s.nodes[s.roots[q]].at+delay);
    }

    void select(const Search &s,size_t q,const Offer &o,const Check &a,const qfield::Model &net,
                const qfield::Model &reference){
        unsigned pick=0,delay=3;
        offers+=o.n;
        verified+=a.onPath;
        wraps+=a.wrapped;
        if(o.n>1){
            ++multi;
            // Attribute changes to the selected line at a common launch time.
            // The simulation always pays for the actual model.
            auto baseline=reference.score(o.token,o.n);
            unsigned ref=std::max_element(baseline.begin(),baseline.begin()+o.n)-baseline.begin();
            auto z=net.score(o.token,o.n);
            pick=std::max_element(z.begin(),z.begin()+o.n)-z.begin();
            delay=4+net.latency(o.n);
            U at=s.nodes[s.roots[q]].at+4+reference.latency(o.n);
            U v=s.timely(a.positions[pick],s.roots[q+1],at);
            commonCredit+=v;
            if(ref!=pick){
                ++changed;
                distinctChanged+=a.distinct;
                U u=s.timely(a.positions[ref],s.roots[q+1],at);
                better+=v>u;
                worse+=v<u;
                tiedUtility+=v==u;
            }
            rankCycles+=net.latency(o.n);
            rankMacs+=net.macs(o.n);
            distinct+=a.distinct;
            different+=a.disagree;
            misordered+=a.misordered;
            sameDeep+=o.depth[pick]==o.depth[a.deepest];
            sameNewest+=a.ages[pick]==a.ages[a.latest];
        }
        deepSum+=o.depth[a.deepest];
        chosenWrap+=a.ages[pick]>=256;
        accept(s,q,o.line[pick],a.positions[pick],delay);
    }

    static void header(){
        std::cout<<"kind,seed,bits,banks,precision,queries,eligible,writes,drops,"
            "hits,aligned,valid,depth_sum,ge21,max_depth,candidates,verified,multi,"
            "different_history,different_depth,multi_deepest,deepest_sum,wrapped_candidates,"
            "wrapped_hits,first_not_latest,multi_latest,rank_cycles,rank_macs,launch_cycles,timely,"
            "different_from_mlp,different_from_mlp_distinct,equal_credit,better_credit,worse_credit,common_multi_credit";
        for(unsigned i=0;i<32;++i)std::cout<<",depth_"<<i;
        std::cout<<"\n";
    }
    void print(const std::string &kind,unsigned seed,unsigned b,unsigned k,unsigned p,
               U queries,U eligible,U writes,unsigned drops)const{
        std::cout<<kind<<","<<seed<<","<<b<<","<<k<<","<<p;
        for(U x:{queries,eligible,writes,U(drops),hits,aligned,valid,depth,ge21,maximum,
                 offers,verified,multi,distinct,different,sameDeep,deepSum,wraps,
                 chosenWrap,misordered,sameNewest,rankCycles,rankMacs,launch,timely,
                 changed,distinctChanged,tiedUtility,better,worse,commonCredit})
            std::cout<<","<<x;
        for(U x:bins)std::cout<<","<<x;
        std::cout<<"\n";
    }
};

struct Ranker {
    unsigned seed;
    std::string kind;
    qfield::Model net;
    Totals stats;
};

void compact(const Search &s,unsigned bits,unsigned count,unsigned p,std::vector<Ranker> &models){
    Directory d;
    d.setup(bits,count,p);
    std::map<unsigned,const qfield::Model *> mlp;
    for(auto &rank:models){
        rank.stats={};
        if(rank.kind=="mlp")mlp.emplace(rank.seed,&rank.net);
    }
    Owners audit[4];
    unsigned drops=0;
    U writes=0,eligible=0;
    for(size_t q=0;q+1<s.roots.size();++q){
        const size_t start=s.roots[q],end=s.roots[q+1];
        const auto &r=s.nodes[start];
        U key=r.key^r.flip;
        if(q && r.support && r.epoch==s.nodes[s.roots[q-1]].epoch){
            ++eligible;
            auto offer=d.lookup(r.at,key,r.epoch,r.memory,s.trace[r.index].service);
            if(offer.n){
                auto check=inspect(s,q,offer,d,audit);
                for(auto &rank:models)
                    rank.stats.select(s,q,offer,check,rank.net,*mlp.at(rank.seed));
            }
        }else{
            d.clear(r.epoch);
            for(unsigned j=0;j<count;++j){
                audit[j].rows.assign(d.banks[j].rows.size(),{});
                audit[j].pending.clear();
            }
        }
        for(size_t i=start+1;i<end;++i){
            const auto &v=s.nodes[i];
            if(!v.support)continue;
            unsigned sizes[4]{};
            for(unsigned j=0;j<count;++j){
                auto &b=d.banks[j];
                b.publish(v.at);
                sizes[j]=b.pending.size();
            }
            unsigned accepted=d.observe(v.at,key,v.epoch,{v.lo,v.hi},v.va,v.depth,v.memory,drops);
            writes+=accepted;
            unsigned marked=0;
            for(unsigned j=0;j<count;++j){
                auto &b=d.banks[j];
                if(b.pending.size()>sizes[j]){
                    audit[j].remember(b,v,d.time);
                    ++marked;
                }
            }
            assert(marked==accepted);
        }
    }
    for(auto &m:models)m.stats.print(m.kind,m.seed,bits,count,p,s.roots.size()-1,eligible,writes,drops);
}

void legacy(const Search &s,unsigned seed,const std::string &image){
    Walker w;
    std::ifstream f(image);
    w.keep.load(f,6);
    w.rows.resize(1024);
    w.bits=10;
    const unsigned cost=w.keep.latency(1)+2;
    assert(cost==8);
    U eligible=0,writes=0;
    unsigned drops=0;
    Totals t;
    for(size_t q=0;q+1<s.roots.size();++q){
        const size_t start=s.roots[q],end=s.roots[q+1];
        const auto &r=s.nodes[start];
        U key=r.key^r.flip;
        unsigned cell=key>>(64-w.bits);
        w.publish(r.at);
        if(q && r.support && r.epoch==s.nodes[s.roots[q-1]].epoch){
            ++eligible;
            const auto &e=w.rows[cell];
            if(e.epoch==r.epoch && e.range.has(key)){
                auto i=start;
                while(i<end && line(s.nodes[i].va)!=e.line)++i;
                ++t.offers;
                t.verified+=i<end;
                t.accept(s,q,e.line,i,3);
                if(i<end)t.deepSum+=s.nodes[i].depth;
            }
        }
        for(size_t i=start+1;i<end;++i){
            const auto &v=s.nodes[i];
            if(!v.support)continue;
            w.publish(v.at);
            if(w.pending.size()==8){++drops;continue;}
            Interval bounds{v.lo,v.hi};
            auto x=w.input(v.depth,bounds,v.at-r.at,v.memory,s.trace[v.index].service);
            Walker::Entry data{bounds,line(v.va),v.epoch};
            w.pending.push_back({data,v.at+cost,v.writer,cell,w.keep.score(x)});
            ++writes;
        }
    }
    t.print("legacy",seed,0,0,0,s.roots.size()-1,eligible,writes,drops);
}

// Use independent closed-interval arithmetic, including both extremes of
// the key space. A subcell must fit in full before its line can be returned.
void boundaries(){
    std::mt19937_64 rng(811);
    std::cout<<"bits,precision,trials,writes,lookups,hits,violations\n";
    for(unsigned bits=1;bits<=15;++bits)for(unsigned p=0;p<=4;++p){
        Directory d;
        d.setup(std::min(12u,bits),1+bits-std::min(12u,bits),p);
        auto &bank=d.banks[d.count-1];
        const unsigned shift=64-bits-p;
        U mask=(U(1)<<shift)-1;
        unsigned trials=0,n=0,checks=0,hits=0,drops=0;
        for(unsigned k=0;k<512;++k){
            U a=rng(),b=rng(),key=rng();
            if(k%8==0)key=0;
            if(k%8==1)key=~U(0);
            U low=key&~mask,high=key|mask;
            Interval r{std::min({a,b,key}),std::max({a,b,key})};
            if(k%8==2)r={low,high};
            if(k%8==3)r={std::min(low+1,key),high};
            if(k%8==4)r={low,std::max(high-1,key)};
            if(k%8==5)r={key,key};
            if(k%8==6)r={0,~U(0)};
            U va=4096+((rng()&((U(1)<<46)-1))&~U(7));
            U cell=key>>(64-bits);
            bool accepted=bank.write(1,key,r,va,37,255,true,drops);
            ++trials;
            n+=accepted;
            assert(accepted==(r.lo<=low && high<=r.hi));
            assert(!d.lookup(3,key,0,false,0).n);
            for(U x:{key,r.lo,r.hi,low,high,low-1,high+1,U(0),~U(0),U(rng())}){
                bool fit=accepted && (x>>(64-bits))==cell && r.lo<=(x&~mask) && (x|mask)<=r.hi;
                auto o=d.lookup(4,x,0,false,0);
                ++checks;
                hits+=o.n;
                assert(o.n==unsigned(fit));
                if(o.n)assert(r.has(x) && o.line[0]==line(va) && o.depth[0]==31);
            }
            bank.rows[cell]=0;
        }
        assert(!drops);
        std::cout<<bits<<","<<p<<","<<trials<<","<<n<<","<<checks<<","<<hits<<",0\n";
    }
}

int main(int argc,char **argv){
    if(argc==2 && std::string(argv[1])=="check"){
        boundaries();
        return 0;
    }
    if(argc!=3)return 2;
    Search s(argv[1],argv[2]);
    Totals::header();
    unsigned seed,b,k,p;
    std::string kind,file;
    std::vector<Ranker> models;
    while(std::cin>>kind && kind!="shapes"){
        if(!(std::cin>>seed>>file))throw std::runtime_error("bad model descriptor");
        if(kind=="legacy")legacy(s,seed,file);
        else{
            std::ifstream f(file);
            models.emplace_back();
            auto &m=models.back();
            m.kind=kind;m.seed=seed;
            m.net.load(f);
        }
    }
    while(std::cin>>b>>k>>p)compact(s,b,k,p,models);
}

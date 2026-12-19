// One event stream for the joint path: a shuffled list walked repeatedly,
// key lookups in a binary trie, searches in a binary search tree and an
// indirect array. The log lists every request that leaves the issuer and
// every counter. test_split.py compares it between source revisions and
// between plans. Cache contents and timing are a small fixed model, not gem5.
#include "../np_ext/brain_path.hh"
#include "../np_ext/online_feedback.hh"
#include <cinttypes>
#include <cstdio>
#include <queue>
#include <unordered_map>

namespace {
using namespace m9;
using W=Word;

struct Rng {
    W s;
    W next(){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
};

// An instruction at retirement. Zero width is not a load.
struct Step {
    W pc=0,va=0,value=0;
    unsigned width=0;
    int dep=-1;       // earlier step whose value forms this address
    int reg=-1;       // integer destination
    int cmp[2]={-1,-1};
};

struct Model : Port {
    static constexpr W Fill=80, Hit=3, Lines=2048;
    struct Line {W ready=0; bool marked=false; unsigned source=0;};
    std::unordered_map<W,W> word;       // aligned eight-byte contents
    std::unordered_map<W,Line> cache;   // by line address
    std::deque<W> order;
    std::multimap<W,W> fills;
    W now=1, wakeAt=Never, traced=14695981039346656037ull, traces=0, relations=0;
    void fold(W x){traced=(traced^x)*1099511628211ull;}
    W get(W addr)const{
        auto it=word.find(addr&~W(7));
        return it==word.end()?0:it->second;
    }
    void insert(W pa,W ready,bool marked,unsigned source){
        if(!cache.count(pa)){
            order.push_back(pa);
            if(order.size()>Lines){cache.erase(order.front());order.pop_front();}
        }
        cache[pa]={ready,marked,source};
        fills.emplace(ready,pa);
    }
    State probe(W pa) override{
        auto it=cache.find(line(pa));
        if(it==cache.end())return State::Missing;
        return it->second.ready<=now?State::Resident:State::Pending;
    }
    Xlat translate(W va,W,W &pa) override{
        pa=va;
        // One page in eight takes the slow translation path.
        return ((va>>12)*2654435761u>>7)%8?Xlat::Hit:Xlat::Miss;
    }
    bool read(W pa,unsigned bytes,W &value) override{
        if(probe(pa)!=State::Resident || (bytes!=4 && bytes!=8))return false;
        value=get(pa)>>(8*(pa&7));
        if(bytes==4)value&=0xffffffffu;
        return true;
    }
    void wake(W when) override{wakeAt=std::min(wakeAt,std::max(when,now+1));}
    void packetReady(W when) override{wake(when);}
    void trace(unsigned stage,unsigned why,W id,W seq,W address,bool physical) override{
        ++traces;fold(now);fold(stage|(why<<8)|(W(physical)<<16));fold(id);fold(seq);fold(address);
    }
    void seen(const Relation &r) override{
        ++relations;fold(r.producer);fold(r.consumer);fold(r.base);fold(W(r.shift));fold(r.bytes);
    }
};

struct Program {
    std::vector<Step> steps;
    Model &m;
    Rng rng{88172645463325252ull};
    explicit Program(Model &model):m(model){}
    int load(W pc,W va,unsigned width,int dep=-1,int reg=-1){
        W v=m.get(va)>>(8*(va&7));
        if(width==4)v&=0xffffffffu;
        steps.push_back({pc,va,v,width,dep,reg,{-1,-1}});
        return int(steps.size())-1;
    }
    std::vector<W> shuffled(W base,unsigned n){
        std::vector<W> at(n);
        for(unsigned i=0;i<n;++i)at[i]=base+64*W(i);
        for(unsigned i=n-1;i;--i)std::swap(at[i],at[rng.next()%(i+1)]);
        return at;
    }
    // Each node is one line. key, pad, next.
    std::vector<W> list;
    unsigned cursor=0;
    void buildList(unsigned n){
        list=shuffled(0x10000000,n);
        for(unsigned i=0;i<n;++i){
            m.word[list[i]]=rng.next();
            m.word[list[i]+16]=list[(i+1)%n];
        }
    }
    int listTail=-1;
    void walk(unsigned nodes){
        for(unsigned i=0;i<nodes;++i){
            W node=list[cursor];
            cursor=(cursor+1)%list.size();
            load(0x401000,node,8,listTail);
            listTail=load(0x401008,node+16,8,listTail);
        }
    }
    // A complete binary trie. Bit d of the key selects the child at depth d.
    std::vector<W> trie,keys;
    unsigned levels=0,lookups=0;
    void buildTrie(unsigned depth,unsigned count){
        levels=depth;
        trie=shuffled(0x30000000,(1u<<(depth+1))-1);
        for(unsigned i=0;i+1<(1u<<depth);++i){
            m.word[trie[i]]=trie[2*i+1];
            m.word[trie[i]+8]=trie[2*i+2];
        }
        for(unsigned i=0;i<count;++i){
            keys.push_back(0x20000000+8*W(i));
            m.word[keys[i]]=rng.next();
        }
    }
    void query(){
        W at=keys[lookups++%keys.size()];
        int k=load(0x402000,at,8);
        W key=m.get(at),node=trie[0];
        unsigned index=0;
        int from=k;
        for(unsigned d=0;d<levels;++d){
            unsigned bit=(key>>d)&1;
            from=load(0x402010,node+8*bit,8,from);
            index=2*index+1+bit;
            node=trie[index];
        }
        load(0x402020,node,8,from);
    }
    // A balanced search tree. key, left, right.
    std::vector<W> tree,sorted;
    void buildTree(unsigned n){
        tree=shuffled(0x40000000,n);
        for(unsigned i=0;i<n;++i)sorted.push_back((W(i)+1)<<40|(rng.next()&0xffffff));
        place(0,n,0);
    }
    W place(unsigned lo,unsigned hi,unsigned id){
        if(lo>=hi)return 0;
        unsigned mid=(lo+hi)/2;
        W node=tree[mid];
        m.word[node]=sorted[mid];
        m.word[node+8]=place(lo,mid,id+1);
        m.word[node+16]=place(mid+1,hi,id+1);
        return node;
    }
    void search(){
        W key=sorted[rng.next()%sorted.size()]+(rng.next()&1);
        steps.push_back({0x403000,0,key,0,-1,3,{-1,-1}}); // The key reaches a register.
        W node=tree[tree.size()/2];
        int from=-1;
        while(node){
            int p=load(0x403010,node,8,from,5);
            Step c{0x403018};
            c.cmp[0]=3;c.cmp[1]=5;
            steps.push_back(c);
            W pivot=m.get(node);
            if(pivot==key)break;
            unsigned side=key>pivot?16:8;
            from=load(0x403020,node+side,8,p,6);
            node=m.get(node+side);
        }
    }
    // data[index[i]] with four-byte indices.
    W indexBase=0x50000000,dataBase=0x60000000;
    unsigned element=0,elements=0;
    void buildIndirect(unsigned n){
        elements=n;
        for(unsigned i=0;i<n;i+=2)
            m.word[indexBase+4*W(i)]=(rng.next()%(8*n))|(W(rng.next()%(8*n))<<32);
        for(unsigned i=0;i<8*n;++i)m.word[dataBase+8*W(i)]=rng.next();
    }
    void gather(unsigned n){
        for(unsigned i=0;i<n;++i){
            W at=indexBase+4*W(element++%elements);
            int p=load(0x404000,at,4);
            load(0x404008,dataBase+8*steps[p].value,8,p);
        }
    }
};

struct Run {
    Model m;
    Engine engine{{0,32,1,1,2},m};
    brain::Path path;
    online::FeedbackDirectory tags;
    FILE *out,*owners;
    Run(const std::string &plan,FILE *o,FILE *w):path(plan,engine),out(o),owners(w){}
    void pump(){
        // Completed fills first. A returning line can extend a proposal.
        while(!m.fills.empty() && m.fills.begin()->first<=m.now){
            W pa=m.fills.begin()->second;
            m.fills.erase(m.fills.begin());
            auto it=m.cache.find(pa);
            if(it==m.cache.end() || it->second.ready>m.now)continue;
            tags.fill(2,pa,it->second.source);
            if(path.relayAt(2)){
                uint8_t data[64];
                for(unsigned i=0;i<8;++i){
                    W v=m.get(pa+8*i);
                    std::memcpy(data+8*i,&v,8);
                }
                path.response(m.now,pa,data,0,2);
            }
        }
        if(m.wakeAt<=m.now){
            m.wakeAt=Never;
            path.tick(m.now);
            engine.tick(m.now);
        }
        // One packet per cycle, as at the cache's prefetch port.
        if(engine.ready()<=m.now){
            Request r{};
            if(engine.pop(m.now,r)){
                m.insert(r.pa,m.now+Model::Fill,true,online::FeedbackDirectory::Learned);
                tags.issue(2,r.pa,online::FeedbackDirectory::Learned);
                path.issued(m.now,r);
                std::fprintf(out,"R %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIx64 " %" PRIu64
                             " %u %u %" PRIx64 " %d %u\n",m.now,r.id,r.seq,r.pa,r.rel,r.hop,
                             r.source,r.va,int(r.terminal),r.follow);
#ifdef SPLIT_OWNER
                if(owners)std::fprintf(owners,"%" PRIx64 " %u %u\n",r.va,r.source,r.owner);
#endif
            }
            if(engine.occupancy())m.wake(std::max(m.now+1,engine.ready()));
        }
    }
    void play(const std::vector<Step> &steps,size_t warm){
        struct Flight {W issue=0,done=0; bool sent=false;};
        std::vector<Flight> f(steps.size());
        size_t head=0;
        const size_t window=48;
        std::multimap<W,size_t> completions;
        W lastCommit=0;
        while(head<steps.size()){
            pump();
            // Demand accesses whose address is known.
            for(size_t i=head;i<std::min(steps.size(),head+window);++i){
                const auto &s=steps[i];
                if(f[i].sent)continue;
                if(!s.width){f[i].sent=true;f[i].done=m.now;continue;}
                if(s.dep>=0 && (!f[s.dep].sent || !f[s.dep].done || f[s.dep].done>=m.now))continue;
                W seq=i+1,pa=line(s.va);
                auto state=m.probe(pa);
                bool miss=state!=State::Resident,marked=false;
                W done=m.now+Model::Hit;
                if(state==State::Missing){
                    m.insert(pa,m.now+Model::Fill,false,0);
                    done=m.now+Model::Fill+1;
                }else if(state==State::Pending){
                    done=m.cache[pa].ready+1;
                }else{
                    marked=m.cache[pa].marked;
                    m.cache[pa].marked=false;
                }
                path.request(m.now,seq,s.pc,s.va,pa,s.width,miss);
                auto result=tags.observe(2,pa,miss,true,true,marked);
                if(result.flags)path.mark(seq,result.flags);
                if(result.rescued)path.used(pa,seq);
                f[i]={m.now,done,true};
                completions.emplace(done,i);
            }
            while(!completions.empty() && completions.begin()->first<=m.now){
                size_t i=completions.begin()->second;
                completions.erase(completions.begin());
                const auto &s=steps[i];
                path.complete(i+1,m.now);
                path.returned(m.now,i+1,s.pc,s.va,s.width);
                engine.complete(m.now,s.pc,s.va,s.va,s.value,s.width,i+1);
            }
            // One retirement per cycle, in program order.
            if(f[head].sent && f[head].done && f[head].done<m.now && lastCommit<m.now){
                const auto &s=steps[head];
                if(head==warm)path.reset();
                if(path.watchesComparisons()){
                    if(s.cmp[0]>=0)path.observeComparison(m.now,s.pc,s.cmp[0],s.cmp[1]);
                    if(s.reg>=0)path.observeInteger(head+1,s.reg,s.value,s.width!=0);
                }
                if(s.width){
                    engine.commit(m.now,s.pc,s.va,s.value,s.width);
                    path.pressureSample(false);
                    path.commit(m.now,head+1,s.pc,s.va,s.value,s.width,f[head].issue);
                }
                path.retired(m.now);
                lastCommit=m.now;
                ++head;
            }
            // Jump to the next cycle in which anything can change.
            W next=m.now+1;
            if(head<steps.size() && !(f[head].sent && f[head].done)){
                W soon=Never;
                if(!completions.empty())soon=completions.begin()->first;
                if(!m.fills.empty())soon=std::min(soon,m.fills.begin()->first);
                soon=std::min(soon,m.wakeAt);
                if(engine.occupancy())soon=std::min(soon,engine.ready());
                bool waiting=false;
                for(size_t i=head;i<std::min(steps.size(),head+window);++i)
                    if(!f[i].sent && (steps[i].dep<0 || (f[steps[i].dep].sent &&
                       f[steps[i].dep].done && f[steps[i].dep].done<=m.now)))waiting=true;
                if(!waiting && soon!=Never && soon>next)next=soon;
            }
            m.now=next;
        }
    }
};
}

int main(int argc,char **argv){
    if(argc<4){std::fprintf(stderr,"plan mix log [owners]\n");return 2;}
    const std::string mix=argv[2];
    FILE *out=std::fopen(argv[3],"w");
    FILE *owners=argc>4?std::fopen(argv[4],"w"):nullptr;
    Run run(argv[1],out,owners);
    Program p(run.m);
    p.buildList(6000);
    p.buildTrie(9,4096);
    p.buildTree(2047);
    p.buildIndirect(8192);
    // Interleave at the grain named by the mix. Every structure repeats.
    const unsigned rounds=mix=="fine"?5200:mix=="list"?2600:260;
    for(unsigned r=0;r<rounds;++r){
        if(mix=="fine"){
            p.query();p.walk(3);p.search();p.gather(2);
        }else if(mix=="list"){
            p.walk(12);
        }else{
            for(unsigned i=0;i<20;++i)p.query();
            p.walk(60);
            for(unsigned i=0;i<20;++i)p.search();
            p.gather(40);
        }
    }
    run.play(p.steps,p.steps.size()/8);
    std::map<std::string,W> fields;
    run.path.report(fields);
    for(const auto &[k,v]:fields)std::fprintf(out,"C %s %" PRIu64 "\n",k.c_str(),v);
    const auto &s=run.engine.stats;
    std::fprintf(out,"E steps %zu cycles %" PRIu64 " traces %" PRIu64 " hash %" PRIx64
                 " relations %" PRIu64 "\n",p.steps.size(),run.m.now,run.m.traces,run.m.traced,
                 run.m.relations);
    std::fprintf(out,"E probes %" PRIu64 " present %" PRIu64 " inflight %" PRIu64 " duplicates %"
                 PRIu64 " expired %" PRIu64 " reads %" PRIu64 " xlat_misses %" PRIu64 " issue_full %"
                 PRIu64 " jobs_full %" PRIu64 "\n",s.probes,s.present,s.inflight,s.duplicates,
                 s.expired,s.reads,s.xlat_misses,s.issue_full,s.jobs_full);
    std::fclose(out);
    if(owners)std::fclose(owners);
    return 0;
}

// End-to-end event checks for the learned path. No gem5, trace or oracle.
#include "../np_ext/online_path.hh"

#include <cassert>
#include <iostream>
#include <vector>

namespace {
using namespace m9;
constexpr Word Producer=0x4010, Consumer=0x4080;
constexpr Word Index=0x400000, Values=0x1200000;
constexpr Word phys(Word va){return 0x80000000+va;}
constexpr Word offset=12;
constexpr Word stride=8;
constexpr Word root=Index+(2+4)*stride;
constexpr Word payload=0x24003c;
constexpr Word GateMac=21*4+4*2;

struct Mock : Port {
    Word now=2000;
    std::map<Word,State> states;
    std::map<Word,Word> data;
    struct Event {Word at,addr;};
    std::vector<Event> translations,reads;
    Word next=Never;

    State probe(Word pa) override {
        assert(pa==line(pa));
        auto it=states.find(pa);
        return it==states.end()?State::Missing:it->second;
    }
    Xlat translate(Word va,Word,Word &pa) override {
        translations.push_back({now,va});
        pa=phys(va);
        return Xlat::Hit;
    }
    bool read(Word pa,unsigned bytes,Word &value) override {
        assert(bytes==8);
        if(probe(line(pa))!=State::Resident || !data.count(pa))return false;
        reads.push_back({now,pa});
        value=data.at(pa);
        return true;
    }
    void wake(Word t) override {
        assert(t>now);
        next=std::min(next,t);
    }
    void packetReady(Word t) override {assert(t>=now);}
    void trace(unsigned,unsigned,Word,Word,Word,bool) override {}
    void seen(const Relation &) override {assert(false);}
};

struct Rig {
    Mock p;
    Engine engine{{0,32,1,1,2},p};
    online::Path path;
    Word seq=0;
    explicit Rig(const std::string &config):path(config,engine){}
    void advance(unsigned n){
        // Mirror NpM9::wake and its single pending event. A missing wake
        // must stall a test instead of being hidden by per-cycle polling.
        Word end=p.now+n;
        while(p.next<=end) {
            p.now=p.next;
            p.next=Never;
            path.tick(p.now);
            engine.tick(p.now);
        }
        p.now=end;
    }
    void load(Word pc,Word va,Word value,unsigned bytes){
        ++seq;
        path.complete(seq,p.now-1);
        path.commit(p.now,seq,pc,va,value,bytes,p.now-4);
    }
    Word count(const std::string &key){
        std::map<std::string,Word> fields;
        path.report(fields);
        return fields["learned_"+key];
    }
    void train(){
        // Two distinct observed pairs. The third producer is the first
        // supported trigger. Never inject an edge or a future pointer.
        for(unsigned i=0;i<2;++i){
            Word target=Values+i*4096;
            load(Producer,Index+i*stride,target,8);
            advance(16);
            load(Consumer,target+offset,0,4);
            advance(16);
        }
        assert(p.translations.empty() && !engine.pendingJobs());
        assert(count("b_evaluated")==0 && count("a_evaluated")==0);
        // Two 8x1 keys, two 8x1 queries, plus 2 and 3 dot products.
        assert(count("macs")==2*8+2*8+2+3);
        assert(count("busy")==6);
    }
    void trigger(){
        load(Producer,Index+2*stride,Values+2*4096,8);
        assert(count("b_evaluated")==1 && count("a_evaluated")==0);
        assert(count("local_plans")==0);
    }
    Request issue(Word expected){
        Request r{};
        assert(engine.pop(p.now,r));
        assert(r.seq==expected && r.ready<=p.now && r.expires>=p.now);
        path.issued(p.now,r);
        p.states[r.pa]=State::Pending;
        return r;
    }
};

void delayedRead(const std::string &config,Word returned) {
    Rig r(config);
    r.train();
    r.path.reset(); // Reset counters at the ROI boundary, retaining relation state.
    Word start=r.p.now;
    r.trigger();
    Word owner=r.seq;
    assert(!r.count("b_allowed") && !r.count("root_plans"));
    assert(!r.engine.pendingJobs());
    // One key projection, two lookup cycles and six indicator cycles.
    assert(r.p.next==start+9);
    r.advance(3);
    // Another load retires before the score returns. The owner must remain
    // the original producer, even though the global ordinal has advanced.
    r.load(Consumer,0x3900000,0,4);
    r.advance(5);
    assert(!r.count("b_allowed") && !r.engine.pendingJobs());
    r.advance(1);
    assert(r.count("b_allowed")==1 && r.count("root_plans")==1);
    assert(r.count("macs")==8+GateMac && r.count("busy")==1+4);
    r.advance(1);
    assert(r.p.translations.empty());
    r.advance(4);
    auto first=r.issue(owner);
    assert(first.source==PointerPlan && first.pa==line(phys(root)) && first.hop==0);
    assert(r.p.translations.size()==1 && r.p.translations[0].addr==root);
    assert(r.p.translations[0].at==start+11);
    r.advance(44); // Pending root: repeated probes cannot synthesize a child.
    assert(r.engine.stats.retries>0 && r.p.reads.empty());
    assert(r.p.translations.size()==1 && !r.engine.occupancy());
    r.p.states[first.pa]=State::Resident;
    r.advance(35); // The tag is present but the data port still refuses reads.
    assert(r.engine.stats.read_attempts>0 && r.p.reads.empty());
    assert(r.p.translations.size()==1 && !r.engine.occupancy());
    Word install=r.p.now;
    r.p.data[phys(root)]=returned;
    r.advance(32);
    assert(r.p.reads.size()==1 && r.p.reads.front().addr==phys(root));
    assert(r.p.reads.front().at>install);
    assert(r.count("roots_sent")==1 && r.count("children_sent")==0);
    if(!returned) {
        assert(r.p.translations.size()==1 && !r.engine.occupancy());
    }else{
        assert(r.p.translations.size()==2);
        assert(r.p.translations[1].at>r.p.reads.front().at);
        assert(r.p.translations[1].addr==returned+offset);
        auto child=r.issue(owner);
        assert(child.source==ChildPlan && child.hop==1);
        assert(child.pa==line(phys(returned+offset)));
        assert(r.count("children_sent")==1 && r.count("b_evaluated")==1);
        r.path.used(child.pa,101);
        r.path.used(child.pa,102);
        assert(r.count("use_child")==1);
    }
    assert(r.count("macs")==8+GateMac);
    assert(!r.engine.pendingJobs() && !r.engine.occupancy());
}

void deny(const std::string &config){
    Rig r(config);
    r.train();
    r.path.reset();
    r.trigger();
    r.advance(1100);
    assert(r.count("macs")==8+GateMac && r.count("busy")==5);
    assert(!r.count("b_allowed") && !r.count("root_plans"));
    assert(!r.engine.pendingJobs() && !r.engine.occupancy());
    assert(r.p.translations.empty() && r.p.reads.empty());
}

void local(const std::string &config,bool allow){
    Rig r(config);
    r.load(Consumer,Values,0,4);
    assert(r.count("a_evaluated")==1 && !r.count("a_allowed"));
    r.advance(7);
    assert(r.count("macs")==GateMac && !r.count("local_plans"));
    r.advance(1);
    assert(r.count("a_allowed")==allow);
    assert(r.count("b_evaluated")==0);
    assert(r.count("macs")==GateMac+(allow?8:0));
    assert(r.count("busy")==4+(allow?2:0));
    r.advance(4);
    assert(r.p.translations.empty());
    r.advance(8);
    if(allow) {
        auto issued=r.issue(r.seq);
        assert(issued.source==LocalPlan && issued.pa==phys(Values+64));
        assert(r.count("local_sent")==1 && r.count("root_plans")==0);
    }else assert(r.p.translations.empty() && !r.engine.occupancy());
}

void fragmentFeedback(const std::string &config){
    for(Word parity:{0,1}){
        Rig r(config);
        Word base=Values+64*parity;
        r.load(Consumer,base,0,4);
        r.advance(32);
        assert(!r.engine.occupancy());
        r.path.mark(r.seq+1,1|(16u<<(((base+64)>>6)&1)));
        r.load(Consumer,base+64,0,4);
        r.advance(32);
        assert(!r.engine.occupancy());
        r.load(Consumer,base+128,0,4);
        r.advance(32);
        auto q=r.issue(r.seq);
        assert(q.source==LocalPlan && q.pa==phys(base+192));
    }
}

void saturated(const std::string &denyA){
    Rig r(denyA);
    for(int i=0;i<11;++i)r.load(Consumer,Values,0,4);
    assert(r.count("a_evaluated")==8 && r.count("macs")==8*GateMac);
    assert(r.count("queue_drops")==3 && r.count("history_drops")==3);
    assert(!r.engine.pendingJobs() && !r.engine.occupancy());
}
// Exercise every exported image with the same dynamic producer/consumer stream.
// A candidate may abstain, but disabled paths may never reserve an inference.
void image(const std::string &config){
    online::Model model(config);
    Rig r(config);
    for(unsigned i=0;i<16;++i){
        Word target=Values+i*4096;
        r.load(Producer,Index+i*stride,target,8);
        r.advance(32);
        r.path.mark(r.seq+1,1 | (16u<<(((target+offset)>>6)&1)));
        r.load(Consumer,target+offset,0,4);
        r.advance(32);
    }
    assert(r.count("macs")>0);
    if(model.local=="off")assert(!r.count("a_evaluated") && !r.count("local_plans"));
    else assert(r.count("a_evaluated")>0);
    if(model.keys=="off")assert(!r.count("b_evaluated") && !r.count("root_plans"));
    if(model.b.risk>255 || model.b.utility>255)assert(!r.count("root_plans"));
    assert(r.p.reads.empty());
}
} // namespace

int main(int argc,char **argv){
    assert(argc>=7);
    delayedRead(argv[1],payload);
    delayedRead(argv[1],payload+0x5000);
    delayedRead(argv[1],0);
    deny(argv[2]);
    deny(argv[3]);
    local(argv[4],true);
    local(argv[5],false);
    saturated(argv[5]);
    fragmentFeedback(argv[6]);
    for(int i=7;i<argc;++i)image(argv[i]);
    std::cout<<"Checked "<<argc-7<<" exported configurations\n";
    std::cout<<"PASS learned gate, delayed pointer read, child address, local branch and MAC charging\n";
}

// Event tests for a learned gate, a newly discovered affine dependency and
// the two-stage data return. No access to the true future consumer address.
#include "../np_ext/brain_path.hh"
#include "../np_ext/brain_outcomes.hh"
#include <cassert>
#include <vector>

namespace {
using namespace m9;
using V=std::vector<Word>;

struct Memory : Port {
    Word now=1000, next=Never;
    V reads,translations;
    std::map<Word,Word> data;
    State probe(Word pa) override {
        for(auto [addr,value]:data)if(line(addr)==pa)return State::Resident;
        return State::Missing;
    }
    Xlat translate(Word va,Word,Word &pa) override{
        translations.push_back(va);
        pa=va;return Xlat::Hit;
    }
    bool read(Word addr,unsigned n,Word &v) override {
        assert(n==4 || n==8);
        assert(data.count(addr));
        reads.push_back(addr);v=data.at(addr);return true;
    }
    void wake(Word when) override {assert(when>now);next=std::min(next,when);}
    void packetReady(Word when) override {assert(when>now);}
    void trace(unsigned,unsigned,Word,Word,Word,bool) override {}
    void seen(const Relation &) override {assert(false);}
};
struct Fixture {
    Memory mem;
    Engine engine{{0,32,1,1,2},mem};
    brain::Path path;
    Word seq=0;
    explicit Fixture(const std::string &file):path(file,engine){}
    void step(unsigned cycles){
        Word end=mem.now+cycles;
        while(mem.next<=end){
            mem.now=mem.next;mem.next=Never;
            path.tick(mem.now);
            engine.tick(mem.now);
        }
        mem.now=end;
    }
    void load(Word pc,Word va,Word v){
        path.complete(++seq,mem.now-1);
        path.commit(mem.now,seq,pc,va,v,4,mem.now-6);
    }
    Word get(std::string s){
        std::map<std::string,Word> fields;
        path.report(fields);
        return fields["learned_"+s];
    }
};
constexpr Word root=0x100000, base=0x400000;
void checkLinkedRoute(const std::string &config,bool allow){
    Fixture r(config);
    for(Word i=0;i<3;i++){
        Word id=5+i*19;
        r.load(0x4125,root+4*i,id); r.step(24);
        r.load(0x4373,base+4*id,0); r.step(24);
    }
    assert(r.mem.translations.empty());
    assert(r.get("edges")==0 && r.get("chosen")>=2);
    Word predicted=root+4*(3+8);
    r.mem.data[predicted]=123;
    r.load(0x4125,root+12,99);
    r.step(3);
    assert(!r.get("root_plans"));
    r.step(24);
    assert(r.get("edges")==1 && r.get("evaluated")==1);
    if(!allow){
        assert(!r.get("root_plans") && r.mem.translations.empty());
        return;
    }
    assert(r.get("root_plans")==1 && r.get("scaled_plans")==1);
    assert((r.mem.translations==V{predicted,base+4*123}));
    r.mem.data[predicted+4]=847;
    r.mem.data[predicted+8]=471;
    r.load(0x4125,root+16,110);r.step(12);
    assert(r.get("reused")==1);
    r.step(140);
    r.load(0x4125,root+20,130);r.step(32);
    assert(r.get("evaluated")==2);
}
void cachedReturn(bool allow){
    Fixture r(allow?"early_yes":"early_no");
    for(Word i=0;i<3;i++){
        Word id=5+i*19;
        r.load(0x4125,root+4*i,id);r.step(24);
        r.load(0x4373,base+4*id,0);r.step(24);
    }
    const Word pc=0x4125,predicted=root+4*(3+8);
    r.mem.data[predicted]=123;
    r.mem.data[predicted+4]=847;
    r.load(pc,root+12,99);
    auto complete=[&](Word seq,Word ip,Word addr){
        r.path.complete(seq,r.mem.now);
        r.path.returned(r.mem.now,seq,ip,addr,4);
    };
    complete(40,pc,root+16); // Gate score still pending.
    assert(!r.get("return_plans"));
    r.step(36);
    complete(41,pc+1,root+16);
    r.step(2);
    assert(!r.get("return_plans"));
    r.path.mark(42,1);
    complete(42,pc,root+16); // Current need differs.
    r.step(2);
    assert(!r.get("return_plans"));
    complete(++r.seq,pc,root+16);
    complete(43,pc,root+20);
    assert(r.get("return_busy")==1 && r.get("return_plans")==Word(allow));
    r.step(1);
    assert(r.mem.reads.size()==Word(allow));
    r.step(44);
    if(allow)assert((r.mem.translations==V{predicted,base+4*123,predicted+4,base+4*847}));
    else assert(r.mem.translations.empty());
    r.path.commit(r.mem.now,r.seq,pc,root+16,110,4,r.mem.now-48);
    r.step(155);
    complete(44,pc,root+20); // Previous grant expired.
    assert(r.get("return_plans")==Word(allow));
    assert(r.get("root_plans")==2*Word(allow));
    assert(r.get("return_skip")==Word(allow));
}
void producerPosition(bool onReturn){
    Fixture r(onReturn?"position_return":"position");
    for(Word i=0;i<3;i++){
        Word id=5+i*19;
        r.load(0x4125,root+4*i,id);r.step(24);
        r.load(0x4373,base+4*id,0);r.step(24);
    }
    const Word first=root+4*(3+16),pending=root+4*(4+8);
    r.mem.data[first]=123;
    r.mem.data[pending]=847;
    r.mem.data[first+8]=471;
    r.load(0x4125,root+12,99);r.step(12);
    assert(r.get("pos_fresh")==1 && r.get("pos_cycles")==32);
    assert(r.get("pos_macs")==66 && r.mem.translations.empty());
    r.path.returned(r.mem.now,r.seq+1,0x4125,root+16,4);
    assert(!r.get("return_position") && r.get("return_wait_position")==Word(onReturn));
    r.load(0x4125,root+16,110);r.step(8);
    assert(r.get("pos_pending")==1 && r.get("pos_fallback")==1);
    assert(!r.mem.translations.empty() && r.mem.translations[0]==pending);
    r.step(54);
    r.path.returned(r.mem.now,r.seq+1,0x4125,root+20,4);
    assert(r.get("return_position")==Word(onReturn));
    r.load(0x4125,root+20,130);r.step(34);
    assert(r.get("return_skip")==Word(onReturn));
    assert(r.get("pos_queries")==3 && r.get("pos_reused")==1);
    assert(r.get("pos_steps")==40 && r.get("pos_shift")==2);
    assert((r.mem.reads==V{pending,first,first+8}));
    // The reported child always comes from the selected field's returned value.
    assert(r.mem.translations.back()==base+4*471);
}
void spatial(){
    brain_c::C c;
    c.spatialRange(32);
    auto observe=[&](unsigned t,unsigned line,unsigned flags,bool rescued=false){
        c.observe(t,1,line*64,4,9,flags,rescued,{});
    };
    observe(0,100,0);
    observe(5,102,1);
    observe(8,101,1);
    assert(c.witnesses(1)==0); // the gap at 5 is not yet visible
    observe(9,230,1);
    assert(c.witnesses(1)==1 && c.witnesses(33)==0);
    observe(15,231,0,true);
    observe(23,232,0);
    assert(c.witnesses(1)==2); // neither a backward nor a distant jump counts
    for(unsigned i=0;i<9;++i)observe(30+i*5,240+i,0);
    assert(!c.witnesses(1));
}
void sharedRoot(const std::string &config,bool allow){
    Fixture r(config);
    for(Word i=0;i<3;i++){
        Word id=5+i*19;
        r.load(0x4125,root+4*i,id); r.step(24);
        r.path.retired(r.mem.now-1);
        r.load(0x4373,base+4*id,0); r.step(24);
        r.path.retired(r.mem.now-6);
        r.load(0x4499,2*base+8*id,0); r.step(24);
    }
    bool fast=config.find("pre_")==0;
    bool scheduled=config.find("schedule_")==0 || fast;
    Word predicted=root+4*(3+(scheduled?64:8));
    r.mem.data[predicted]=123;
    r.load(0x4125,root+12,99);
    r.step(96);
    assert(r.get("list_eligible")==1 && r.get("list_scored")==1);
    if(!allow){
        assert(!r.get("list_granted") && r.mem.translations.empty());
        return;
    }
    if(config=="child"){
        assert(r.get("authorized_links")==2 && r.get("child_queries")==2);
        assert(r.get("child_denied")==1 && r.get("mask_drop")==1);
        assert(r.get("mask_keep")==1 && r.get("child_macs")==4);
        assert((r.mem.reads==V{predicted}));
        assert((r.mem.translations==V{predicted,2*base+8*123}));
        return;
    }
    assert(r.get("authorized_links")==2 && r.get("list_children")==1);
    assert((r.mem.reads==V{predicted}));
    if(config=="pressure")assert(r.get("sched_relax_commit")==1);
    if(scheduled){
        assert(r.get("sched_child_link_first")==2);
        assert(r.get("sched_child_link_launch_retry")==!fast);
        assert(r.get("sched_child_link_wait_cycles")==Word(fast?0:4));
    }
    if(fast || config=="schedule_2" || config=="schedule_4"){
        assert(r.get("sched_reversed")==1);
        assert((r.mem.translations==V{predicted,2*base+8*123,base+4*123}));
    }else assert((r.mem.translations==V{predicted,base+4*123,2*base+8*123}));
}
void pressureGate(){
    Fixture r("relax");
    for(unsigned i=0;i<256;i++){
        r.path.pressureSample(true);
        r.load(1,root,0);
        r.step(4);
    }
    assert(r.get("pressure_queries")==1 && r.get("pressure_open")==1);
    assert(r.get("pressure_macs")==9 && r.get("mac_indicator")==9);
    ::route::Pressure gate;
    gate.configure(4,"pressure_head");
    std::map<std::string,Word> count;
    for(unsigned t=0;t<2048;t++){
        gate.limited=t<1024;
        gate.observe(t,0,0,false,0,false,[=](unsigned mac,unsigned ii,unsigned latency){
            assert(mac==9 && ii==2);
            return t+latency;
        },count);
        assert(gate.grant(t)==(t>1030));
    }
    assert(gate.grant(2054) && !gate.grant(2055));
    assert(count["pressure_open"]==1 && count["pressure_queries"]==2);
}
void localGate(){
    Fixture r("local");
    r.load(1,root,0);
    r.step(3);
    assert(r.get("local_queries")==1 && r.get("a_evaluated")==0);
    r.step(8);
    assert(r.get("local_ready")==1 && r.get("a_evaluated")==1);
    assert(r.get("a_suppressed")==1 && r.mem.translations.empty());
    brain_c::C c;
    c.observe(1,1,root,4,2,0,true,{},true);
    c.observe(4,2,root,4,2,0,false,{});
    assert(c.linkedUses(1)==0);
    c.observe(5,3,root,4,2,0,false,{});
    assert(c.linkedUses(1)==1);
}

void declinedObservation(unsigned mode){
    Fixture r("watch"+std::to_string(mode));
    r.load(1,root,0);
    r.step(7);
    assert(!r.get("observed_declines") && !r.get("declines_ready"));
    r.step(1);
    assert(r.get("declines_ready")==1 && r.get("observed_declines")==unsigned(mode!=4));
    assert(!r.get("a_evaluated") && r.mem.translations.empty());
    r.step(60);
    r.path.mark(2,17);
    r.path.complete(2,r.mem.now-1);
    r.load(1,root+64,0);
    r.step(28);
    assert(!r.get("a_evaluated"));
    r.load(1,root+128,0);
    r.step(28);
    assert(r.get("a_evaluated")==unsigned(mode!=4));
    assert(r.mem.translations.empty());
}

void chain(const std::string &config){
    Fixture r(config);
    Relation first{1,2,base,4,2},second{2,3,root,8,-6};
    Word indirect=base+4*777;
    r.mem.data[root]=777+(1ULL<<32);
    r.mem.data[indirect]=511;
    assert(r.engine.predictChain(1000,1001,1,root,1,first,second));
    r.step(64);
    assert((r.mem.reads==V{root,indirect}));
    assert((r.mem.translations==V{root,indirect,root+56}));
    r.mem.data.clear();r.mem.translations.clear();
    assert(r.engine.predictChain(r.mem.now,r.mem.now+1,1,root+4096,2,first,second));
    r.step(1100);
    assert((r.mem.translations==V{root+4096}));
}
void logOutcomes(){
    brain::Outcomes out(".");
    out.access(2,2,10,64,4,false,false,false);
    out.access(1,1,11,128,4,false,false,true);
    out.access(2,4,14,64,0,true,false,false);
    out.access(1,1,15,128,5,false,false,true);
    out.access(2,2,15,128,6,false,false,false);
    out.access(2,4,16,128,0,false,false,false);
    for(int i=4;i<=7;i++)out.commit(1,2,i,(i-4)*64);
    out.finish();
    std::ifstream levels("ml_levels.bin",std::ios::binary);
    for(int want:{0,4,8,12})assert(levels.get()==want);
    assert(levels.get()==EOF);
    std::ifstream in("outcomes.bin",std::ios::binary);
    for(int want:{1,0,2,3}){
        in.ignore(16);assert(in.get()==want);
    }
    assert(in.get()==EOF);
}
}
int main(){
    checkLinkedRoute("yes",true);checkLinkedRoute("no",false);
    cachedReturn(true);cachedReturn(false);
    for(unsigned n:{0,8,16,32,33}){
        bool accepted=true;
        try {
            Fixture f("fifo_"+std::to_string(n));
            for(unsigned i=0;i<=n;i++){
                assert(f.engine.predict(f.mem.now,f.mem.now+1,1,root+64*i,i+1,false));
                f.step(16);
            }
            assert(f.engine.occupancy()==n && f.engine.stats.issue_full==1);
        } catch(const std::runtime_error &) {accepted=false;}
        assert(accepted==(n>0 && n<=Engine::packetCapacity()));
    }
    producerPosition(false);producerPosition(true);spatial();sharedRoot("list_yes",true);sharedRoot("list_no",false);
    sharedRoot("child",true);localGate();
    for(unsigned i=0;i<5;i++)sharedRoot("schedule_"+std::to_string(i),true);
    sharedRoot("pressure",true);pressureGate();
    for(unsigned i=0;i<3;i++)sharedRoot("pre_"+std::to_string(i),true);
    for(unsigned mode:{2,3,4})declinedObservation(mode);
    Fixture temporal("temporal");
    temporal.load(1,root,0);
    temporal.step(48);
    assert(temporal.get("a_evaluated")==1 && temporal.get("mac_a")==51);
    assert(temporal.get("temporal_writes")==1 && temporal.get("a_suppressed")==1);
    assert(temporal.mem.translations.empty());
    chain("yes");logOutcomes();
}

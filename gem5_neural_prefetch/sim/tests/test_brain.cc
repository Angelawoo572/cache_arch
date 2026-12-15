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
void route(const std::string &config,bool allow){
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
        r.load(0x4373,base+4*id,0); r.step(24);
        r.load(0x4499,2*base+8*id,0); r.step(24);
    }
    Word predicted=root+4*(3+8);
    r.mem.data[predicted]=123;
    r.load(0x4125,root+12,99);
    r.step(96);
    assert(r.get("list_eligible")==1 && r.get("list_scored")==1);
    if(!allow){
        assert(!r.get("list_granted") && r.mem.translations.empty());
        return;
    }
    assert(r.get("authorized_links")==2 && r.get("list_children")==1);
    assert((r.mem.reads==V{predicted}));
    assert((r.mem.translations==V{predicted,base+4*123,2*base+8*123}));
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
    route("yes",true);route("no",false);
    spatial();sharedRoot("list_yes",true);sharedRoot("list_no",false);
    chain("yes");logOutcomes();
}

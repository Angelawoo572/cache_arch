// Path A. A key steers a walk down a tree.
// A regular stream supplies a future key, or a retired scalar comparison
// supplies the current one. Every next node is a field of a line the walk
// has just read. No node address survives a lookup, apart from the root
// and the subtree entries the comparison walk has observed.
#pragma once
#include "path_shared.hh"
#include "query_path.hh"
#include "bst_path.hh"

namespace brain {
class TreePath {
    Shared common;
    m9::Issuer port;
    // The lead choice is a gate. The field selector and the subtree ranker
    // produce addresses and are charged to A.
    auto lanes(){
        return [this](U now,unsigned mac,unsigned cycles,bool gate)->U{
            I done=common.reserve(common.time(now),mac,cycles,cycles,
                                  gate?"mac_indicator":"mac_a");
            return done==UINT32_MAX?U(0):common.base+done;
        };
    }
  public:
    qwalk::Walker query;
    cmpwalk::Walker cmp;
    explicit TreePath(Shared s):common(std::move(s)),port{common.engine,m9::TreeOwner}{}
    TreePath(const TreePath &)=delete;
    // Plan words owned by this path. False leaves the word to the caller.
    bool configure(const std::string &word,std::istream &f){
        if(word=="compactA"){
            if(!query.active())throw std::runtime_error("compactA needs query field port");
            cmp.loadCompact(f);
            return true;
        }
        if(word=="compareA"){
            if(!query.active())throw std::runtime_error("compareA needs query field port");
            cmp.load(f);
            return true;
        }
        if(word=="queryA" || word=="queryReuse" || word=="queryBitReuse"){
            query.load(f,word!="queryA",word=="queryBitReuse");
            common.engine.queryResult=[this](U now,unsigned token,U value){
                if(token>>31)cmp.result(now,~token,value,port,common.count);
                else query.result(now,token,value,port,common.count,lanes());
            };
            return true;
        }
        return false;
    }
    // Key walks that still hold a slot. The joint path lets a walk in
    // progress keep the MAC unit ahead of path C.
    unsigned live(U now)const{
        unsigned n=0;
        for(const auto &w:query.walks)
            n+=w.until && w.until>=now;
        return n;
    }
    void tick(U now){
        if(query.active())query.tick(now,port,common.count,lanes());
    }
    bool watchesComparisons()const{return cmp.active();}
    void observeInteger(U seq,unsigned tag,U value,bool memory){
        cmp.writeReg(seq,tag,value,memory);
    }
    void observeComparison(U now,U pc,unsigned a,unsigned b){
        cmp.compare(now,pc,a,b,port,common.count,lanes());
    }
    void commit(U now,U seq,U pc,U va,U value,unsigned width,I service){
        if(!width)return;
        if(cmp.active())cmp.state.load(seq,va,value,width,service);
        if(query.active()){
            query.queue(now,seq,pc,va,value,width,service,common.count);
            if(!query.updates.empty())
                common.engine.wakePlan(std::max(now+1,query.updates.front().due));
        }
    }
};
} // namespace brain

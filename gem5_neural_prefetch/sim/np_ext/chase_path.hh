// Path C. Pointer chasing with no key.
// Retired loads record the order of line visits. A later miss on a remembered
// line proposes lines several visits ahead, and a pointer field of a returned
// line can extend the proposal. Nothing here reads a line before it returns.
#pragma once
#include "path_shared.hh"
#include "tline_path.hh"
#include "../../analysis/path_memory.hh"
#include "../../analysis/relay.hh"
#include "../../analysis/retain_models.hh"
#include "../../analysis/retain_memo.hh"
#include <cstring>

namespace brain {
class ChasePath {
  public:
    static constexpr I Lookup=2; // Same table read as the joint path.
  private:
    Shared common;
    m9::Issuer port;
    std::map<std::string,U> &count;
    unsigned gateLayout=0;
    successor::Input gateInput(const pathmem::Snapshot &q)const{
        auto x=q.features[0];
        if(gateLayout){
            // Historical spacing, same-page and displacement of first hop.
            x[6]=x[11];x[7]=x[12];x[8]=x[13];
        }
        return x;
    }
    bool skipFork=false, directHitOnly=false;
    struct Jump {
        U at,seq,pc,va;
        pathmem::Snapshot path;
        int follow=0;
        enum { LookupDone, GateDone, RankDone } stage=LookupDone;
    };
    std::multimap<U,Jump> jumping;
    I time(U now)const{return common.time(now);}
    // The visit scorers, the field selector and the timeline produce
    // addresses and are charged to C. The visit gate stays with the gates.
    I reserve(I at,I macs,I ii,I cycles,bool gate=false){
        return common.reserve(at,macs,ii,cycles,gate?"mac_indicator":"mac_c");
    }
    auto lanes(){
        return [this](U now,unsigned mac,unsigned cycles,bool gate)->U{
            I done=reserve(time(now),mac,cycles,cycles,gate);
            return done==UINT32_MAX?U(0):common.base+done;
        };
    }
    void advance(U now,Jump w){
        using namespace successor;
        const auto &q=w.path;
        if(w.stage==Jump::RankDone){
            std::array<std::pair<int,unsigned>,pathmem::Max> orderByScore;
            auto scores=encoder.active()?encoder.scores(q):retain::Net::Scores{};
            const int cutoff=encoder.active()?encoder.cut:jump.rank.cut;
            for(unsigned i=0;i<q.n;++i)
                orderByScore[i]={-(encoder.active()?scores[i]:jump.rank.score(q.features[i])),i};
            for(unsigned i=q.n;i<pathmem::Max;++i)orderByScore[i]={INT32_MAX,i};
            std::sort(orderByScore.begin(),orderByScore.end());
            unsigned proposed=0;
            for(auto [negative,i]:orderByScore){
                if(i>=q.n || -negative<cutoff || proposed==jump.degree)break;
                U line=q.lines[i];
                if(line==(w.va>>6) ||
                   std::find(q.lines.begin(),q.lines.begin()+i,line)!=q.lines.begin()+i)continue;
                ++proposed;
                ++count["jump_proposed"];
                if(encoder.active())++count["hop_"+std::to_string(paths.cfg.start+i)];
                port.predict(w.at,now+proposed,w.pc,line<<6,w.seq,false,
                             i+1==q.n?w.follow:0);
            }
            return;
        }
        bool gate=w.stage==Jump::LookupDone;
        if(!gate){
            if(jump.gate.score(gateInput(q))<jump.gate.cut)return;
            ++count["jump_grants"];
        }
        const auto &unit=gate?jump.gate:jump.rank;
        unsigned n=gate?1:q.n;
        I ready=(!gate && encoder.active()) ?
            reserve(time(now),encoder.macs(n),encoder.rounds(n),encoder.latency(n)):
            reserve(time(now),unit.macs(n),unit.rounds(n),unit.latency(n),gate);
        if(ready==UINT32_MAX)return;
        if(gate)count["jump_gate_macs"]+=unit.macs(n);
        w.stage=gate?Jump::GateDone:Jump::RankDone;
        jumping.emplace(common.base+ready,w);
    }
  public:
    successor::Model jump;
    pathmem::Memory paths;
    retain::Scorer encoder;
    relay::Relay field;
    retain::Memo memo;
    tline::Path timeline;
    explicit ChasePath(Shared s):
        common(std::move(s)),port{common.engine,m9::ChaseOwner},count(common.count){}
    ChasePath(const ChasePath &)=delete;
    // A retired visit order is being recorded.
    bool remembers()const{return jump.history.active() || paths.active();}
    // Entries this path holds in the shared decision queue.
    size_t pending()const{return jumping.size();}
    // Plan words owned by this path. False leaves the word to the caller.
    // The visit memories need Fast, B and early return (ready).
    bool configure(const std::string &word,std::istream &f,bool ready,const std::string &plan){
        if(word=="timelineA"){
            timeline.load(f);
            return true;
        }
        if(word=="admitField"){
            if(!field.active() || !(f>>skipFork>>directHitOnly))
                throw std::runtime_error("field admission needs a relay");
            return true;
        }
        if(word=="relay1"){
            if(!paths.active() || field.active())
                throw std::runtime_error("relay needs a path memory");
            field.load(f);
            return true;
        }
        if(word=="retainRows"){
            std::string file;
            if(!paths.active() || !(f>>file))throw std::runtime_error("Missing retention image");
            std::ifstream in(file);
            paths.loadRetention(in);
            return true;
        }
        if(word=="observePathAge"){
            if(!paths.active() || !(f>>paths.maxReadAge) || !paths.maxReadAge)
                throw std::runtime_error("Expected a positive diagnostic age");
            return true;
        }
        if(word=="memoField"){
            if(!field.active() || field.width!=2)
                throw std::runtime_error("Expected two independent fields");
            memo.enabled=true;
            return true;
        }
        if(word=="path1" || word=="rankPath"){
            std::string file;
            if(!ready || !(f>>file))
                throw std::runtime_error("path memory requires Fast+B "+plan);
            std::ifstream image(file);
            pathmem::Config cfg;
            cfg.read(image);
            paths.setup(cfg);
            if(!(image>>jump.degree) || !jump.degree || jump.degree>cfg.length)
                throw std::runtime_error("invalid path degree");
            if(word=="rankPath"){
                if(!(image>>gateLayout) || gateLayout>1)
                    throw std::runtime_error("Unknown gate feature set");
                jump.gate.load(image,gateLayout?9:successor::Q);
                encoder.load(image);
            }else{
                jump.gate.load(image,successor::Q);
                jump.rank.load(image,successor::D);
            }
            return true;
        }
        if(word=="successor1"){
            std::string image;
            if(!ready || !(f>>image))
                throw std::runtime_error("visit history requires Fast+B "+plan);
            jump.load(image);
            return true;
        }
        return false;
    }
    bool relayAt(unsigned level)const{
        return field.active() && level>=2 && level<=field.level;
    }
    void response(U now,U pa,const uint8_t* data,U delay,unsigned level){
        auto w=field.take(now,pa);
        if(!w.mask)return;
        ++count[level==3?"relay_llc":"relay_l2"];
        ++count[w.fromDemand?"relay_demand":"relay_seed"];
        // Consume only a watched field of the responding, translated line.
        // One extraction per cycle. Do not recursively fan out at a fork.
        const bool branch=w.mask&(w.mask-1);
        for(unsigned m=w.mask;m;m&=m-1){
            U value=0;
            std::memcpy(&value,data+8*__builtin_ctz(m),8);
            U start=std::max({now+delay,w.ready,field.portFree});
            field.portFree=start+1;
            if(value<4096 || value>=(U(1)<<47) || (value&7)){
                ++count["relay_invalid"];continue;
            }
            int follow=branch?0:relay::Relay::hint(w.mask,w.left-1);
            if(port.predict(now,start+2,0,value,w.seq,false,follow,
                            w.fromDemand && directHitOnly))
                ++count["relay_proposals"];
        }
    }
    // An L1 miss. `yield` asks the timeline to leave the MAC unit to path A.
    void request(U now,U seq,U pc,U va,U pa,unsigned bytes,bool miss,bool yield){
        if(!remembers() || !miss || !seq || !bytes || (va&63)+bytes>64)return;
        if(timeline.active())timeline.request(now,pc,va,seq,port,count,lanes(),yield);
        ++count["jump_lookups"];
        Jump w{now,seq,pc,va,{}};
        relay::Decision decision{};
        if(field.active()){
            auto q=field.history.read(now,pc,va);
            if(skipFork && q.n>1) ++count["relay_ambiguous"];
            else if(q.n){
                ++count["relay_queries"];
                auto &net=field.net;
                if(memo.read(now,q,decision.mask)){
                    ++count["memo_hits"];
                    decision.ready=now+Lookup+1;
                }else{
                    I ready=reserve(time(now),net.macs(q.n),net.rounds(q.n),
                                    Lookup+net.latency(q.n)+(memo.enabled?1:0));
                    if(ready!=UINT32_MAX){
                        decision={field.choose(q),common.base+ready};
                        memo.offer(decision.ready,q,decision.mask);
                    }
                }
                if(decision.ready){
                    if(decision.mask){
                        ++count["relay_grants"];
                        if(decision.mask&(decision.mask-1))++count["relay_forks"];
                        field.arm(now,pa,seq,decision,field.depth,true);
                    }
                }
            }
        }
        if(paths.active()){
            if(!paths.read(now,pc,va,w.path))return;
        }else{
            successor::Proposal old;
            if(!jump.history.read(now,pc,va,old))return;
            w.path.n=successor::Ways;
            std::copy(old.lines.begin(),old.lines.end(),w.path.lines.begin());
            std::copy(old.features.begin(),old.features.end(),w.path.features.begin());
        }
        if(decision.mask && field.jumpDepth){
            w.follow=relay::Relay::hint(decision.mask,field.jumpDepth);
        }
        ++count["jump_hits"];
        if(common.full()){++count["decision_drops"];return;}
        // Decode four signed offsets per cycle following lookup.
        U due=now+Lookup+(paths.active()?(w.path.n+3)/4:0);
        if(w.follow)due=std::max(due,decision.ready);
        jumping.emplace(due,w);
        common.engine.wakePlan(due);
    }
    void tick(U now){
        while(!jumping.empty() && jumping.begin()->first<=now){
            auto w=jumping.begin()->second;
            jumping.erase(jumping.begin());
            advance(now,w);
        }
        if(!jumping.empty())common.engine.wakePlan(jumping.begin()->first);
    }
    void reset(){
        paths.reset();
        timeline.memory.resetCounts();
        field.merges=field.full=field.history.drops=0;
        jump.history.drops=jump.history.collisions=0;
    }
    // A request of this path left the issuer. Its hint keeps the relay armed.
    void issued(U now,const m9::Request &r){
        if(field.active() && r.follow){
            field.arm(now,r.pa,r.seq,{r.follow&255u,now},r.follow>>8,false);
            ++count["relay_continued"];
        }
    }
    void commit(U now,U pc,U va,U value,unsigned width,I service){
        if(!width)return;
        if(field.active())field.history.retire(now,pc,va,value,width);
        if(paths.active())paths.retire(now,pc,va,value,service);
        if(timeline.active())timeline.memory.commit(now,pc,va,value,service);
        if(jump.history.active())jump.history.retire(now,pc,va,service);
    }
    void report(){
        if(timeline.active()){
            count["tl_writes"]=timeline.memory.writes;
            count["tl_write_drops"]=timeline.memory.dropped;
            count["tl_conflicts"]=timeline.memory.conflicts;
        }
        if(field.active()){
            count["relay_miss_drops"]=common.engine.stats.relay_miss_drops;
            count["relay_full"]=field.full;
            count["relay_merged"]=field.merges;
            count["relay_update_drops"]=field.history.drops;
        }
        if(paths.active()){
            count["jump_write_drops"]=paths.drops;
            count["jump_read_conflicts"]=paths.collisions;
            count["path_retained"]=paths.retained;
            count["path_considered"]=paths.considered;
            count["path_updates"]=paths.updates;
            count["path_overflow"]=paths.overflow;
            if(paths.maxReadAge)count["path_old_masked"]=paths.maskedOld;
        }
        if(jump.history.active()){
            count["jump_write_drops"]=jump.history.drops;
            count["jump_read_conflicts"]=jump.history.collisions;
        }
    }
};
} // namespace brain

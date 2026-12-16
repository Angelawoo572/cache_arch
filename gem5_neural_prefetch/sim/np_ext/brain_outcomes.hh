// Measurement only. No path from this log back to a request or prediction.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <fstream>
#include <unordered_map>
#include <vector>

namespace brain {
// Observational only. As in NpCapture, the end of the previous micro-op's
// retirement is a proxy for when this load first blocked the commit stream.
// Separate time before first issue from time awaiting an issued load.
class LoadTiming {
    using U=uint64_t;
    struct Pending {
        U data=0, miss=0;
        bool cache=false;
    };
    std::map<U,Pending> pending;
    U start=0, previous=0;
    U loads=0, returns=0, fallback=0, missing=0, invalidIssue=0;
    U waiting=0, wait=0, clipped=0, preissue=0, unsplit=0, service=0, exposed=0;
    U misses=0, invalidMiss=0, missService=0, missWait=0;
    U last=0, busy=0, parallel=0, peak=0;
    int active=0;
    std::map<U,int> events;

    // Commits are in program order but misses and returns are not. Sweep
    // only up to the oldest still-unretired miss. A subsequent miss cannot
    // precede that point. This avoids buffering the whole measurement.
    void integrate(U until){
        auto it=events.begin();
        while(it!=events.end() && it->first<=until){
            U duration=it->first-last;
            if(active>0)busy+=duration;
            if(active>1)parallel+=duration;
            last=it->first;
            active+=it->second;
            peak=std::max(peak,U(active));
            it=events.erase(it);
        }
    }

    U measure(const Pending &p,U issue,U now){
        ++loads;
        if(!p.data || p.data>now){
            ++missing;
            if(p.miss)++invalidMiss;
            return 0;
        }
        if(p.cache)++returns;
        else ++fallback;
        const U head=previous?previous:start;
        const U raw=p.data>head?p.data-head:0;
        const U limit=std::max(start,head);
        const U stall=p.data>limit?p.data-limit:0;
        waiting+=raw!=0;
        wait+=raw;
        clipped+=stall;
        if(issue && issue<=p.data){
            service+=p.data-std::min(p.data,std::max(start,issue));
            const U visible=p.data-std::min(p.data,std::max(limit,issue));
            exposed+=visible;
            preissue+=stall-visible;
        }else{
            ++invalidIssue;
            unsplit+=stall;
        }
        // One interval per committed load with a demand L2 miss. A split
        // access starts at its first such miss and ends at load completion.
        // L1-coalesced followers lacking a separate L2 request are excluded.
        if(p.miss){
            if(!p.cache || p.miss>p.data)++invalidMiss;
            else{
                ++misses;
                const U from=std::max(start,p.miss);
                if(p.data>from){
                    ++events[from];
                    --events[p.data];
                    missService+=p.data-from;
                    missWait+=std::min(stall,p.data-from);
                }
            }
        }
        return raw;
    }
  public:
    // Observe warm-up too, so loads crossing into the ROI keep their data.
    void begin(U now){start=last=now;}
    void complete(U seq,U now,bool cache){
        auto &p=pending[seq];
        if(cache || !p.data){p.data=now;p.cache=cache;}
    }
    void miss(U seq,U now){
        if(!seq)return;
        auto &p=pending[seq];
        if(!p.miss)p.miss=now;
    }
    U commit(U seq,U now,bool measuredLoad,U issue){
        U result=0;
        while(!pending.empty() && pending.begin()->first<seq)
            pending.erase(pending.begin()); // squashed sequence numbers
        auto it=pending.begin();
        const bool found=it!=pending.end() && it->first==seq;
        if(measuredLoad)result=measure(found?it->second:Pending{},issue,now);
        if(found)pending.erase(it);
        previous=now;
        if(events.size()>=256){
            U until=now;
            for(const auto &e:pending)
                if(e.second.miss)until=std::min(until,e.second.miss);
            integrate(until);
        }
        return result;
    }
    void report(std::map<std::string,U> &f){
        // Only committed intervals were inserted, so the remaining events
        // can be drained without attributing any post-ROI time.
        if(!events.empty())integrate(events.rbegin()->first);
        f["load_commits"]=loads;
        f["load_cache_returns"]=returns;
        f["load_fallback_returns"]=fallback;
        f["load_missing_returns"]=missing;
        f["load_invalid_issue"]=invalidIssue;
        f["load_wait_count"]=waiting;
        f["load_wait_ticks"]=wait;
        f["load_wait_roi_ticks"]=clipped;
        f["load_wait_preissue_ticks"]=preissue;
        f["load_wait_unsplit_ticks"]=unsplit;
        f["load_service_ticks"]=service;
        f["load_service_exposed_ticks"]=exposed;
        f["l2_miss_loads"]=misses;
        f["l2_miss_invalid"]=invalidMiss;
        f["l2_miss_service_ticks"]=missService;
        f["l2_miss_busy_ticks"]=busy;
        f["l2_miss_parallel_ticks"]=parallel;
        f["l2_miss_peak"]=peak;
        f["l2_miss_wait_ticks"]=missWait;
    }
};

class Outcomes {
    using U=uint64_t;
    struct Wait { U fill=0; bool pf=false; std::vector<U> loads; };
    std::unordered_map<U,Wait> waits[3];
    std::unordered_map<U,unsigned> flags;
    std::ofstream out,levels,waitTicks;
  public:
    explicit Outcomes(const std::string &dir,bool timing=false):out(dir+"/outcomes.bin",std::ios::binary),
        levels(dir+"/ml_levels.bin",std::ios::binary){
        if(timing){
            waitTicks.open(dir+"/head_wait.bin",std::ios::binary);
            if(!waitTicks)throw std::runtime_error("failed to open head wait stream");
        }
    }
    void access(unsigned level,unsigned stage,U at,U line,U seq,bool pf,bool sw,bool marked){
        if(stage==4){
            auto &w=waits[level][line];
            if(w.fill==at)return;
            if(pf)for(U id:w.loads)flags[id]|=2;
            w.loads.clear();w.fill=at;w.pf=pf;
        }else if(seq && !pf && !sw){
            if(stage==1 && marked)flags[seq]|=4;
            if(stage==2){
                if(level==2)flags[seq]|=1;
                auto &w=waits[level][line];
                if(w.fill!=at)w.loads.push_back(seq);
                else if(w.pf)flags[seq]|=2;
            }
        }
    }
    void commit(U pc,U va,U seq,unsigned ml=0,U wait=0){
        auto i=flags.find(seq);
        unsigned x=i!=flags.end()?i->second:0;
        if(i!=flags.end())flags.erase(i);
        // Inclusive L1/L2 first uses with the M9 split-load priority.
        uint8_t y=x&2?1:x&1?2:x&4?0:3;
        out.write(reinterpret_cast<const char*>(&pc),8);
        out.write(reinterpret_cast<const char*>(&va),8);
        out.put(char(y));
        // Same load ordinal as outcomes.bin. Two bits per cache (hit, late).
        // A timely LLC use can coexist with a private miss on the same load.
        levels.put(char((ml>>4)&15));
        if(waitTicks.is_open())
            waitTicks.write(reinterpret_cast<const char*>(&wait),sizeof(wait));
    }
    void finish(){
        out.close();
        levels.close();
        if(waitTicks.is_open()){
            waitTicks.close();
            if(!waitTicks)throw std::runtime_error("head wait stream failed");
        }
        if(!out || !levels)throw std::runtime_error("outcome stream failed");
    }
};
} // namespace brain

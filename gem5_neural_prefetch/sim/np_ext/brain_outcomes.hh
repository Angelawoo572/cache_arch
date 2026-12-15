// Measurement only. No path from this log back to a request or prediction.
#pragma once
#include <cstdint>
#include <fstream>
#include <unordered_map>
#include <vector>

namespace brain {
class Outcomes {
    using U=uint64_t;
    struct Wait { U fill=0; bool pf=false; std::vector<U> loads; };
    std::unordered_map<U,Wait> waits[3];
    std::unordered_map<U,unsigned> flags;
    std::ofstream out,levels;
  public:
    explicit Outcomes(const std::string &dir):out(dir+"/outcomes.bin",std::ios::binary),
        levels(dir+"/ml_levels.bin",std::ios::binary){}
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
    void commit(U pc,U va,U seq,unsigned ml=0){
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
    }
    void finish(){
        out.close();
        levels.close();
        if(!out || !levels)throw std::runtime_error("outcome stream failed");
    }
};
} // namespace brain

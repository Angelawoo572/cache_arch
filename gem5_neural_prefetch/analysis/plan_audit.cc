// Pair complete demand loads across schedules before aggregating by PC.
#include "plan_engine.hh"
#include <map>
namespace plan {
struct Detail {
    const Input &in;
    std::vector<U> pc;
    std::map<std::pair<int,std::string>,std::vector<Byte>> data;
    explicit Detail(const Input &rec):in(rec){
        for(auto &z:read<Load>("raw/m11/"+in.window+"/load.bin"))if(z.gap())pc.push_back(z.pc);
        assert(pc.size()==in.r.gaps.size());
    }
    void save(int seed){
        auto &joint=data.at({seed,"joint"});
        auto &a=data.at({seed,"A_only"});
        auto &b=data.at({seed,"B_only"});
        auto &pf=data.at({seed,"pf"});
        auto &mini=data.at({seed,"minimum"});
        auto &routed=data.at({seed,"routed"});
        std::map<U,std::array<U,19>> by;
        for(size_t i=0;i<pc.size();++i){
            auto &m=by[pc[i]];
            auto need=in.r.gaps[i].need;
            auto complete=[&](unsigned x){return (x&need)==need;};
            auto hit=[&](unsigned x){return complete(x|(x>>2)|(x>>4));};
            bool base=complete(in.reference.base[i]);
            bool ja=hit(a[i]),jb=hit(b[i]),j=hit(joint[i]),f=hit(pf[i]),g=hit(mini[i]),c=hit(routed[i]);
            ++m[0];m[1]+=base;m[2]+=j;
            m[3]+=j&&!base;m[4]+=base&&!j;
            m[5]+=ja&&!jb&&!f;m[6]+=jb&&!ja&&!f;m[7]+=ja&&jb&&!f;
            m[8]+=j&&!ja;m[9]+=ja&&!j;m[10]+=j&&!jb;m[11]+=jb&&!j;
            m[12]+=j&&!g;m[13]+=g&&!j;m[14]+=j&&!c;m[15]+=c&&!j;
            m[16]+=f;m[17]+=ja;m[18]+=jb;
        }
        std::ofstream out(in.dir+"attribution_"+std::to_string(seed)+".csv");
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out<<"pc,gaps,base,joint,gained,lost,a_unique,b_unique,overlap,add_b_gain,add_b_loss,add_a_gain,add_a_loss,neural_gain,neural_loss,over_routed,under_routed,pf,A_only,B_only\n";
        for(auto &kv:by){
            out<<"0x"<<std::hex<<kv.first<<std::dec;
            for(U value:kv.second)out<<','<<value;
            out<<'\n';
        }
    }
};
} // namespace plan
#define PLAN_DETAIL
#include "plan_replay.cc"

// The same fixed-point scorer serves local queries and individual children.
#pragma once
#include "brain_c.hh"
#include "typed_b.hh"

namespace route {
using U=uint64_t;
using I=uint32_t;
using Vector=std::array<int8_t,16>;

struct Head {
    I n=0,h=0,shift=0,ii=0,latency=0,macs=0;
    int cut=0,bias=0,b[16]{};
    int8_t w[16][16]{},v[16]{};
    I feature[16]{};
    void load(const std::string &path){
        std::ifstream f(path);
        std::string version;
        f>>version>>n>>h>>shift>>ii>>latency>>cut;
        if(version!="route1" || !n || n>16 || !h || h>16 || !shift || shift>20)
            throw std::runtime_error("invalid route image "+path);
        macs=(n+1)*h;
        for(I i=0;i<n;i++){
            f>>feature[i];
            if(feature[i]>=16)throw std::runtime_error("invalid feature index");
        }
        auto weight=[&](){
            int k=0;
            if(!(f>>k) || std::abs(k)>127)throw std::runtime_error("bad route weight");
            return int8_t(k);
        };
        for(I i=0;i<h;i++){
            f>>b[i];
            for(I j=0;j<n;j++)w[i][j]=weight();
        }
        f>>bias;
        for(I j=0;j<h;j++)v[j]=weight();
    }
    int score(const Vector &x)const{
        int sum=bias;
        for(I i=0;i<h;i++){
            int z=b[i];
            for(I j=0;j<n;j++)z+=int(x[feature[j]])*w[i][j];
            sum+=std::clamp((z+(1<<(shift-1)))>>shift,0,127)*v[i];
        }
        return sum;
    }
};

inline Vector child(const brain_c::Input &x,const typed_b::Edge &e,
                    const brain_c::C &c,I t){
    auto p=c.consumerHistory(t,e.consumer);
    return {x[1],x[3],x[4],x[16],x[22],int8_t(brain_c::lg(e.support)),
             int8_t(e.shift*5),int8_t(4*c.linkedUses(e.consumer)),
             p[24],p[25],p[26],p[27],p[28],p[29],p[30],p[31]};
}

// Measurement only. Probe candidates have no path to the simulated issuer.
struct Candidate {
    U consumer=0,base=0,root=0;
    Vector x{};
    I ordinal=0;
    int shift=0;
    std::array<int8_t,4> delta{};
    uint8_t width=0,lane=0,fanout=0,pad=0;
};
static_assert(sizeof(Candidate)==56);
struct Probe {
    std::ofstream timeline,candidates;
    I stride=0,index=0;
    bool enabled=false;
    void open(const std::string &name,I interval){
        if(!interval)return;
        stride=interval;
        timeline.open(name+".clock",std::ios::binary);
        candidates.open(name+".choices",std::ios::binary);
        if(!timeline || !candidates)throw std::runtime_error("route trace "+name);
    }
    bool clock(I now,I issued,I service){
        if(!enabled)return false;
        I stamp[]={now,issued,service};
        timeline.write(reinterpret_cast<const char*>(stamp),sizeof(stamp));
        return (index++ % stride)==0;
    }
    void put(Candidate row){
        row.ordinal=index-1;
        candidates.write(reinterpret_cast<const char*>(&row),sizeof(row));
    }
    void finish(){
        if(!enabled)return;
        timeline.flush();candidates.flush();
        if(!timeline || !candidates)throw std::runtime_error("short training trace");
    }
};
} // namespace route

// Quantized local address scores shared by the trace checker and gem5.
// Each head reads a mixture of earlier distance histograms. The query can
// also use the current step, service and return features to choose that mix.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace route_attention {

class Head {
  public:
    static constexpr unsigned Bins=8, Inputs=11, MaxSteps=16, MaxHeads=4;
    unsigned steps=0,heads=0,macs=0,latency=0,ii=0;

  private:
    enum Kind { Cnn, Mean, Relative, Attention } kind=Cnn;
    using Matrix=std::array<std::array<int8_t,2>,Inputs>;
    struct Reader {
        int8_t gain=0;
        std::array<int8_t,MaxSteps> bias{};
        int rq=0,rk=0,shift=0;
        Matrix q{},k{};
    };
    std::array<Reader,MaxHeads> reader{};
    std::array<int8_t,5> taps{};
    std::array<int8_t,3> context{};
    std::array<uint8_t,128> expTable{};

    // Exact arithmetic right shift after adding a half unit, including
    // negative ties. A nonpositive shift scales a signed product upward.
    static int64_t scaled(int64_t dot,int shift){
        if(shift<=0)return dot*(int64_t{1}<<(-shift));
        const auto x=dot+(int64_t{1}<<(shift-1));
        return x>=0 ? x>>shift : -1-((-1-x)>>shift);
    }

    // Round and saturate Q and K separately before the two byte MACs.
    static std::array<int8_t,2> project(const int8_t *x,const Matrix &w,int shift){
        std::array<int,2> sums{};
        for(unsigned i=0;i<Inputs;++i)
            for(unsigned j=0;j<2;++j)sums[j]+=x[i]*w[i][j];
        std::array<int8_t,2> result{};
        for(unsigned j=0;j<2;++j)
            result[j]=int8_t(std::clamp<int64_t>(scaled(sums[j],shift),-127,127));
        return result;
    }

  public:
    void load(const std::string &path){
        std::ifstream in(path);
        std::string tag,mode;
        in>>tag>>mode>>heads>>steps>>macs>>ii>>latency;
        if(mode=="cnn")kind=Cnn;
        else if(mode=="mean")kind=Mean;
        else if(mode=="relative")kind=Relative;
        else if(mode=="attention")kind=Attention;
        else throw std::runtime_error("unknown spatial attention mode "+path);
        if(!in || tag!="att1" || heads>MaxHeads || steps>MaxSteps ||
           (kind==Cnn ? (heads || steps) : (!heads || !steps)) || ii>latency)
            throw std::runtime_error("invalid spatial attention header "+path);

        auto weight=[&](){
            int v;
            if(!(in>>v) || v< -128 || v>127)
                throw std::runtime_error("invalid spatial attention weight "+path);
            return int8_t(v);
        };
        for(auto &v:taps)v=weight();
        for(auto &v:context)v=weight();
        if(kind==Relative || kind==Attention){
            for(auto &entry:expTable){
                int v;
                if(!(in>>v) || v<0 || v>255)
                    throw std::runtime_error("invalid attention table "+path);
                entry=uint8_t(v);
            }
        }
        for(unsigned i=0;i<heads;++i){
            auto &r=reader[i];
            r.gain=weight();
            if(kind==Mean)continue;
            for(unsigned t=0;t<steps;++t)r.bias[t]=weight();
            if(kind!=Attention)continue;
            if(!(in>>r.rq>>r.rk>>r.shift) || r.rq<1 || r.rq>30 ||
               r.rk<1 || r.rk>30 || r.shift< -8 || r.shift>60)
                throw std::runtime_error("invalid attention scaling "+path);
            for(auto &pair:r.q)for(auto &v:pair)v=weight();
            for(auto &pair:r.k)for(auto &v:pair)v=weight();
        }
    }

    // Current and past rows each have eight masses followed by three
    // context features. The oldest row comes first. Zero rows are padding.
    std::array<int,Bins> score(const int8_t *current,const int8_t *past)const{
        int common=0;
        for(unsigned j=0;j<context.size();++j)common+=context[j]*current[Bins+j];
        std::array<int,Bins> out{};
        out.fill(common);
        for(unsigned b=0;b<Bins;++b){
            for(unsigned j=0;j<taps.size();++j){
                const int x=int(b+j)-2;
                if(x>=0 && x<int(Bins))out[b]+=current[x]*taps[j];
            }
        }

        std::array<bool,MaxSteps> valid{};
        for(unsigned t=0;t<steps;++t){
            const auto *row=past+t*Inputs;
            valid[t]=std::any_of(row,row+Inputs,[](int8_t x){return x!=0;});
        }
        for(unsigned h=0;h<heads;++h){
            const auto &r=reader[h];
            std::array<int64_t,MaxSteps> logits{};
            int64_t peak=std::numeric_limits<int64_t>::lowest();
            std::array<int8_t,2> q{};
            if(kind==Attention)q=project(current,r.q,r.rq);
            for(unsigned t=0;t<steps;++t){
                if(!valid[t])continue;
                if(kind!=Mean)logits[t]=r.bias[t];
                if(kind==Attention){
                    const auto k=project(past+t*Inputs,r.k,r.rk);
                    const int dot=q[0]*k[0]+q[1]*k[1];
                    logits[t]+=scaled(dot,r.shift);
                }
                peak=std::max(peak,logits[t]);
            }
            int total=0;
            std::array<int,Bins> sum{};
            for(unsigned t=0;t<steps;++t){
                if(!valid[t])continue;
                const auto delta=std::min<int64_t>(127,peak-logits[t]);
                const int weight=kind==Mean ? 1 : expTable[delta];
                total+=weight;
                for(unsigned b=0;b<Bins;++b)sum[b]+=weight*past[t*Inputs+b];
            }
            if(!total)continue;
            for(unsigned b=0;b<Bins;++b){
                const int v=sum[b];
                // Round the signed mean to nearest with ties away from zero.
                const int mean=v<0 ? -((-v+total/2)/total) : (v+total/2)/total;
                out[b]+=r.gain*mean;
            }
        }
        return out;
    }
};

} // namespace route_attention

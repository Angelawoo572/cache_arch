// Integer path scorer for a published candidate list. The GRU scans an
// ordered path once. Attention uses one source query and one or two heads.
// All input, activation and weight rounding is mirrored in retain_export.py.
#pragma once
#include "path_memory.hh"
#include <climits>
#include <cstdint>
#include <istream>
#include <string>

namespace retain {
struct Net {
    static constexpr unsigned H=8, T=pathmem::Max, D=successor::D, Q=successor::Q;
    using Vec=std::array<int,H>;
    using Wide=std::array<int,3*H>;
    using Scores=std::array<int,T>;
    enum Kind { Off, Mlp, Gru, Cross, Cross2 };
    Kind kind=Off;
    unsigned h=0;
    int cut=0;
    int sw=0, so=0, sr=0, sq=0, sk=0, inv=0, bias=0;
    Wide b{};
    Vec out{};
    std::array<Wide,D> w{};
    std::array<Wide,H> recur{};
    std::array<Vec,Q> query{};
    std::array<Vec,H> key{};
    std::array<int,256> sigmoid{}, tanhTable{}, exponential{};

    bool active() const {return kind!=Off;}
    unsigned heads() const {return kind==Cross?1:kind==Cross2?2:0;}
    void load(std::istream &in){
        std::string tag;
        in>>tag>>h>>cut>>sw>>so;
        if(tag=="gru")kind=Gru;
        else if(tag=="cross")kind=Cross;
        else if(tag=="cross2")kind=Cross2;
        else if(tag=="mlp")kind=Mlp;
        else throw std::runtime_error("Unknown retain scorer "+tag);
        if(!h || h>H || (heads() && h%heads()))throw std::runtime_error("Bad retain width");
        const unsigned a=(kind==Gru?3:1)*h;
        for(auto &row:w)for(unsigned j=0;j<a;++j)in>>row[j];
        for(unsigned j=0;j<a;++j)in>>b[j];
        for(unsigned j=0;j<h;++j)in>>out[j];
        in>>bias;
        if(kind==Gru){
            in>>sr;
            for(unsigned i=0;i<h;++i)for(unsigned j=0;j<a;++j)in>>recur[i][j];
            for(int &x:sigmoid)in>>x;
            for(int &x:tanhTable)in>>x;
        }else if(heads()){
            in>>sq>>sk>>inv;
            for(auto &row:query)for(unsigned j=0;j<h;++j)in>>row[j];
            for(unsigned i=0;i<h;++i)for(unsigned j=0;j<h;++j)in>>key[i][j];
            for(int &x:exponential)in>>x;
        }
        if(!in)throw std::runtime_error("Truncated retain scorer");
    }
    static int divNearest(int64_t x,int den){
        return x<0?-int((-x+den/2)/den):int((x+den/2)/den);
    }
    // Q12 multiplier maps an integer dot product to units of 1/1024.
    static int scaled(int dot,int factor){return divNearest(int64_t(dot)*factor,4096);}
    static int bounded(int v){return std::clamp(v,-32768,32767);}
    static int relu(int v){return std::clamp(divNearest(v*30,1024),0,127);}
    static int address(int v){return std::clamp(divNearest(v,64),-128,127)+128;}

    unsigned macs(unsigned t) const {
        if(kind==Gru)return t*(3*(D+h)*h+3*h);
        return t*(D+1)*h+(heads() ? Q*h+t*h*h+3*t*h:0);
    }
    static unsigned work(unsigned n){return (n+31)/32;}
    unsigned latency(unsigned t) const {
        // Full engine reservation. Eight activation lanes, pipelined output
        // rescaling. Independent heads reuse one exponent and divider path.
        unsigned cost=work(t*h)+2;
        if(kind==Gru){
            unsigned one=work(3*h*h)+1+(2*h+7)/8+work(h)+(h+7)/8+work(h);
            return cost+work(3*t*D*h)+1+t*one;
        }
        cost+=work(t*D*h)+1+(t*h+7)/8;
        if(heads()){
            cost+=work(Q*h)+1+work(t*h*h)+1;
            cost+=heads()*(2*work(t*(h/heads()))+1+t+8+t+1);
            cost+=work(t*h)+1;
        }
        return cost;
    }
    unsigned rounds(unsigned t) const {return latency(t);}

    void step(const Wide &u, Vec &s) const {
        Wide r{};
        for(unsigned j=0;j<3*h;++j){
            int dot=0;
            for(unsigned i=0;i<h;++i)dot+=s[i]*recur[i][j];
            r[j]=bounded(scaled(dot,sr));
        }
        for(unsigned j=0;j<h;++j){
            int z=sigmoid[address(u[j]+r[j])];
            int reset=sigmoid[address(u[h+j]+r[h+j])];
            int c=tanhTable[address(u[2*h+j]+divNearest(reset*r[2*h+j],127))];
            s[j]=c+divNearest(z*(s[j]-c),127);
        }
    }

    void attend(const pathmem::Snapshot &x, std::array<Vec,T> &v) const {
        Vec q{},ctx{};
        std::array<Vec,T> k{};
        for(unsigned j=0;j<h;++j){
            int dot=0;
            for(unsigned i=0;i<Q;++i)dot+=x.features[0][i]*query[i][j];
            q[j]=std::clamp(divNearest(scaled(dot,sq),32),-128,127);
            for(unsigned t=0;t<x.n;++t){
                int z=0;
                for(unsigned i=0;i<h;++i)z+=v[t][i]*key[i][j];
                k[t][j]=std::clamp(divNearest(scaled(z,sk),32),-128,127);
            }
        }
        const unsigned width=h/heads();
        for(unsigned base=0;base<h;base+=width){
            Scores dot{},mass{};
            int peak=INT_MIN,total=0;
            for(unsigned t=0;t<x.n;++t){
                for(unsigned j=base;j<base+width;++j)dot[t]+=q[j]*k[t][j];
                peak=std::max(peak,dot[t]);
            }
            for(unsigned t=0;t<x.n;++t){
                int index=divNearest(int64_t(peak-dot[t])*inv,1<<18);
                mass[t]=exponential[std::min(index,255)];
                total+=mass[t];
            }
            for(unsigned t=0;t<x.n;++t){
                int p=divNearest(255*mass[t],total);
                for(unsigned j=base;j<base+width;++j)ctx[j]+=p*v[t][j];
            }
            for(unsigned j=base;j<base+width;++j){
                int a=std::clamp(divNearest(ctx[j],255),0,127);
                for(unsigned t=0;t<x.n;++t){
                    int y=v[t][j];
                    v[t][j]=std::min(127,y+divNearest(y*a,30));
                }
            }
        }
    }

    Scores scores(const pathmem::Snapshot &x) const {
        Scores result;
        result.fill(INT_MIN);
        if(!x.n || !active())return result;
        std::array<Vec,T> state{};
        Vec hidden{};
        for(unsigned t=0;t<x.n;++t){
            Wide u{};
            for(unsigned j=0;j<(kind==Gru?3*h:h);++j){
                int dot=0;
                for(unsigned i=0;i<D;++i)dot+=x.features[t][i]*w[i][j];
                u[j]=bounded(scaled(dot,sw)+b[j]);
            }
            if(kind==Gru){step(u,hidden);state[t]=hidden;}
            else for(unsigned j=0;j<h;++j)state[t][j]=relu(u[j]);
        }
        if(heads())attend(x,state);
        for(unsigned t=0;t<x.n;++t){
            int dot=0;
            for(unsigned i=0;i<h;++i)dot+=state[t][i]*out[i];
            result[t]=scaled(dot,so)+bias;
        }
        return result;
    }
};
} // namespace retain

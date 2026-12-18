// Quantized path message passing and recurrent encoder-decoder. Arithmetic
// and packed parameters mirror retain_graph.py and reuse Net's Q10 units.
#pragma once
#include "retain_net.hh"

namespace retain {
struct Graph {
    static constexpr unsigned D=Net::D, T=Net::T, H=Net::H;
    using Vec=Net::Vec;
    using States=std::array<Vec,T>;
    using Scores=Net::Scores;
    using Recurrence=std::array<Vec,H>;
    using Projection=std::array<Vec,D>;
    enum Kind { Off, Gnn, EncDec };
    Kind kind=Off;
    unsigned h=0;
    int cut=0, sw=0, so=0, s1=0, s2=0, s3=0, bias=0;
    Vec b{}, out{}, b1{};
    Projection w{}, decoder{};
    Recurrence first{}, second{};
    std::array<int,2*D> connect{};
    std::array<int,256> table{};

    bool active() const {return kind!=Off;}
    void load(std::istream &in){
        std::string tag;
        in>>tag>>h>>cut>>sw>>so;
        if(tag=="gnn")kind=Gnn;
        else if(tag=="encdec")kind=EncDec;
        else throw std::runtime_error("Unknown graph scorer "+tag);
        if(!h || h>H)throw std::runtime_error("Bad graph width");
        auto vector=[&](Vec &v){
            for(unsigned j=0;j<h;++j)in>>v[j];
        };
        for(auto &row:w)vector(row);
        vector(b);
        vector(out);
        in>>bias>>s1>>s2>>s3;
        if(kind==Gnn){
            for(auto &z:connect)in>>z;
            in>>b1[0];
        }else{
            for(auto &row:decoder)vector(row);
            vector(b1);
        }
        for(unsigned i=0;i<h;++i)vector(first[i]);
        for(unsigned i=0;i<h;++i)vector(second[i]);
        for(auto &z:table)in>>z;
        if(!in)throw std::runtime_error("Truncated graph scorer");
    }

    unsigned macs(unsigned t) const {
        if(kind==EncDec)return t*h*(2*(D+h)+1);
        unsigned edges=t?t-1:0;
        return t*h*(D+1)+edges*(2*D+2*h*h+2*h);
    }
    unsigned latency(unsigned t) const {
        // Reserve 32 MAC lanes and eight activation lanes in full.
        unsigned cycles=Net::work(t*h)+2;
        if(kind==EncDec){
            unsigned step=Net::work(h*h)+1+(h+7)/8;
            return cycles+Net::work(2*t*D*h)+1+2*t*step;
        }
        cycles+=Net::work(t*D*h)+1+(t*h+7)/8;
        if(t>1){
            unsigned e=t-1;
            cycles+=Net::work(2*e*D)+1+(e+7)/8;
            cycles+=Net::work(2*e*h*h)+1+Net::work(2*e*h)+1+(t*h+7)/8;
        }
        return cycles;
    }
    unsigned rounds(unsigned t) const {return latency(t);}

    Vec project(const successor::Input &x,const Projection &matrix,int scale,
                const Vec &offset) const {
        Vec u{};
        for(unsigned j=0;j<h;++j){
            int dot=0;
            for(unsigned i=0;i<D;++i)dot+=x[i]*matrix[i][j];
            u[j]=Net::bounded(Net::scaled(dot,scale)+offset[j]);
        }
        return u;
    }
    Vec transform(const Vec &v,const Recurrence &matrix,int scale) const {
        Vec r{};
        for(unsigned j=0;j<h;++j){
            int dot=0;
            for(unsigned i=0;i<h;++i)dot+=v[i]*matrix[i][j];
            r[j]=Net::bounded(Net::scaled(dot,scale));
        }
        return r;
    }
    void messages(const pathmem::Snapshot &x,States &v) const {
        States sum{};
        for(unsigned t=0;t+1<x.n;++t){
            const auto &left=x.features[t], &right=x.features[t+1];
            // The sixth zero-based feature identifies the actual hop. A
            // gap in the published path cannot carry a message.
            if(left[6]+1!=right[6])continue;
            int dot=0;
            for(unsigned i=0;i<D;++i)
                dot+=left[i]*connect[i]+right[i]*connect[D+i];
            int gate=table[Net::address(Net::bounded(Net::scaled(dot,s1)+b1[0]))];
            auto f=transform(v[t],first,s2);
            auto r=transform(v[t+1],second,s3);
            for(unsigned j=0;j<h;++j){
                sum[t+1][j]+=gate*f[j];
                sum[t][j]+=gate*r[j];
            }
        }
        // Accumulate both directions before clipping the residual. Each
        // neighbor contributes a Q10 message multiplied by a gate / 127.
        for(unsigned t=0;t<x.n;++t)
            for(unsigned j=0;j<h;++j){
                int raw=v[t][j]*(127*1024)+30*sum[t][j];
                v[t][j]=std::clamp(Net::divNearest(raw,127*1024),0,127);
            }
    }
    void sequence(const pathmem::Snapshot &x,States &v) const {
        // The encoder's final state seeds a second pass with distinct input
        // and transition weights. Only the current snapshot enters either pass.
        Vec hidden{};
        for(unsigned pass=0;pass<2;++pass){
            for(unsigned t=0;t<x.n;++t){
                Vec u=pass?project(x.features[t],decoder,s1,b1)
                          :project(x.features[t],w,sw,b);
                Vec r=transform(hidden,pass?second:first,pass?s3:s2);
                for(unsigned j=0;j<h;++j)hidden[j]=table[Net::address(u[j]+r[j])];
                if(pass)v[t]=hidden;
            }
        }
    }
    Scores scores(const pathmem::Snapshot &x) const {
        Scores result;
        result.fill(INT_MIN);
        if(!x.n || !active())return result;
        States v{};
        if(kind==EncDec)sequence(x,v);
        else{
            for(unsigned t=0;t<x.n;++t){
                auto u=project(x.features[t],w,sw,b);
                for(unsigned j=0;j<h;++j)v[t][j]=Net::relu(u[j]);
            }
            messages(x,v);
        }
        for(unsigned t=0;t<x.n;++t){
            int dot=0;
            for(unsigned j=0;j<h;++j)dot+=v[t][j]*out[j];
            result[t]=Net::scaled(dot,so)+bias;
        }
        return result;
    }
};
} // namespace retain

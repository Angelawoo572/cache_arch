// Integer variants of the compact convolutional and residual path scorers.
// Each scorer reads a snapshot of already published destinations. CNN can
// see adjacent saved hops. TCN uses only current and earlier saved hops.
#pragma once
#include "retain_net.hh"

namespace retain {
struct Extra {
    static constexpr unsigned H=Net::H, T=Net::T, D=Net::D;
    using Vec=Net::Vec;
    using Scores=Net::Scores;
    enum Kind { Off, Cnn, Resnet, Tcn };
    Kind kind=Off;
    unsigned h=0;
    int cut=0, sw=0, so=0, s1=0, s2=0, bias=0;
    Vec b{},b1{},b2{},out{};
    std::array<Vec,3*D> w{};
    std::array<Vec,H> first{};
    std::array<Vec,2*H> second{};

    bool active() const {return kind!=Off;}
    unsigned taps() const {return kind==Cnn?3:kind==Tcn?2:1;}
    void load(std::istream &in){
        std::string tag;
        in>>tag>>h>>cut>>sw>>so;
        if(tag=="cnn")kind=Cnn;
        else if(tag=="resnet")kind=Resnet;
        else if(tag=="tcn")kind=Tcn;
        else throw std::runtime_error("Unknown extra scorer "+tag);
        if(!h || h>H)throw std::runtime_error("Bad extra width");
        auto vector=[&](Vec &v){
            for(unsigned j=0;j<h;++j)in>>v[j];
        };
        for(unsigned i=0;i<taps()*D;++i)vector(w[i]);
        vector(b);
        vector(out);
        in>>bias;
        if(kind==Resnet){
            in>>s1>>s2;
            for(unsigned i=0;i<h;++i)vector(first[i]);
            vector(b1);
            for(unsigned i=0;i<h;++i)vector(second[i]);
            vector(b2);
        }else if(kind==Tcn){
            in>>s2;
            for(unsigned i=0;i<2*h;++i)vector(second[i]);
            vector(b1);
        }
        if(!in)throw std::runtime_error("Truncated extra scorer");
    }

    unsigned macs(unsigned t) const {
        return t*h*(taps()*D+1+(kind==Cnn?0:2*h));
    }
    unsigned latency(unsigned t) const {
        const unsigned a=(t*h+7)/8;
        unsigned cycles=Net::work(t*h)+2+Net::work(t*taps()*D*h)+1+a;
        if(kind==Tcn)cycles+=Net::work(2*t*h*h)+1+a;
        if(kind==Resnet)cycles+=2*(Net::work(t*h*h)+1+a)+a;
        return cycles;
    }
    unsigned rounds(unsigned t) const {return latency(t);}

    Vec encode(const pathmem::Snapshot &x, unsigned t) const {
        Vec v{};
        for(unsigned j=0;j<h;++j){
            int dot=0;
            for(unsigned k=0;k<taps();++k){
                int p=int(t)+(kind==Cnn?int(k)-1:-int(k));
                if(p<0 || unsigned(p)>=x.n)continue;
                for(unsigned i=0;i<D;++i)dot+=x.features[p][i]*w[k*D+i][j];
            }
            v[j]=Net::relu(Net::bounded(Net::scaled(dot,sw)+b[j]));
        }
        return v;
    }

    Vec residual(const Vec &v) const {
        Vec u{},y{};
        for(unsigned j=0;j<h;++j){
            int dot=0;
            for(unsigned i=0;i<h;++i)dot+=v[i]*first[i][j];
            u[j]=Net::relu(Net::bounded(Net::scaled(dot,s1)+b1[j]));
        }
        for(unsigned j=0;j<h;++j){
            int dot=0;
            for(unsigned i=0;i<h;++i)dot+=u[i]*second[i][j];
            int a=Net::bounded(Net::scaled(dot,s2)+b2[j]);
            // Align the skip to the final activation before rounding.
            y[j]=std::clamp(Net::divNearest(1024*v[j]+30*a,1024),0,127);
        }
        return y;
    }

    Vec dilated(const std::array<Vec,T> &v, unsigned t) const {
        Vec y{};
        for(unsigned j=0;j<h;++j){
            int dot=0;
            for(unsigned i=0;i<h;++i){
                dot+=v[t][i]*second[i][j];
                if(t>=2)dot+=v[t-2][i]*second[h+i][j];
            }
            y[j]=Net::relu(Net::bounded(Net::scaled(dot,s2)+b1[j]));
        }
        return y;
    }

    Scores scores(const pathmem::Snapshot &x) const {
        Scores result;
        result.fill(INT_MIN);
        if(!active())return result;
        std::array<Vec,T> v{};
        for(unsigned t=0;t<x.n;++t){
            v[t]=encode(x,t);
            Vec y=v[t];
            if(kind==Tcn)y=dilated(v,t);
            if(kind==Resnet)y=residual(v[t]);
            int dot=0;
            for(unsigned j=0;j<h;++j)dot+=y[j]*out[j];
            result[t]=Net::scaled(dot,so)+bias;
        }
        return result;
    }
};
} // namespace retain

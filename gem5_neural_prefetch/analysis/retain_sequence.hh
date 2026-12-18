// Fixed-point RNN, LSTM and self-attention scorers for paths that were
// published before the triggering miss. Recurrent state is per snapshot.
#pragma once
#include "retain_net.hh"

namespace retain {
struct Sequence {
    static constexpr unsigned D=Net::D,H=Net::H,T=Net::T;
    using Vec=Net::Vec;
    using Scores=Net::Scores;
    using Gates=std::array<int,4*H>;
    using Steps=std::array<Vec,T>;
    enum Kind { Off, Rnn, Lstm, Attention1, Attention2 };
    Kind kind=Off;
    unsigned h=0;
    int cut=0;
    int sw=0, so=0, sr=0, sqk=0, sc=0, inv=0, bias=0;
    Gates b{};
    Vec out{},read{};
    std::array<Gates,D> w{};
    std::array<Gates,H> recur{};
    std::array<std::array<int,2*H>,H> qk{};
    std::array<int,256> sigmoid{},tanhTable{},exponential{};

    bool active() const {return kind!=Off;}
    unsigned heads() const {return kind==Attention1?1:kind==Attention2?2:0;}
    unsigned gates() const {return kind==Lstm?4:1;}

    void load(std::istream &in){
        std::string tag;
        in>>tag>>h>>cut>>sw>>so;
        if(tag=="rnn")kind=Rnn;
        else if(tag=="lstm")kind=Lstm;
        else if(tag=="attention1")kind=Attention1;
        else if(tag=="attention2")kind=Attention2;
        else throw std::runtime_error("Unknown path sequence scorer "+tag);
        if(!h || h>H || (heads() && h%heads()))
            throw std::runtime_error("Bad path sequence width");
        const unsigned a=gates()*h;
        for(auto &row:w)for(unsigned j=0;j<a;++j)in>>row[j];
        for(unsigned j=0;j<a;++j)in>>b[j];
        for(unsigned j=0;j<h;++j)in>>out[j];
        in>>bias;
        if(heads()){
            in>>sqk>>sc>>inv;
            for(unsigned i=0;i<h;++i)for(unsigned j=0;j<2*h;++j)in>>qk[i][j];
            for(unsigned j=0;j<h;++j)in>>read[j];
            for(int &x:exponential)in>>x;
        }else{
            in>>sr;
            for(unsigned i=0;i<h;++i)for(unsigned j=0;j<a;++j)in>>recur[i][j];
            if(kind==Lstm)for(int &x:sigmoid)in>>x;
            for(int &x:tanhTable)in>>x;
        }
        if(!in)throw std::runtime_error("Truncated path sequence scorer");
    }

    unsigned macs(unsigned t) const {
        if(heads())return t*h*(D+2*h+2*t+2);
        return t*h*(gates()*(D+h)+1+(kind==Lstm?3:0));
    }
    unsigned latency(unsigned t) const {
        // The same MAC, LUT and reciprocal lanes as retain::Net. There is
        // one normalization per query per head, with no overlap between rows.
        if(heads()){
            unsigned token=Net::work(t*(h/heads()));
            return Net::work(t*D*h)+1+(t*h+7)/8+Net::work(2*t*h*h)+1+
                   heads()*t*(2*token+1+t+8+t+1)+Net::work(2*t*h)+2;
        }
        unsigned one=Net::work(gates()*h*h)+1+(gates()*h+7)/8;
        if(kind==Lstm)one+=Net::work(2*h)+(h+7)/8+Net::work(h);
        return Net::work(gates()*t*D*h)+1+t*one+Net::work(t*h)+2;
    }
    unsigned rounds(unsigned t) const {return latency(t);}

    void step(Gates &a,Vec &state,Vec &cell) const {
        // Finish all projections before overwriting any component of state.
        for(unsigned j=0;j<gates()*h;++j){
            int dot=0;
            for(unsigned i=0;i<h;++i)dot+=state[i]*recur[i][j];
            a[j]+=Net::bounded(Net::scaled(dot,sr));
        }
        for(unsigned j=0;j<h;++j){
            if(kind==Rnn){
                state[j]=tanhTable[Net::address(a[j])];
                continue;
            }
            const int f=sigmoid[Net::address(a[j])];
            const int add=sigmoid[Net::address(a[h+j])];
            const int emit=sigmoid[Net::address(a[2*h+j])];
            const int candidate=tanhTable[Net::address(a[3*h+j])];
            // Gate and candidate units are 1/127. Cell units are 1/1024.
            // Round the sum of both products only once.
            int64_t total=int64_t(f)*cell[j]*127+int64_t(add)*candidate*1024;
            cell[j]=Net::bounded(Net::divNearest(total,127*127));
            int value=tanhTable[Net::address(cell[j])];
            state[j]=Net::divNearest(emit*value,127);
        }
    }

    void attend(const Steps &v,unsigned n,Scores &logits) const {
        Steps q{},k{};
        for(unsigned t=0;t<n;++t)for(unsigned j=0;j<2*h;++j){
            int dot=0;
            for(unsigned i=0;i<h;++i)dot+=v[t][i]*qk[i][j];
            int y=std::clamp(Net::divNearest(Net::scaled(dot,sqk),32),-128,127);
            if(j<h)q[t][j]=y;
            else k[t][j-h]=y;
        }
        const unsigned width=h/heads();
        for(unsigned t=0;t<n;++t){
            Vec context{};
            for(unsigned base=0;base<h;base+=width){
                Scores dot{},mass{};
                int peak=INT_MIN,total=0;
                for(unsigned r=0;r<n;++r){
                    for(unsigned j=base;j<base+width;++j)dot[r]+=q[t][j]*k[r][j];
                    peak=std::max(peak,dot[r]);
                }
                for(unsigned r=0;r<n;++r){
                    int index=Net::divNearest(int64_t(peak-dot[r])*inv,1<<18);
                    mass[r]=exponential[std::min(255,index)];
                    total+=mass[r];
                }
                for(unsigned r=0;r<n;++r){
                    int p=Net::divNearest(255*mass[r],total);
                    for(unsigned j=base;j<base+width;++j)context[j]+=p*v[r][j];
                }
            }
            int score=0;
            for(unsigned j=0;j<h;++j){
                int y=std::clamp(Net::divNearest(context[j],255),0,127);
                score+=y*read[j];
            }
            logits[t]+=Net::scaled(score,sc);
        }
    }

    Scores scores(const pathmem::Snapshot &x) const {
        Scores logits;
        logits.fill(INT_MIN);
        if(!active() || !x.n)return logits;
        Steps v{};
        Vec state{},cell{};
        for(unsigned t=0;t<x.n;++t){
            Gates a{};
            for(unsigned j=0;j<gates()*h;++j){
                int dot=0;
                for(unsigned i=0;i<D;++i)dot+=x.features[t][i]*w[i][j];
                a[j]=Net::bounded(Net::scaled(dot,sw)+b[j]);
            }
            if(heads()){
                for(unsigned j=0;j<h;++j)v[t][j]=Net::relu(a[j]);
            }else{
                step(a,state,cell);
                v[t]=state;
            }
            int dot=0;
            for(unsigned j=0;j<h;++j)dot+=v[t][j]*out[j];
            logits[t]=Net::scaled(dot,so)+bias;
        }
        if(heads())attend(v,x.n,logits);
        return logits;
    }
};
} // namespace retain

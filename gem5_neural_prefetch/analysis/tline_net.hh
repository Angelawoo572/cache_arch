// One streaming timeline. Only step() advances the selected model's state.
// Inputs are four-bit measurements. Hidden vectors and weights use Q6,
// affine sums and logits Q12, and attention scores Q4.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tline {
using Features = std::array<uint8_t,16>;
using Options = std::array<std::array<uint8_t,8>,4>;
// Positive ages index earlier admitted events, not cycle counts.
using Edges = std::array<uint8_t,2>;

class Net {
    static constexpr int MaxH=8, MaxT=16;
    using Vec=std::array<int,MaxH>;
    using Ring=std::array<Vec,MaxT>;
    using Gates=std::array<int,4*MaxH>;
    using Weights=std::vector<int>;
    enum class Kind {MLP, Self, Dual, Cross, GRU, LSTM, TCN, TGNN};
    Kind kind=Kind::MLP;
    int h=0, length=0, layers=0;
    Weights source, bias, option, output, outBias;
    Weights query, key, project, relative, scale, recurrent, recBias;
    Weights filter, filterBias, message, strength;
    Weights tanhLut, sigmoidLut, expLut;
    Vec hidden{}, cell{};
    Ring memory{}, keys{};
    std::array<int,4> offsets{};
    int pos=0, count=0;

    static void read(std::istream &in, Weights &w, int size, int lo=-128, int hi=127) {
        w.resize(size);
        for(int &v:w)
            if(!(in>>v) || v<lo || v>hi)throw std::runtime_error("invalid timeline coefficient");
    }
    static int divRound(int v,int d){
        return v>=0 ? (v+d/2)/d : -((-v+d/2)/d);
    }
    // Floor ties upward. The largest product here fits a signed 32-bit word.
    static int shift(int v,int bits){return (v+(1<<(bits-1)))>>bits;}
    int act(int u)const{return tanhLut[std::clamp(shift(u,8),-128,127)+128];}
    int sig(int u)const{return sigmoidLut[std::clamp(shift(u,8),-128,127)+128];}
    template<size_t N>
    static int featureDot(const std::array<uint8_t,N>& x,const Weights &w,int i){
        int s=0;
        for(size_t j=0;j<N;++j)s+=((x[j]*64+7)/15)*w[i*N+j];
        return s;
    }
    int dot(const Vec &x,const Weights &w,int row)const{
        int s=0;
        for(int j=0;j<h;++j)s+=x[j]*w[row*h+j];
        return s;
    }
    int past(int age)const{return (pos-age)&(length-1);}
    int heads()const{return kind==Kind::Dual ? 2 : 1;}
    bool attention()const{return kind==Kind::Cross || kind==Kind::Self || kind==Kind::Dual;}
    bool gated()const{return kind==Kind::GRU || kind==Kind::LSTM;}
    int gates()const{return kind==Kind::GRU ? 3 : kind==Kind::LSTM ? 4 : 1;}

    Vec updateGated(const Gates &x){
        Gates u{};
        for(int i=0;i<gates()*h;++i)
            u[i]=dot(hidden,recurrent,i)+recBias[i];
        for(int i=0;i<h;++i){
            if(kind==Kind::GRU){
                int r=sig(x[i]+u[i]);
                int z=sig(x[h+i]+u[h+i]);
                int n=act(x[2*h+i]+shift(r*u[2*h+i],6));
                hidden[i]=shift((64-z)*n+z*hidden[i],6);
            }else{
                int input=sig(x[i]+u[i]);
                int forget=sig(x[h+i]+u[h+i]);
                int value=act(x[2*h+i]+u[2*h+i]);
                int show=sig(x[3*h+i]+u[3*h+i]);
                // Keep the cell at Q8 to preserve small updates.
                cell[i]=std::clamp(shift(forget*cell[i]+input*value*4,6),-32768,32767);
                hidden[i]=shift(show*act(cell[i]*16),6);
            }
        }
        return hidden;
    }

    Vec convolve(Vec x){
        // Layer i reads its own delay of 2^i chronological inputs.
        for(int l=0;l<layers;++l){
            const int d=1<<l;
            auto &delayed=memory[d-1+offsets[l]];
            Vec y{};
            for(int i=0;i<h;++i){
                int row=2*l*h+i;
                y[i]=act(filterBias[l*h+i]+dot(x,filter,row)+dot(delayed,filter,row+h));
            }
            delayed=x;
            offsets[l]=(offsets[l]+1)&(d-1);
            x=y;
        }
        return x;
    }

    Vec propagate(const Vec &v,const Edges &edges)const{
        Vec outputState{};
        for(int i=0;i<h;++i){
            int state=v[i]*64;
            for(int edge=0;edge<2;++edge){
                int lag=edges[edge];
                if(lag && lag<=count){
                    int msg=dot(memory[past(lag)],message,edge*h+i);
                    state+=shift(msg*strength[edge*length+lag-1],6);
                }
            }
            outputState[i]=act(state);
        }
        return outputState;
    }

    Vec attend(const Vec &x,const Vec &k,const Vec &v)const{
        // Self: the latest source can also attend to itself.
        // Cross: candidate queries see strictly earlier sources.
        const bool cross=kind==Kind::Cross;
        const int start=cross ? 1 : 0;
        const int n=std::min(count+1-start,length);
        Vec context{};
        if(n==0)return context;
        Vec q{};
        for(int i=0;i<h;++i)q[i]=act(dot(x,query,i));
        const int dim=h/heads();
        for(int head=0;head<heads();++head){
            int peak=-100000;
            std::array<int,MaxT> logits{};
            for(int j=0;j<n;++j){
                int age=j+start;
                const Vec &kj=age ? keys[past(age)] : k;
                int raw=0;
                for(int a=head*dim;a<(head+1)*dim;++a)raw+=q[a]*kj[a];
                int s=shift(raw*scale[0],16)+relative[head*length+j];
                logits[j]=s;
                peak=std::max(peak,s);
            }
            int norm=0;
            for(int j=0;j<n;++j){
                logits[j]=expLut[std::min(255,peak-logits[j])];
                norm+=logits[j];
            }
            for(int j=0;j<n;++j){
                int age=j+start;
                const Vec &vj=age ? memory[past(age)] : v;
                for(int a=head*dim;a<(head+1)*dim;++a)
                    context[a]+=logits[j]*vj[a];
            }
            for(int a=head*dim;a<(head+1)*dim;++a)context[a]=divRound(context[a],norm);
        }
        return context;
    }

  public:
    int width()const{return h;}
    int history()const{return length;}
    void reset(){
        hidden={};cell={};memory={};keys={};offsets={};
        pos=count=0;
    }
    void load(std::istream &in){
        std::string magic,name;
        if(!(in>>magic>>name>>h>>length) || magic!="TLINE1" ||
           (h!=2 && h!=4 && h!=8) || (length!=4 && length!=8 && length!=16))
            throw std::runtime_error("invalid timeline model shape");
        if(name=="mlp")kind=Kind::MLP;
        else if(name=="self")kind=Kind::Self;
        else if(name=="self2")kind=Kind::Dual;
        else if(name=="cross")kind=Kind::Cross;
        else if(name=="tcn")kind=Kind::TCN;
        else if(name=="tgnn")kind=Kind::TGNN;
        else if(name=="gru")kind=Kind::GRU;
        else if(name=="lstm")kind=Kind::LSTM;
        else throw std::runtime_error("unknown timeline model");
        layers=0;
        while((1<<layers)<length)++layers;
        read(in,source,gates()*h*16);
        read(in,bias,gates()*h,-32768,32767);
        read(in,option,h*8);
        read(in,output,h);
        read(in,outBias,1,-32768,32767);
        if(attention()){
            read(in,query,h*h);read(in,key,h*h);read(in,project,h*h);
            read(in,relative,heads()*length);
            read(in,scale,1,1,1024);
        }else if(gated()){
            read(in,recurrent,gates()*h*h);
            read(in,recBias,gates()*h,-32768,32767);
        }else if(kind==Kind::TCN){
            read(in,filter,2*layers*h*h);
            read(in,filterBias,layers*h,-32768,32767);
        }else if(kind==Kind::TGNN){
            read(in,message,2*h*h);
            read(in,strength,2*length,0,64);
        }
        read(in,tanhLut,256,-64,64);
        if(gated())read(in,sigmoidLut,256,0,64);
        if(attention())read(in,expLut,256,0,255);
        reset();
    }

    std::array<int,4> step(const Features &x,const Options &c,const Edges &edges){
        Gates sourceSum{};
        for(int i=0;i<gates()*h;++i)sourceSum[i]=featureDot(x,source,i)+bias[i];
        Vec v{},k{},context{},h0{};
        if(gated())v=updateGated(sourceSum);
        else for(int i=0;i<h;++i)v[i]=act(sourceSum[i]);
        if(kind==Kind::TCN)v=convolve(v);
        if(kind==Kind::TGNN)v=propagate(v,edges);
        const bool cross=kind==Kind::Cross;
        if(attention()){
            for(int i=0;i<h;++i)k[i]=act(dot(v,key,i));
            if(!cross){
                context=attend(v,k,v);
                for(int i=0;i<h;++i)h0[i]=dot(context,project,i);
            }
        }
        std::array<int,4> scores{};
        for(int j=0;j<4;++j){
            Vec u{};
            for(int i=0;i<h;++i)u[i]=featureDot(c[j],option,i)+v[i]*64;
            if(cross){
                Vec a{};
                for(int i=0;i<h;++i)a[i]=act(u[i]);
                context=attend(a,k,v);
                for(int i=0;i<h;++i)h0[i]=dot(context,project,i);
            }
            scores[j]=outBias[0];
            for(int i=0;i<h;++i)scores[j]+=output[i]*act(u[i]+h0[i]);
        }
        if(attention() || kind==Kind::TGNN){
            memory[pos]=v;
            keys[pos]=k;
            pos=(pos+1)&(length-1);
            count=std::min(length,count+1);
        }
        return scores;
    }

    // One serialized reservation per admitted event. Compute at maximum
    // history occupancy and degree, including both graph messages.
    unsigned macs()const{
        int n=16*h*gates()+4*(8+1)*h;
        if(gated())n+=gates()*h*h+3*h;
        if(kind==Kind::TCN)n+=2*layers*h*h;
        if(kind==Kind::TGNN)n+=2*(h*h+h);
        if(attention()){
            int q=kind==Kind::Cross ? 4 : 1;
            n+=h*h+q*(2*h*h+2*length*h);
        }
        return n;
    }
    unsigned cycles()const{
        auto mac=[](int n){return (n+31)/32;};
        auto act8=[](int n){return (n+7)/8;};
        // Read, source encoding, four candidate projections, output and max.
        int n=1+mac(16*h*gates())+mac(4*8*h)+act8(4*h)+mac(4*h)+2;
        if(!gated())n+=act8(h);
        else{
            n+=mac(gates()*h*h);
            if(kind==Kind::GRU)n+=act8(2*h)+mac(h)+act8(h)+mac(2*h);
            else n+=act8(4*h)+mac(2*h)+act8(h)+mac(h);
        }
        if(kind==Kind::TCN)n+=layers*(mac(2*h*h)+act8(h));
        if(kind==Kind::TGNN)n+=2+mac(2*h*h)+mac(2*h)+act8(h);
        if(attention()){
            // Heads and candidate queries share the same exponential and
            // reciprocal units. One row per cycle for the reduction and LUT.
            int q=kind==Kind::Cross ? 4 : 1;
            n+=mac(h*h)+act8(h);
            n+=q*(mac(h*h)+act8(h)+mac(h*h)+
                  heads()*(2*mac(length*h/heads())+2*length+8+act8(h/heads())));
            if(kind==Kind::Cross)n+=act8(4*h);
        }
        return n;
    }
};
} // namespace tline

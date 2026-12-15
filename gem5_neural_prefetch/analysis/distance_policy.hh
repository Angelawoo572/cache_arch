#pragma once
#include "distance_state.hh"
#include <cmath>
#ifdef DISTANCE_ENCODERS
#include "distance_layers.hh"
#endif
namespace dist {
struct Layer {
    unsigned rows=0,cols=0;
    std::vector<int> weight,bias;
    double factor=0;
    void load(std::istream &f,unsigned a,unsigned b){
        rows=a;cols=b;
        weight.resize(a*b);bias.resize(b);
        f>>factor;
        for(int &q:weight) f>>q;
        for(int &q:bias) f>>q;
    }
    void apply(const int *x,int *out,bool clip) const {
        std::copy(bias.begin(),bias.end(),out);
        for(unsigned j=0;j<rows;++j)
            for(unsigned k=0;k<cols;++k)
                out[k]+=x[j]*weight[j*cols+k];
        for(unsigned k=0;k<cols;++k) {
            int v=std::nearbyint(out[k]*32.0/factor);
            out[k]=clip?std::clamp(v,0,127):v;
        }
    }
};
struct Node {int f,threshold,left,right,choice,margin;};
struct Action {
    std::string family;
    int threshold=0;
    Layer l0,l1;
    std::vector<Node> tree;
#ifdef DISTANCE_ENCODERS
    enc::Eval encoder;
#endif
    void load(const std::string &type,const std::string &file,const Shape &z,int cut) {
        family=type;
        threshold=cut;
        if(family=="rule") return;
        std::ifstream f(file);
        if(!f) throw std::runtime_error("missing model "+file);
        if(family=="mlp"){
            unsigned h; f>>h;
            if(!h || h>MaxInputs) throw std::runtime_error("bad model width");
            l0.load(f,z.bins+3,h);
            l1.load(f,h,z.bins+1);
        } else if(family=="tree") {
            unsigned n;f>>n;
            tree.resize(n);
            for(auto &v:tree) f>>v.f>>v.threshold>>v.left>>v.right>>v.choice>>v.margin;
#ifdef DISTANCE_ENCODERS
        } else if(family=="encoder") {
            encoder.load(f);
            return;
#endif
        } else throw std::runtime_error("unknown model "+family);
        if(!f) throw std::runtime_error("incomplete model");
    }
    unsigned choose(const int8_t *x,const Shape &z,unsigned index,bool reset,bool cold) {
        (void)index;(void)reset;
        if(family=="rule"){
            unsigned b=std::max_element(x,x+z.bins)-x;
            if(x[b]==0||(!cold && x[z.bins]<threshold)) return z.bins;
            return b;
        }
        if(family=="tree"){
            unsigned i=0;
            while(tree[i].f>=0){
                auto &v=tree[i];
                i=x[v.f]<=v.threshold?v.left:v.right;
            }
            return tree[i].margin>=threshold?tree[i].choice:int(z.bins);
        }
#ifdef DISTANCE_ENCODERS
        if(family=="encoder") return encoder.choose(x,index,reset);
#endif
        int a[MaxInputs],h[MaxInputs],scores[MaxInputs];
        std::copy_n(x,z.bins+3,a);
        l0.apply(a,h,true);l1.apply(h,scores,false);
        unsigned winner=std::max_element(scores,scores+z.bins)-scores;
        return scores[winner]-scores[z.bins]>=threshold?winner:z.bins;
    }
};
struct Policy {
    const Record &r;
    Bank bank;
    Action model;
    Recent recent;
    std::ofstream dump;
    Entry *e=nullptr;
    Policy(const Record &rec,Shape z,const Source &src):r(rec),bank(z,src){}
    int pick(I i,bool available){
        int8_t x[MaxInputs];
        I at=r.commits[i].at;
        const auto &m=bank.src.meta[i];
        auto &z=bank.z;
        e=&bank.lookup(i,at,x);
        bool cold=true;
        if(model.family=="rule")
            for(unsigned j=0;j<e->n;++j)
                if(e->saved[j].guess && e->saved[j].handoff<at){cold=false;break;}
        unsigned winner=model.choose(x,z,z.index(m.pc),!e->n,cold);
        int d=available?recent.choose(z,m.line,winner):0;
        if(dump.is_open()) {
            dump.write(reinterpret_cast<const char*>(x),z.bins+3);
            dump.put(char(winner));
            dump.put(char(d));
        }
        return d;
    }
    void resolve(I i,int d,I ready,I slot){
        I at=r.commits[i].at;
        U line=bank.src.meta[i].line;
        bool sent=slot!=UINT32_MAX;
        // Keep an opportunity sample for a withdrawn proposal. It can add
        // distance evidence, never a reward for a line we did not send.
        if(sent) recent.push(line+d);
        e->add(bank.z,{line,at,sent?slot:ready,int8_t(sent?d:0),false});
    }
};
} // namespace dist

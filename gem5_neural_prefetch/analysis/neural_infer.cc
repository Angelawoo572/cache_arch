// Stream the same delayed, tagged commits as the scalar replay. No label input.
#define NEURAL_HISTORY_TEST
#include "neural_history.cc"

namespace {
using history::Step;
using history::Sequence;
using Value = int16_t; // Signed input, hidden 0..128, output logit -128..128.
using Scores = std::array<Byte,2>; // Utility, gap.

int divide(int numerator, int denominator) {
    int x=std::abs(numerator), q=x/denominator, twice=2*(x%denominator);
    if(twice>denominator || (twice==denominator && q%2)) ++q;
    return numerator<0 ? -q : q;
}

Value requantize(int acc, int shift, int low=0) {
    // Round to nearest, ties to even. The exporter bounds |acc| below 2^24.
    int result=0;
    if(shift>=0) {
        result=std::clamp(acc,-128,128)*(1<<std::min(shift,7));
    } else if(shift>-25) {
        unsigned n=-shift, x=std::abs(acc), half=1u<<(n-1);
        int y=(x+half-1+((x>>n)&1))>>n;
        result=acc<0 ? -y : y;
    }
    return std::clamp(result,low,128);
}

struct Layer {
    int inputs, outputs, shift;
    std::vector<Value> weights, result;
    std::vector<int> bias;

    Layer(std::istream &in,int fan,int units) {
        in>>inputs>>outputs>>shift;
        if(inputs!=fan || outputs!=units) throw std::runtime_error("wrong layer shape");
        weights.resize(inputs*outputs);
        bias.resize(outputs);
        result.resize(outputs);
        // Transpose once for contiguous dot products.
        for(int i=0;i<inputs;++i)
            for(int j=0;j<outputs;++j) in>>weights[j*inputs+i];
        for(auto &b:bias) in>>b;
    }

    const Value *run(const Value *x,int low=0) {
        for(int j=0;j<outputs;++j) {
            const Value *w=weights.data()+j*inputs;
            int acc=bias[j];
            for(int i=0;i<inputs;++i) acc+=x[i]*w[i];
            result[j]=requantize(acc,shift,low);
        }
        return result.data();
    }
};

struct Column {
    int index;
    std::vector<Value> lookup;

    Column(int k, int maximum, int unit) : index(std::max(k,0)) {
        bool cycles=(k>=15 && k<=20) || k==22 || k==31;
        int limit=k<0?2:cycles?4095:k==5?255:maximum;
        for(int raw=0;raw<=limit;++raw) {
            int value=k<0 ? int(raw==-1-k) : cycles ? 31-__builtin_clz(1u+raw)
                                     : k==5 ? raw-128 : raw;
            int q=divide(value*unit,maximum);
            lookup.push_back(std::clamp(q,-unit,std::min(unit,127)));
        }
    }
};

// First-layer partial dot products for one tap and output channel. Each
// timestep needs three small lookups and a single signed delta multiply.
struct Tap {
    int flags[32]{}, interval[13]{}, service[13]{}, delta=0;

    Tap(const Value *w,const std::vector<int> &fields) {
        for(int k:fields) {
            int a=*w++;
            if(k<5) {
                for(int j=0;j<32;++j) flags[j]+=127*((j>>k)&1)*a;
            } else if(k==7) {
                delta=a;
            } else {
                auto &table=k==5?interval:service;
                for(int j=0;j<=12;++j) table[j]=std::min(127,divide(j*128,12))*a;
            }
        }
    }

    int operator()(const Step &s) const {
        return flags[s.flags]+interval[s.interval]+service[s.service]+delta*(int(s.delta)-128);
    }
};

struct Temporal {
    int channels=0, history=0;
    std::vector<Layer> conv;
    std::vector<Tap> taps;
    std::vector<Value> cold, ring, work;
    std::vector<Step> previous;
    std::vector<unsigned> cursor;

    void first(Step before,Step now,Value *out) const {
        for(int c=0;c<channels;++c) {
            int acc=conv[0].bias[c]+taps[2*c](before)+taps[2*c+1](now);
            out[c]=requantize(acc,conv[0].shift);
        }
    }

    void load(std::istream &in,int depth,int width,int span,const std::vector<int> &fields,
              int slots) {
        channels=width;
        history=span;
        for(int i=0;i<depth;++i) conv.emplace_back(in,2*(i?width:fields.size()),width);
        for(int i=0;i<2*width;++i)
            taps.emplace_back(conv[0].weights.data()+i*fields.size(),fields);
        work.resize(std::max(2,span/2)*width);
        if(!slots) return; // The shuffled control has no incremental filter.

        // Earlier layers need 2,4,...,H/2 recent activations. Keep one final
        // vector for queries. Padded activations include each layer's bias.
        cold.resize((span-1)*width);
        first({}, {}, work.data());
        for(int i=1;i<depth;++i) {
            int delay=1<<i;
            for(int j=0;j<delay;++j)
                std::copy_n(work.data(),width,cold.data()+(delay-2+j)*width);
            std::copy_n(work.data(),width,work.data()+width);
            std::copy_n(conv[i].run(work.data()),width,work.data());
        }
        std::copy_n(work.data(),width,cold.data()+cold.size()-width);
        previous.resize(slots);
        cursor.resize(slots);
        ring.resize(slots*cold.size());
    }

    void publish(unsigned slot,bool reset,Step now) {
        Value *base=ring.data()+slot*cold.size();
        if(reset) {
            std::copy(cold.begin(),cold.end(),base);
            previous[slot]={};
            cursor[slot]=0;
        }
        first(previous[slot],now,work.data()+channels);
        previous[slot]=now;
        for(size_t i=1;i<conv.size();++i) {
            unsigned delay=1u<<i;
            Value *past=base+(delay-2+(cursor[slot]&(delay-1)))*channels;
            std::copy_n(past,channels,work.data());
            std::copy_n(work.data()+channels,channels,past);
            std::copy_n(conv[i].run(work.data()),channels,work.data()+channels);
        }
        std::copy_n(work.data()+channels,channels,base+cold.size()-channels);
        cursor[slot]=(cursor[slot]+1)&(history/2-1);
    }

    const Value *lookup(unsigned slot,bool hit) const {
        const Value *base=hit ? ring.data()+slot*cold.size() : cold.data();
        return base+cold.size()-channels;
    }

    // Diagnostic only. Permute valid steps in the suffix, then evaluate the
    // same filters directly, retaining only the ancestors of the final output.
    const Value *shuffle(Sequence seq,unsigned valid,uint32_t event) {
        uint32_t v=(event+1)*2654435761u;
        Step *s=seq.data()+seq.size()-history;
        for(unsigned i=std::min<unsigned>(valid,history);i>1;--i) {
            v^=v<<13; v^=v>>17; v^=v<<5;
            std::swap(s[history-i],s[history-i+v%i]);
        }
        for(int i=0;i<history;i+=2) first(s[i],s[i+1],work.data()+i/2*channels);
        for(size_t i=1;i<conv.size();++i) {
            for(int j=0;j<history>>(i+1);++j) {
                auto y=conv[i].run(work.data()+2*j*channels);
                std::copy_n(y,channels,work.data()+j*channels);
            }
        }
        return work.data();
    }
};

// All flat models read a suffix of the same published steps. Decode once
// per query at the scalar input scale. A missing tag gives an all-zero row.
using FlatRow = std::array<Value,8*history::Depth>;

void flatten(const Sequence &steps,unsigned span,FlatRow &row) {
    Value *p=row.end()-8*span;
    for(auto s=steps.end()-span;s!=steps.end();++s) {
        for(unsigned b=0;b<5;++b) *p++=32*((s->flags>>b)&1);
        *p++=divide(32*s->interval,12);
        *p++=divide(32*s->service,12);
        *p++=divide(int(s->delta)-128,4);
    }
}

struct Node { int left,right,feature,cut,utility,gap; };

struct Model {
    std::vector<Column> scalar;
    std::vector<Value> features;
    std::vector<Node> nodes;
    std::vector<Layer> layers;
    std::array<int,257> lut;
    Temporal temporal;
    bool shuffled;
    unsigned flatSpan=0;
    std::ofstream out;

    Model(const std::string &dir,const std::string &arg,int slots) {
        auto eq=arg.find('=');
        if(eq==std::string::npos) throw std::runtime_error("expected name=file");
        std::ifstream in(arg.substr(eq+1));
        in.exceptions(std::ios::failbit|std::ios::badbit);
        std::string arch;
        int span,kernel,depth,channels,hidden,heads,nx,nh,count;
        in>>arch>>span>>kernel>>depth>>channels>>hidden>>heads>>nx>>nh;
        shuffled=arch=="shuffled";
        bool tcn=arch=="tcn" || shuffled;
        if(arch=="flat") {
            if(span<1 || unsigned(span)>history::Depth || nh!=8 || channels || kernel || depth)
                throw std::runtime_error("invalid flat history shape");
            flatSpan=span;
        }
        if(heads!=2 || (tcn && (kernel!=2 || span!=(1<<depth))) || (!tcn && !flatSpan && span))
            throw std::runtime_error("expected dual-head tree, MLP or causal binary TCN");
        std::vector<int> ids(nx),fields(nh);
        for(int &k:ids) in>>k;
        for(int k:ids) {
            int maximum;
            in>>maximum;
            scalar.emplace_back(k,maximum,arch=="tree"?128:32);
        }
        for(int &k:fields) in>>k;
        if(flatSpan && fields!=std::vector<int>{0,1,2,3,4,5,6,7})
            throw std::runtime_error("flat history field order");
        int fan=nx+channels+8*flatSpan;
        features.resize(fan);
        for(int &q:lut) in>>q;
        in>>count;
        if(arch=="tree") {
            nodes.resize(count);
            for(auto &n:nodes) in>>n.left>>n.right>>n.feature>>n.cut>>n.utility>>n.gap;
        } else {
            if(count!=(tcn?depth:0)+2) throw std::runtime_error("wrong neural depth");
            if(tcn) temporal.load(in,depth,channels,span,fields,shuffled?0:slots);
            layers.emplace_back(in,fan,hidden);
            layers.emplace_back(in,hidden,heads);
        }
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out.open(dir+"/"+arg.substr(0,eq)+".u8",std::ios::binary);
    }

    Scores score(const Features &x,unsigned slot,unsigned valid,const Sequence *seq,uint32_t event,
                 const FlatRow &flat) {
        Value *p=features.data();
        for(auto &c:scalar)
            *p++=c.lookup[std::min<size_t>(x[c.index],c.lookup.size()-1)];
        if(!nodes.empty()) {
            int i=0;
            while(nodes[i].left>=0) {
                auto &n=nodes[i];
                i=features[n.feature]<=n.cut ? n.left : n.right;
            }
            return {Byte(nodes[i].utility),Byte(nodes[i].gap)};
        }
        if(flatSpan) std::copy(flat.end()-8*flatSpan,flat.end(),p);
        if(temporal.channels) {
            auto y=shuffled ? temporal.shuffle(valid?seq[slot]:Sequence{},valid,event)
                            : temporal.lookup(slot,valid!=0);
            std::copy_n(y,temporal.channels,p);
        }
        auto logits=layers[1].run(layers[0].run(features.data()),-128);
        return {Byte(lut[128+logits[0]]),Byte(lut[128+logits[1]])};
    }
};
} // namespace

#ifndef NEURAL_INFER_TEST
int main(int argc,char **argv) {
    if(argc<9) throw std::runtime_error("infer window period slots shift delay fifo outdir name=model.txt [...]");
    std::string dir=std::string(argv[1])+"/";
    U period=std::stoull(argv[2]);
    unsigned slots=std::stoul(argv[3]);
    State state(slots,std::stoul(argv[4]),std::stoul(argv[5]),std::stoul(argv[6]));
    std::vector<Model> models;
    std::vector<Sequence> seq;
    FlatRow flat{},cold{};
    unsigned span=0;
    for(int i=8;i<argc;++i) {
        models.emplace_back(argv[7],argv[i],slots);
        span=std::max(span,models.back().flatSpan);
        if(models.back().shuffled || span) seq.resize(slots);
    }

    auto publish=[&](const Entry &e) {
        unsigned slot=&e-state.table.data();
        Byte mask=1 | ((e.gap&1)<<1) | ((e.late&1)<<2) | ((e.stride&1)<<3) | ((e.spp&1)<<4);
        Step now{mask,history::encode(e.lastInterval),history::encode(e.lastService),Byte(e.step)};
        for(auto &m:models)
            if(m.temporal.channels && !m.shuffled) m.temporal.publish(slot,e.used==1,now);
        if(!seq.empty()) {
            auto &s=seq[slot];
            if(e.used==1) s={};
            std::move(s.begin()+1,s.end(),s.begin());
            s.back()=now;
        }
    };

    auto occ=read<Pressure>(dir+"occupancy.bin");
    std::ifstream anchors(dir+"anchors.bin",std::ios::binary),signals(dir+"signals.bin",std::ios::binary);
    U pos=0,n=0;
    Header h;
    Signal s;
    while(anchors.read(reinterpret_cast<char*>(&h),sizeof h)) {
        if(!signals.read(reinterpret_cast<char*>(&s),sizeof s)) throw std::runtime_error("signals");
        while(pos<occ.size() && occ[pos].tick<h.tick) ++pos;
        auto x=state.query(h,s,h.tick/period,pos?occ[pos-1].packed:0,publish);
        unsigned slot=&state.slot(s.consumer)-state.table.data();
        if(span && x[7]) flatten(seq[slot],span,flat);
        for(auto &m:models) {
            Scores q=m.score(x,slot,x[7],seq.data(),n,x[7]?flat:cold);
            m.out.write(reinterpret_cast<const char*>(q.data()),q.size());
        }
        ++n;
    }
    if(!anchors.eof() || !n) throw std::runtime_error("anchors");
    for(auto &m:models) m.out.close();
}
#endif

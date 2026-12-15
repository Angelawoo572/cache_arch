#pragma once
// Incremental INT8 temporal readout for an admitted commit. The score uses
// published features only. A later state write is independent of issuer grant.
#include "distance_layers.hh"
#include <fstream>
#include <utility>

class StreamA {
    static constexpr unsigned MaxDim=24, MaxSteps=8, MaxChan=4, MaxLayers=3;
    using Vec=std::array<int,MaxDim>;
    struct Slot {
        Vec prior{}, visible{};
        // Layer l reads the input to that layer from 2^l updates ago.
        std::array<Vec,MaxSteps> rings{};
    };
    struct Update {
        unsigned slot=0, cycle=0;
        Vec value{};
        bool valid=false;
    };
    std::vector<Slot> state;
    Slot cold;
    std::vector<Update> pending;
    enc::Layer conv[MaxLayers], projection, output;
    unsigned levels=0, steps=0, channels=0, hidden=0, latency=0;
    unsigned bins=0, current=0, history=0;
    Vec currentIndex{},historyIndex{},context{};
    int newest=-1;
    uint32_t rng=1;
    bool shuffled=false;

    void accept(Vec &tap,Vec &v,unsigned layer) const {
        int pair[2*MaxDim];
        unsigned n=conv[layer].rows/2;
        std::copy_n(tap.begin(),n,pair);
        std::copy_n(v.begin(),n,pair+n);
        tap=v;
        conv[layer].apply(pair,v.data());
    }

    Vec increment(Slot &s,const Vec &h) {
        Vec v=h;
        if(shuffled) {
            // A timing-matched diagnostic only. Random reordering requires explicit
            // history and recomputation, which is also tested at its full cost.
            std::move(s.rings.begin()+1,s.rings.begin()+steps,s.rings.begin());
            s.rings[steps-1]=h;
            auto batch=s.rings;
            for(unsigned i=steps;i>1;--i) {
                rng^=rng<<13;
                rng^=rng>>17;
                rng^=rng<<5;
                std::swap(batch[i-1],batch[rng%i]);
            }
            for(unsigned j=0;j<levels;++j) {
                for(unsigned i=0;i<(steps>>(j+1));++i) {
                    auto tap=batch[2*i];
                    auto right=batch[2*i+1];
                    accept(tap,right,j);
                    batch[i]=right;
                }
            }
            return batch[0];
        }
        accept(s.prior,v,0);
        for(unsigned j=1;j<levels;++j) {
            unsigned distance=1u<<j;
            auto *base=s.rings.data()+distance-2;
            auto tap=base[0];
            std::move(base+1,base+distance,base);
            base[distance-1]=v;
            accept(tap,v,j);
        }
        return v;
    }
public:
    uint64_t updates=0, drops=0, reads=0;
    unsigned peak=0;
    void load(const std::string &path){
        *this=StreamA{};
        std::ifstream in(path);
        unsigned slots,cap;
        if(!(in>>bins>>steps>>channels>>hidden>>shuffled>>slots>>cap>>latency>>rng>>current>>history))
            throw std::runtime_error("missing stream A image "+path);
        if((steps!=0 && steps!=2 && steps!=4 && steps!=8) || !slots || !cap ||
           (steps && (channels==0 || channels>MaxChan)) || (!steps && channels) ||
           hidden>MaxDim || bins+6>MaxDim || current+channels>MaxDim || history>MaxDim)
            throw std::runtime_error("invalid stream A shape");
        for(unsigned i=0;i<current;++i) in>>currentIndex[i];
        for(unsigned i=0;i<history;++i) in>>historyIndex[i];
        state.resize(slots);
        pending.resize(cap);
        // Initialize each ring with the exact result for a zero-padded prefix.
        Vec v{};
        for(unsigned n=steps;n>1;n>>=1) {
            auto &filter=conv[levels];
            filter.load(in,2*(levels?channels:history),channels);
            if(levels && !shuffled) {
                unsigned span=1u<<levels;
                std::fill_n(cold.rings.begin()+span-2,span,v);
            }
            auto tap=v;
            accept(tap,v,levels++);
        }
        cold.visible=v;
        std::fill(state.begin(),state.end(),cold);
        if(hidden) projection.load(in,current+channels,hidden);
        output.load(in,hidden?hidden:current+channels,bins+1,true);
        if(!in) throw std::runtime_error("incomplete stream A image");
    }
    void set_context(int gap,int late,int interval) {
        context[0]=gap*127;
        context[1]=late*127;
        context[2]=(127*interval+6)/12;
    }
    void publish_at(unsigned cycle){
        if(newest>=0) {
            auto &u=pending[newest];
            u.cycle=cycle;
            u.valid=cycle!=UINT32_MAX;
            newest=-1;
        }
    }
    std::pair<int,int> query(const int8_t *x,unsigned slot,bool reset,unsigned at,bool available=true) {
        auto &s=state.at(slot);
        newest=-1;
        if(reset) s=cold;
        // Multiple writes can become visible in one lookup. Take the latest.
        unsigned latest=0,count=0;
        if(steps) for(unsigned i=0;i<pending.size();++i) {
            auto &p=pending[i];
            if(p.valid && p.slot==slot && reset) p.valid=false;
            if(p.valid && p.cycle<at) {
                // For non-query slots, writes are retired below in timestamp order.
                if(p.slot==slot) {
                    if(p.cycle>=latest) {s.visible=p.value;latest=p.cycle;}
                    p.valid=false;
                }
            }
        }
        if(steps) {
            for(;;) {
                int ix=-1;
                unsigned time=at;
                for(unsigned i=0;i<pending.size();++i)
                    if(pending[i].valid && pending[i].cycle<time) {time=pending[i].cycle;ix=i;}
                if(ix<0) break;
                auto &p=pending[ix];
                state.at(p.slot).visible=p.value;
                p.valid=false;
            }
        }
        if(!available) return {0,-257};
        auto code=[&](unsigned i){return enc::Eval::q5(i<bins+3?int(x[i]):context[i-bins-3]);};
        Vec cur{},hid{},scores{};
        for(unsigned i=0;i<current;++i) cur[i]=code(currentIndex[i]);
        std::copy_n(s.visible.begin(),channels,cur.begin()+current);
        if(hidden) projection.apply(cur.data(),hid.data());
        output.apply(hidden?hid.data():cur.data(),scores.data(),false,true);
        ++reads;
        if(steps) {
            for(unsigned i=0;i<pending.size();++i) {
                if(!pending[i].valid && newest<0) newest=int(i);
                count+=pending[i].valid;
            }
            if(newest<0) ++drops;
            else {
                Vec h{};
                for(unsigned i=0;i<history;++i) h[i]=code(historyIndex[i]);
                pending[newest]={slot,at+latency,increment(s,h),true};
                ++updates;
                peak=std::max(peak,count+1);
            }
        }
        int b=std::max_element(scores.begin(),scores.begin()+bins)-scores.begin();
        return {b,scores[b]-scores[bins]};
    }
};

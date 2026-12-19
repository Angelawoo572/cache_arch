// A field is learned only when a retired word names the next visit exactly.
#pragma once
#include "successor.hh"

namespace relay {
using successor::U;
using successor::B;
using successor::Input;
constexpr unsigned Features=8, Window=16, Entries=16, Slots=8;
// Watch slots that exist. Only a walk from a far checkpoint uses those past
// the first eight. This bit of a continuation hint marks such a walk.
constexpr unsigned Watches=32, FarWalk=1u<<30;
struct Offer {
    unsigned n=0;
    std::array<unsigned,2> word{};
    std::array<Input,2> features{};
};
struct History {
    struct Row {
        unsigned tag=0;
        std::array<B,Window> past{}; // 0 for no link, 1..8 for the observed word
        unsigned n=0;
        void update(B code){
            for(unsigned i=Window-1;i;--i) past[i]=past[i-1];
            past[0]=code;
            n=std::min(Window,n+1);
        }
        Offer candidates() const {
            std::array<unsigned,9> cnt{}, recent{}, age{};
            age.fill(Window);
            for(unsigned i=0;i<n;++i){
                unsigned w=past[i];
                ++cnt[w];
                recent[w]+=i<Window/4;
                age[w]=std::min(age[w],i);
            }
            Offer q;
            for(unsigned k=0;k<2;++k){
                unsigned best=0,other=0;
                for(unsigned w=1;w<=8;++w) if(cnt[w] && (!k || w!=q.word[0]+1)){
                    if(!best || cnt[w]>cnt[best] || (cnt[w]==cnt[best] && age[w]<age[best]))
                        best=w;
                }
                if(!best)break;
                for(unsigned w=1;w<=8;++w)if(w!=best)other=std::max(other,cnt[w]);
                auto bin=[](unsigned z){return B(std::min(15u,z));};
                q.word[k]=best-1;
                q.features[k]={bin(cnt[best]),bin(other),bin(cnt[0]),bin(n),
                    bin(recent[best]),bin(age[best]),B(past[0]==best?15:0),bin(n-cnt[0])};
                ++q.n;
            }
            return q;
        }
    };
    struct Write {U due;unsigned tag;B code;};
    std::array<Row,Entries> rows{};
    std::deque<Write> writes;
    std::array<U,3> value{};
    std::array<B,3> word{};
    U src=0;
    unsigned owner=0, fields=0;
    U drops=0;
    bool valid=false;

    static unsigned key(U pc,U va){return (unsigned(uint16_t(pc))<<6)|(va&63);}
    Row &row(unsigned tag){return rows[(tag^(tag>>6)^(tag>>10))&(Entries-1)];}
    void publish(U now){
        while(!writes.empty() && writes.front().due<now){
            auto w=writes.front();
            writes.pop_front();
            auto &r=row(w.tag);
            if(r.tag!=w.tag){r={};r.tag=w.tag;}
            r.update(w.code);
        }
    }
    Offer read(U now,U pc,U va){
        publish(now);
        auto tag=key(pc,va);
        auto &r=row(tag);
        return r.n && r.tag==tag?r.candidates():Offer{};
    }
    void retire(U now,U pc,U va,U v,unsigned bytes){
        publish(now);
        if(!valid || (va>>6)!=src){
            if(valid){
                B code=0;
                for(unsigned k=0;k<fields;++k)
                    if(value[k]==va){code=word[k]+1;break;}
                U due=writes.empty()?now+3:std::max(now+3,writes.back().due+1);
                if(writes.size()<Slots)writes.push_back({due,owner,code});else ++drops;
            }
            valid=true;owner=key(pc,va);src=va>>6;fields=0;
        }
        if(bytes==8 && !(va&7) && fields<value.size()){
            word[fields]=(va&63)/8;
            value[fields++]=v;
        }
    }
};

struct Decision {
    unsigned mask=0;
    U ready=0;
};

struct Watch {
    U pa=0, seq=0, ready=0, expires=0;
    unsigned mask=0, left=0;
    bool fromDemand=false, far=false;
};

struct Relay {
    History history;
    successor::Mlp net;
    unsigned level=0, width=0, depth=0, jumpDepth=0;
    std::array<Watch,Watches> pending{};
    unsigned watches=Slots;
    // Cycles a far walk waits for its line. Every other watch waits 1,024.
    U patience=1024;
    U portFree=0, full=0, merges=0, lapsed=0, farFull=0;
    bool active() const {return net.hidden;}
    void load(std::istream &in){
        std::string path;
        if(!(in>>path>>level>>width>>depth>>jumpDepth) || level<2 || level>3 ||
           !width || width>2 || depth>16 || jumpDepth>16 || (!depth&&!jumpDepth))
            throw std::runtime_error("Invalid field policy");
        std::ifstream f(path);
        net.load(f,Features);
    }
    unsigned choose(const Offer &q)const{
        int first=-1, score=0;
        unsigned mask=0;
        for(unsigned i=0;i<q.n;++i){
            int s=net.score(q.features[i]);
            if(s<net.cut)continue;
            if(first<0 || s>score){first=i;score=s;}
            mask|=1u<<q.word[i];
        }
        return width==1 && first>=0 ? 1u<<q.word[first] : mask;
    }
    void arm(U now,U pa,U seq,Decision d,unsigned depthLeft,bool demand,bool far=false){
        if(!depthLeft || !d.mask)return;
        Watch *slot=nullptr;
        // Other watches keep to the first slots, so they cannot crowd out a far walk.
        const unsigned limit=far?watches:Slots;
        for(unsigned i=0;i<watches;++i){
            auto &w=pending[i];
            if(!w.mask || now>w.expires){if(i<limit)slot=&w;}
            else if(w.pa==pa){
                // One watch per line. A far walk takes over the watch of another.
                if(far && !w.far)w={pa,seq,d.ready,now+patience,d.mask,depthLeft,false,true};
                ++merges;return;
            }
        }
        if(!slot){++full;farFull+=far;return;}
        *slot={pa,seq,d.ready,now+(far?patience:U(1024)),d.mask,depthLeft,demand,far};
    }
    Watch take(U now,U pa){
        for(auto &w:pending)if(w.mask && w.pa==pa){
            auto copy=w;w={};
            if(now<=copy.expires)return copy;
            ++lapsed;
        }
        return {};
    }
    static int hint(unsigned mask,unsigned remaining,bool far=false){
        return remaining?int((far?FarWalk:0u)|(remaining<<8)|mask):0;
    }
};
} // namespace relay

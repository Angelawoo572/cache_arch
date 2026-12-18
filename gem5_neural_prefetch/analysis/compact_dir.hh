// Each bank indexes one more high bit. One row takes eight bytes.
#pragma once
#include "bst_detect.hh"
#include "qfield.hh"
#include "successor.hh"
#include <deque>
#include <vector>
#include <stdexcept>

namespace cmpwalk {
struct Offer {
    unsigned n=0;
    qfield::Tokens token{};
    std::array<U,4> line{};
    std::array<unsigned,4> depth{}, age{};
};
struct PrefixBank {
    struct Write { U when, row; unsigned set; };
    unsigned bits=0, precision=0;
    std::vector<U> rows;
    std::deque<Write> pending;
    void reset(unsigned b,unsigned p){
        bits=b;precision=p;rows.assign(1u<<b,0);pending.clear();
    }
    void publish(U now){
        while(!pending.empty() && pending.front().when<now){
            auto &w=pending.front();
            rows[w.set]=w.row;
            pending.pop_front();
        }
    }
    static constexpr U Tag=(U(1)<<41)-1;
    // VA[46:6], two four-bit endpoints, depth, timestamp, source and valid.
    static U pack(U va,unsigned lo,unsigned hi,unsigned depth,unsigned time,bool mem){
        return (va>>6) | (U(lo)<<41) | (U(hi)<<45) |
               (U(std::min(depth,31u))<<49) | (U(time&255)<<54) |
               (U(mem)<<62) | (U(1)<<63);
    }
    bool write(U now,U ordered,Interval range,U va,unsigned depth,unsigned time,bool mem,
               unsigned &drops){
        unsigned cell=ordered>>(64-bits);
        // Round inward. Use subinterval units to avoid overflow at UINT64_MAX.
        unsigned shift=64-bits-precision;
        U lo=std::max(range.lo, U(cell)<<(64-bits));
        U hi=std::min(range.hi, ordered | (~U(0)>>bits));
        U mask=(U(1)<<shift)-1;
        U l=(lo>>shift)+bool(lo&mask);
        U end=(hi>>shift)+((hi&mask)==mask);
        if((ordered>>shift)<l || (ordered>>shift)>=end)return false;
        unsigned leaf=(1u<<precision)-1;
        U entry=pack(va,l&leaf,(end-1)&leaf,depth,time,mem);
        publish(now);
        if(pending.size()>=4){++drops;return false;}
        U when=now+2;
        if(!pending.empty())when=std::max(when,pending.back().when+1);
        pending.push_back({when,entry,cell});
        return true;
    }
};

struct Directory {
    std::array<PrefixBank,4> banks;
    unsigned first=0,count=0,precision=0,time=0;
    U epoch=0;
    void setup(unsigned bits,unsigned n,unsigned p){
        if(bits<1 || bits>12 || !n || n>4 || bits+n>16 || p>4)
            throw std::runtime_error("invalid subtree directory");
        first=bits;count=n;precision=p;clear(0);
    }
    void clear(U gen){
        epoch=gen;time=0;
        // A change of root, scalar layout or ordering clears the valid bits.
        for(unsigned j=0;j<count;++j)banks[j].reset(first+j,precision);
    }
    unsigned observe(U now,U key,U gen,Interval range,U va,unsigned depth,bool mem,unsigned &drops){
        if(gen!=epoch || va<4096 || va>=(U(1)<<47))return 0;
        unsigned writes=0;
        for(unsigned i=0;i<count;++i)
            writes+=banks[i].write(now,key,range,va,depth,time,mem,drops);
        return writes;
    }
    Offer lookup(U now,U ordered,U gen,bool mem,unsigned service){
        if(gen!=epoch)clear(gen);
        ++time;
        Offer o;
        const unsigned mask=(1u<<precision)-1;
        for(unsigned i=0;i<count;++i){
            auto &b=banks[i];
            b.publish(now);
            U e=b.rows[ordered>>(64-b.bits)];
            unsigned part=(ordered>>(64-b.bits-precision))&mask;
            unsigned lo=(e>>41)&15, hi=(e>>45)&15;
            if(!(e>>63) || part<lo || part>hi)continue;
            U addr=(e&PrefixBank::Tag)<<6;
            if(std::find(o.line.begin(),o.line.begin()+o.n,addr)!=o.line.begin()+o.n)continue;
            unsigned d=(e>>49)&31,age=(time-unsigned(e>>54))&255;
            unsigned j=o.n++;
            while(j && age<o.age[j-1]){
                o.line[j]=o.line[j-1];o.depth[j]=o.depth[j-1];o.age[j]=o.age[j-1];
                o.token[j]=o.token[j-1];--j;
            }
            o.line[j]=addr;o.depth[j]=d;o.age[j]=age;
            auto &t=o.token[j];
            t[0]=mem;t[1]=successor::logbin(service);t[2]=first;t[3]=precision;
            t[4]=(ordered>>(64-first-4))&15;
            t[6]=d/2;t[7]=b.bits;t[8]=lo;t[9]=hi;t[10]=part-lo;t[11]=hi-part;
            t[12]=successor::logbin(age);t[13]=(e>>62)&1;
        }
        for(unsigned j=0;j<o.n;++j)o.token[j][5]=o.n;
        return o;
    }
};
} // namespace cmpwalk

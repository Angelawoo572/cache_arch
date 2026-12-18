// Exact input reuse. No cached pointer or field index.
#pragma once
#include "relay.hh"
namespace retain {
struct Memo {
    using U=uint64_t;
    struct Entry {U bits=0;unsigned n=0,permit=0;};
    Entry row{},pending{};
    U publish=0;
    bool enabled=false;
    static U key(const relay::Offer &x){
        U bits=0;
        for(unsigned i=0;i<x.n;++i)for(unsigned j=0;j<relay::Features;++j)
            bits=(bits<<4)|x.features[i][j];
        return bits;
    }
    bool read(U now,const relay::Offer &x,unsigned &mask){
        if(!enabled || !x.n)return false;
        if(pending.n && publish<now){row=pending;pending={};}
        if(row.n!=x.n || key(x)!=row.bits)return false;
        mask=0;
        for(unsigned i=0;i<x.n;++i)if(row.permit&(1u<<i))
            mask|=1u<<x.word[i];
        return true;
    }
    void offer(U ready,const relay::Offer &x,unsigned mask){
        if(!enabled || !x.n || pending.n)return;
        pending={key(x),x.n,0};
        for(unsigned i=0;i<x.n;++i)if(mask&(1u<<x.word[i]))pending.permit|=1u<<i;
        publish=ready;
    }
};
}

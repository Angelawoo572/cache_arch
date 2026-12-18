// Causal association table for A. No training targets or workload IDs here.
#pragma once
#include "successor.hh"
#include <limits>

namespace tline {
using successor::U;
using successor::B;
using successor::logbin;
using Vec = std::array<B,16>;
using Choices = std::array<std::array<B,8>,4>;
using Links = std::array<B,2>;
struct Layout {
    unsigned slots=0, first=0, spacing=0, replacement=0;
    unsigned length() const {return first+3*spacing;}
    void read(std::istream &in){
        if(!(in>>slots>>first>>spacing>>replacement) || !slots || (slots&(slots-1))
           || !first || !spacing || length()>64 || replacement>2)
            throw std::runtime_error("Invalid timeline configuration");
    }
};
struct Match {
    Vec x{};
    Choices c{};
    Links links{};
    std::array<U,4> line{};
    U pc=0, src=0, time=0, age=0;
};

class Memory {
    struct Visit {
        U line=0,at=0;
        uint16_t pc=0;
        B cost=0;
        bool linked=false;
    };
    struct Row {
        uint16_t pc=0;
        U src=0;
        uint32_t time=0,position=0;
        B service=0,prev=0;
        bool valid=false;
        std::array<U,4> line{};
        std::array<B,4> stable{},serviceTo{},gap{},links{};
    };
    struct Pending {Row row; U ready;unsigned slot;};
    struct Mark {uint16_t pc; U src,time;std::array<U,4> line;};
    std::deque<Mark> history;
    std::deque<Visit> path;
    std::deque<Pending> queue;
    std::vector<Row> rows;
    std::array<U,3> values{};
    unsigned fields=0;
    U readAt=std::numeric_limits<U>::max(), retired=0;
    static uint32_t hash(uint16_t pc,U line){
        uint32_t h=successor::hash(pc,line<<6);
        h^=h>>16;h^=h<<7;h^=h>>9;
        // Use a different ordering from the existing short jump table.
        h^=h<<13;h^=h>>17;h^=h<<5;
        return h;
    }
    static B signature(uint16_t pc){return (pc^(pc>>4)^(pc>>8)^(pc>>12))&15;}
    static B distance(U a,U b){return logbin(a>b?a-b:b-a);}
    void publish(U at){
        while(!queue.empty()&&queue.front().ready<at){
            auto &w=queue.front();
            auto &old=rows[w.slot];
            bool same=old.valid && w.row.pc==old.pc && w.row.src==old.src;
            bool keep=false;
            if(!same && old.valid && layout.replacement){
                auto a=hash(old.pc,old.src),b=hash(w.row.pc,w.row.src);
                keep=(a>b);
                if(layout.replacement==2 && old.links.back()!=w.row.links.back())
                    keep=old.links.back()>w.row.links.back();
            }
            if(!keep){
                if(same)for(unsigned j=0;j<4;++j)
                    if(old.line[j]==w.row.line[j])
                        w.row.stable[j]=std::min(15,old.stable[j]+1);
                old=w.row;
                ++writes;
            }
            queue.pop_front();
        }
    }
    void offer(U at){
        // One extra predecessor visit for context. Each target is a real
        // observed future line, even when the incoming edge was not a pointer.
        const auto &src=path[1];
        Row r;
        r.valid=true;r.pc=src.pc;r.src=src.line;r.position=uint32_t(retired);
        r.time=uint32_t(at);r.service=src.cost;r.prev=signature(path[0].pc);
        unsigned n=0,linked=0;
        for(unsigned i=1;i<=layout.length();++i){
            linked+=path[i].linked;
            if(i!=layout.first+n*layout.spacing)continue;
            const auto &v=path[i+1];
            r.line[n]=v.line;r.serviceTo[n]=v.cost;r.gap[n]=logbin(v.at-src.at);
            r.links[n]=B((linked*15)/i);
            ++n;
        }
        if(queue.size()>=8){++dropped;return;}
        U ready=at+3;
        if(!queue.empty())ready=std::max(ready,queue.back().ready+1);
        queue.push_back({r,ready,hash(r.pc,r.src)&(layout.slots-1)});
    }
  public:
    U writes=0,dropped=0,conflicts=0;
    Layout layout;
    bool active()const{return !rows.empty();}
    void setup(Layout l){layout=l;rows.resize(l.slots);}
    void resetCounts(){writes=dropped=conflicts=0;}
    void commit(U at,U pc,U va,U val,U service){
        publish(at);++retired;
        const auto line=va>>6;
        if(path.empty() || path.back().line!=line){
            if(!path.empty())for(unsigned k=0;k<fields;++k)
                if(values[k] && (values[k]>>6)==line)path.back().linked=true;
            path.push_back({line,at,uint16_t(pc),logbin(service),false});
            fields=0;
            if(path.size()>=layout.length()+2){
                offer(at);
                path.pop_front();
            }
        }
        if(fields<values.size())values[fields++]=val;
    }
    bool lookup(U now,U pc,U va,Match &m){
        publish(now);
        if(now==readAt){++conflicts;return false;}
        readAt=now;
        U line=va>>6;
        uint16_t tag=uint16_t(pc);
        const auto &r=rows[hash(tag,line)&(layout.slots-1)];
        if(!r.valid || r.pc!=tag || r.src!=line)return false;
        m.time=now;m.pc=tag;m.src=line;m.line=r.line;
        m.age=uint32_t(retired-r.position);
        B lag=logbin(uint32_t(now-r.time));
        const auto &v=path.back();
        B chain=0;
        for(unsigned i=0;i<fields;++i)
            if(values[i] && (values[i]>>6)==line)chain=15;
        unsigned same=0,linked=0;
        for(unsigned i=0;i<history.size();++i){
            const auto &q=history[i];
            if(!same && q.pc==tag)same=i+1;
            if(!linked && std::find(q.line.begin(),q.line.end(),line)!=q.line.end())linked=i+1;
        }
        m.links={B(same),B(linked)};
        m.x={signature(tag),signature(v.pc),B(tag==v.pc?15:0),B(r.prev==signature(v.pc)?15:0),
             distance(v.line,line),B(line<v.line?15:0),B((line>>6)==(v.line>>6)?15:0),chain,
             v.cost,r.service,logbin(now-v.at),lag,
             logbin(m.age>>4),B(history.empty()?0:logbin(now-history.front().time)),
             B(same?16-same:0),B(linked?16-linked:0)};
        for(unsigned j=0;j<4;++j){
            U dst=r.line[j];
            m.c[j]={B(j*5),distance(line,dst),B(dst<line?15:0),B((line>>6)==(dst>>6)?15:0),
                    r.serviceTo[j],r.stable[j],r.gap[j],r.links[j]};
        }
        return true;
    }
    void accept(const Match &m){
        if(history.size()>=16)history.pop_back();
        history.push_front({uint16_t(m.pc),m.src,m.time,m.line});
    }
};
} // namespace tline

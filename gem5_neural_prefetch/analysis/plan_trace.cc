// Build separate observation, delayed payload and future-label streams.
#include "plan_types.hh"
#include "discover_online.hh"
#include <unordered_map>
#include <map>
#include <set>

namespace plan {
struct Meta {U event,tick,pc,line;};
struct Layout {
    U base,start,first;
    I votes=0;
    bool diverse=false;
};
struct Image {
    std::vector<U> csr;
    std::vector<Layout> maps;
    I size;
    U verified=0,conflicts=0;
    explicit Image(std::string file,const std::vector<Load> &l) {
        std::ifstream in(file,std::ios::binary);
        in.exceptions(std::ios::failbit|std::ios::badbit);
        in.seekg(9);
        U vertices;
        in.read(reinterpret_cast<char*>(&vertices),8);
        csr.resize(vertices+1);
        in.read(reinterpret_cast<char*>(csr.data()),8*csr.size());
        size=file.find(".wsg")!=std::string::npos?8:4;
        // Relocate the immutable external memory image. Only simulated
        // responses use this mapping. No PC or policy feature depends on it.
        std::map<std::pair<U,U>,Layout> vote;
        for(I i=0;i<l.size();++i) {
            const auto &z=l[i];
            if(!discover::pointer(z) || z.va%8 || z.value%size) continue;
            for(I k=1;k<=std::min(8u,i);++k){
                const auto &b=l[i-k];
                if(b.bytes!=8 || b.value%8 || b.value>z.va) continue;
                U index=(z.va-b.value)/8;
                if(index>=csr.size() || z.value<=size*csr[index]) continue;
                U start=z.value-size*csr[index];
                if(start%8) continue;
                auto &m=vote[{b.value,start}];
                if(!m.votes) m={b.value,start,z.value,0,false};
                m.votes++;
                m.diverse|=z.value!=m.first;
            }
        }
        // Some code keeps the array base in a register. Locate a run
        // of adjacent immutable pointer words in the external graph by
        // its relative offsets, then verify the entire relocated array.
        std::map<U,U> sequence;
        for(auto &z:l) if(discover::pointer(z)&&!(z.va%8)&&!(z.value%size)){
            if(sequence.size()>131072)break;
            sequence.emplace(z.va,z.value);
        }
        auto startRun=sequence.begin();
        unsigned runs=0;
        while(startRun!=sequence.end() && runs<4) {
            auto end=startRun; ++end;
            while(end!=sequence.end() && end->first==std::prev(end)->first+8 &&
                  end->second>=std::prev(end)->second && end->second-std::prev(end)->second<8*1024*1024)++end;
            if(std::distance(startRun,end)>=32 && startRun->second!=std::prev(end)->second){
                ++runs;
                for(size_t j=0;j+32<=csr.size();++j) {
                    auto p=startRun;
                    for(unsigned k=0;k<32;++k,++p){
                        if(p->second-startRun->second!=size*(csr[j+k]-csr[j]))break;
                        if(k==31) {
                            U origin=startRun->first-j*8, start=startRun->second-csr[j]*size;
                            auto &v=vote[{origin,start}];
                            v={origin,start,startRun->second,v.votes+32,true};
                        }
                    }
                }
            }
            startRun=end;
        }
        std::vector<Layout> candidates;
        for(auto &v:vote) if(v.second.votes>=4 && v.second.diverse) candidates.push_back(v.second);
        std::sort(candidates.begin(),candidates.end(),[](auto &a,auto &b){return a.votes>b.votes;});
        unsigned tried=0;
        for(auto &m:candidates) {
            if(++tried>10) break;
            if(maps.size()>=4) break;
            if(std::any_of(maps.begin(),maps.end(),[&](auto &a){
                return std::max(a.base,m.base)-std::min(a.base,m.base)<8*csr.size();})) continue;
            U ok=0,bad=0;
            for(auto &z:l) {
                if(z.bytes!=8 || z.va%8 || z.va<m.base || (z.va-m.base)/8>=csr.size()) continue;
                if(z.value==m.start+size*csr[(z.va-m.base)/8]) ++ok;
                else ++bad;
            }
            if(!bad && ok>=4) {maps.push_back(m);verified+=ok;}
            else conflicts+=bad;
            if(candidates.size()>64 && m.votes<16) break;
        }
    }
    U word(U addr) const {
        if(addr%8) return 0;
        for(auto &m:maps) if(addr>=m.base && (addr-m.base)/8<csr.size())
            return m.start+size*csr[(addr-m.base)/8];
        return 0;
    }
};
struct Access {U line; I ordinal,frag;};
struct Hit {U pc,previous,tick; I id,due;};
struct Audit {
    std::unordered_map<U,std::vector<Hit>> byLine;
    std::unordered_map<U,std::vector<U>> byPC;
    U horizon;
    I gaps=0;
    Audit(const std::vector<Load>& l,const std::vector<Byte> &mask,U period,U base,U h):horizon(h*period) {
        std::vector<I> id(l.size());
        std::vector<Access> use;
        use.reserve(l.size());
        for(I i=0;i<l.size();++i) {
            auto &x=l[i];
            if(x.gap()) {id[i]=2*gaps++;byPC[x.pc].push_back(x.issue);}
            if(!x.issue)continue;
            use.push_back({x.va>>6,i,0});
            if((x.va&63)+x.bytes>64)use.push_back({(x.va>>6)+1,i,1});
        }
        for(auto &kv:byPC)std::sort(kv.second.begin(),kv.second.end());
        std::sort(use.begin(),use.end(),[&](const Access &a,const Access &b){
            if(a.line!=b.line)return a.line<b.line;
            if(l[a.ordinal].issue!=l[b.ordinal].issue)return l[a.ordinal].issue<l[b.ordinal].issue;
            return a.ordinal<b.ordinal;
        });
        U last=Never,prev=0;
        for(auto &v:use){
            auto &x=l[v.ordinal];
            if(last!=v.line){last=v.line;prev=0;}
            if(x.gap() && (mask[v.ordinal]&(1u<<v.frag))){
                U limit=x.service && x.issue>=x.service?(x.issue-x.service)/period:0;
                byLine[v.line].push_back({x.pc,prev,x.issue,id[v.ordinal]+v.frag,I(limit>base?limit-base:0)});
            }
            prev=x.issue;
        }
    }
    bool risk(U pc,U t)const{
        auto it=byPC.find(pc);if(it==byPC.end())return false;
        auto &v=it->second;
        auto j=std::upper_bound(v.begin(),v.end(),t);
        return j!=v.end() && *j-t<=horizon;
    }
    Response check(U target,U pc,U t)const{
        Response r{target,missing,0};
        if(!target)return r;
        auto found=byLine.find(target>>6);
        if(found==byLine.end())return r;
        auto &v=found->second;
        auto j=std::upper_bound(v.begin(),v.end(),t,[](U a,const Hit &b){return a<b.tick;});
        if(j!=v.end()&&j->tick-t<=horizon && j->pc==pc && j->previous<t){
            r.id=j->id;r.due=j->due;
        }
        return r;
    }
};
struct Recent {
    U pc=0,va=0;
    I at=0,gapAt=0,interval=0,service=0,used=0;
    std::array<I,4> mask{};
    void add(const Load &l,I t,I cost){
        if(pc!=l.pc){*this={};pc=l.pc;}
        va=l.va;
        interval=used? std::min(4095u,interval?(3*interval+t-at)/4:t-at):0;
        at=t;
        service=std::min(4095u,service?(3*service+cost+2)/4:cost);
        if(l.gap())gapAt=t;
        for(I i=0;i<4;++i)mask[i]=((mask[i]<<1)|(i?((l.flags>>i)&1):l.gap()))&65535;
        used=std::min(16u,used+1);
    }
    void context(X &x,I t)const{
        x[3]=feat(__builtin_popcount(mask[0]&255),8);
        x[4]=feat(__builtin_popcount(mask[0]>>8),8);
        for(I j=1;j<4;++j)x[4+j]=feat(__builtin_popcount(mask[j]),16);
        x[8]=logfeat(interval);x[9]=logfeat(service);x[10]=logfeat(t-at);
        x[11]=gapAt?logfeat(t-gapAt):0;x[18]=feat(used,16);
    }
};
struct Context {
    std::array<Recent,32> table{};
    Recent &get(U pc){return table[(pc^(pc>>5)^(pc>>11))&31];}
};
// Materialize one relation stream at a time. Online replay can keep this
// in process so five equivalent traces do not require five disk images.
void generate(const std::string &w,const std::string &tag,const std::string &d,
              const std::vector<Load> &l,const Audit &labels,const Image &memory,
              U period,U base,U delay,std::vector<Opportunity> &events,
              std::vector<Outcomes> &outcomes,std::ostream *report=nullptr){
    auto cycle=[&](U t){return I(ceilDiv(t,period)-base);};
    auto edges=read<discover::Edge>(d+"edges_"+tag+".bin");
    Context state;
    events.clear();
    outcomes.clear();
    std::vector<Byte> risk;
    events.reserve(edges.size());outcomes.reserve(edges.size());
    U eligible=0,known=0,good=0;
    I pos=0;
    for(auto &edge:edges){
        auto &z=l.at(edge.ordinal);
        assert(edge.producer==z.pc && z.bytes==8);
        I at=cycle(z.commit);
        while(pos<edge.ordinal && cycle(l[pos].commit)+delay<at){
            auto &p=l[pos++];
            state.get(p.pc).add(p,cycle(p.commit),ceilDiv(p.service,period));
        }
        auto &source=state.get(z.pc);
        I srv=source.pc==z.pc?source.service:I(ceilDiv(z.service,period));
        X x{};x[1]=127;
        auto &history=state.get(edge.consumer);
        if(history.pc==edge.consumer)history.context(x,at);
        x[12]=edge.confidence/2;x[13]=feat(edge.support,16);x[14]=logfeat(edge.age);
        x[15]=feat(edge.stride,64);x[16]=source.pc==z.pc?byteStep(z.va,source.va):0;
        x[21]=std::min(127,int(edge.pad));x[17]=feat(z.va&63,63);x[19]=feat(edge.alternatives,8);x[23]=logfeat(srv);
        Opportunity q{edge.consumer,z.va,at,std::max(1u,srv),x,edge.stride,edge.displacement,edge.ordinal};
        events.push_back(q);
        risk.push_back(labels.risk(q.pc,z.commit));
        Outcomes result{};
        for(unsigned k=0;k<result.size();++k){
            U value=k?(q.stride?memory.word(q.word(k)):0):z.value;
            result[k]=labels.check(value?value+q.offset:0,q.pc,z.commit);
            if(k) {++eligible;known+=value!=0;good+=result[k].id!=missing;}
        }
        outcomes.push_back(result);
    }
    if(report){
        save(d+"offers_"+tag+".bin",events);
        save(d+"labels_"+tag+".bin",outcomes);
        save(d+"risk_"+tag+".bin",risk);
        (*report)<<w<<','<<tag<<','<<memory.maps.size()<<','<<memory.verified<<','<<labels.gaps<<','
                 <<events.size()<<','<<eligible<<','<<known<<','<<good<<'\n';
    }
}
void build(int argc,char **argv){
    if(argc<9)throw std::runtime_error("window period enable horizon graph split delay edges...");
    std::string w=argv[1],d="raw/plan/"+w+"/",r="raw/m11/"+w+"/";
    U period=std::stoull(argv[2]),base=std::stoull(argv[3])/period/16*16;
    U horizon=std::stoull(argv[4]),delay=std::stoull(argv[7]);
    auto l=read<Load>(r+"load.bin");
    Audit labels(l,read<Byte>(r+"fragments.bin"),period,base,horizon);
    Image memory(argv[5],l);
    std::vector<Byte> arisk;
    for(auto &m:read<Meta>("raw/address/"+w+"/history_meta.bin"))
        arisk.push_back(labels.risk(m.pc,m.tick));
    if(std::string(argv[6])=="initial"){
        save(d+"a_risk.bin",arisk);
        std::vector<std::array<U,2>> issues;
        for(auto &x:l) if(x.gap() && x.issue/period>=base)issues.push_back({x.pc,ceilDiv(x.issue,period)-base});
        save(d+"gap_times.bin",issues);
    }
    for(int f=8;f<argc;++f) {
        std::string tag=argv[f];
        std::vector<Opportunity> events;
        std::vector<Outcomes> outcomes;
        generate(w,tag,d,l,labels,memory,period,base,delay,events,outcomes,&std::cout);
    }
}
} // namespace plan
#ifndef PLAN_TRACE_TEST
int main(int argc,char **argv){plan::build(argc,argv);}
#endif

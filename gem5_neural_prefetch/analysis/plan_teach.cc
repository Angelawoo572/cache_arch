// A fixed behavior policy collects labels. One action is compared with
// the same local queue without it, keeping the next P/F launches unchanged.
#include "plan_features.hh"
namespace plan {
struct Credit {I id,other;};
struct Log {
    const Record &r;
    I h;
    std::vector<Label> rows;
    std::vector<Credit> ids;
    std::vector<I> count;
    explicit Log(const Record &data,I horizon):r(data),h(horizon),count(2*r.gaps.size()){}
    I record(X x,bool risk,Byte kind,I at){
        bool fit=r.start && at+h+32<r.start;
        if(!fit && (at<r.start||at+h+32>=r.bus.last)) return missing;
        rows.push_back({x,Byte(risk),Byte(fit?0:r.start?1:2),kind,0,0});
        ids.push_back({missing,missing});
        return rows.size()-1;
    }
    void win(I i,I id,I parent=missing){
        if(i==missing||id==missing||ids[i].id!=missing)return;
        ids[i]={id,parent};++count.at(id);
    }
    void finalize(){
        for(I i=0;i<ids.size();++i) {
            auto [id,parent]=ids[i];
            if(id==missing)continue;
            float val=1.f/count[id];
            rows[i].credit+=val;
            if(parent!=missing && rows[parent].split==rows[i].split)rows[parent].credit+=val;
        }
    }
    int next(Calendar cal,I pos,I at)const{
        int useful=0;
        for(I p=pos;p<r.events.size()&&r.events[p].at<at+32;++p){
            const auto &t=r.events[p];
            if(t.tap==Commit||!cal.admit(t.at,readyCycle(t.at,t.tap,r.cfg),r.bus.last,t.width))continue;
            for(I j=p?r.events[p-1].end:0;j<t.end;++j){
                auto &e=r.pf[j];
                useful+=e.issue<=at+h && e.deadline>=cal.slots[e.lane];
            }
        }
        return useful;
    }
    I issue(I index,Calendar &cal,I pos,I at,I ready){
        Calendar old=cal;
        if(!cal.admit(at,ready,r.bus.last,1))return missing;
        if(index!=missing)rows[index].credit-=std::max(0,next(old,pos,at)-next(cal,pos,at));
        return cal.slots[0];
    }
};
void teach(int argc,char **argv) {
    auto r=load(argc,argv);
    std::string d="raw/plan/"+std::string(argv[1])+"/";
    I k,n,h,bins,width,stride,depth,decay;
    std::cin>>k>>n>>h>>bins>>width>>stride>>depth>>decay;
    auto b=read<Opportunity>(d+"offers_counter.bin");
    auto y=read<Outcomes>(d+"labels_counter.bin");
    auto risk=read<Byte>(d+"risk_counter.bin");
    Future future(d);
    auto features=read<Frame>(r.old+"features.bin");
    auto arisk=read<Byte>(d+"a_risk.bin");
    dist::Source src(r);
    dist::Shape z{bins,width,stride,depth,decay,n,h};
    dist::Bank bank(z,src);
    dist::Recent recent;
    Calendar cal(r.bus,r.cfg);
    Log log(r,h);
    Live live;
    I bi=0,ci=0,pos=0;
    using Reply=std::array<I,3>;
    std::priority_queue<Reply,std::vector<Reply>,std::greater<Reply>> queue;
    while(pos<r.events.size()||bi<b.size()||!queue.empty()){
        I pt=pos<r.events.size()?r.events[pos].at:missing;
        I bt=bi<b.size()?b[bi].at:missing;
        I ct=queue.empty()?missing:queue.top()[0];
        if(pt<=std::min(bt,ct)){
            auto &t=r.events[pos++];
            if(t.tap!=Commit){
                cal.admit(pt,readyCycle(pt,t.tap,r.cfg),r.bus.last,t.width);
                continue;
            }
            auto m=src.meta[ci];
            int8_t f[dist::MaxInputs];
            auto &e=bank.lookup(ci,pt,f);
            int bin=std::max_element(f,f+z.bins)-f;
            int delta=recent.choose(z,m.line,bin);
            I ready=readyCycle(pt,Commit,r.cfg)+r.cfg.decision;
            I slot=missing;
            if(delta){
                X x=local(features[ci],z,f,delta);
                live.observe(x,cal,pt,m.pc,m.line+delta);
                I row=log.record(x,arisk[ci],0,pt);
                slot=log.issue(row,cal,pos,pt,ready);
                if(slot!=missing){
                    recent.push(m.line+delta);
                    live.add(m.pc,m.line+delta,slot+1);
                    for(I j=ci?r.commits[ci-1].end:0;j<r.commits[ci].end;++j){
                        auto &edge=r.edges[j];
                        if(edge.delta==delta&&edge.deadline>=slot)log.win(row,edge.id);
                    }
                }
            }
            e.add(z,{m.line,pt,slot==missing?ready:slot,int8_t(slot==missing?0:delta),false});
            ++ci;
        }else if(bt<=ct){
            I i=bi++;
            auto &q=b[i];
            if(!k||!q.stride) {queue.push({bt,i,missing});continue;}
            X x=remote(q,k,false);
            live.observe(x,cal,bt,q.pc,q.word(k)>>6);
            I row=log.record(x,risk[i],1,bt);
            I slot=log.issue(row,cal,pos,bt,bt+13);
            if(slot!=missing){
                live.add(q.pc,q.word(k)>>6,slot+q.service);
                queue.push({slot+q.service,i,row});
            }
        }else{
            auto [at,i,parent]=queue.top();queue.pop();
            auto &q=b[i];
            I j=(!k||!q.stride)?0:k;
            auto &actual=y[i][j];
            if(!actual.target)continue;
            X x=remote(q,j,true);
            live.observe(x,cal,at,q.pc,actual.target>>6);
            I row=log.record(x,future.risk(q.pc,at,h),2,at);
            I slot=log.issue(row,cal,pos,at,at+12);
            if(slot!=missing){
                live.add(q.pc,actual.target>>6,slot+1);
                if(actual.due>=slot)log.win(row,actual.id,parent);
            }
        }
    }
    log.finalize();
    save(d+"router.bin",log.rows);
    std::cout<<"rows\n"<<log.rows.size()<<"\n";
}
} // namespace plan
int main(int argc,char **argv){plan::teach(argc,argv);}

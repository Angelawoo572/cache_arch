#include "distance_policy.hh"
int main(int argc,char **argv) {
    using namespace dist;
    Record r=load(argc,argv);
    Ledger observed(r),uniform(r,128);
    Source src(r);
    Timing time;
    std::string key,type,file,trace;
    Shape z{};
    int cut,both;
    std::cout<<"key,service,"<<Stats::fields()<<'\n';
    while(std::cin>>key>>type>>file>>z.bins>>z.width>>z.stride>>z.depth>>z.decay>>z.slots>>z.horizon
             >>cut>>time.delay>>time.work>>time.shared>>both>>trace) {
        for(auto *s:{&observed,&uniform}){
            if(s->service==128 && !both) continue;
            Policy act(r,z,src);
            act.model.load(type,file,z,cut);
            if(trace!="-" && s->service<0) {
                act.dump.exceptions(std::ios::badbit|std::ios::failbit);
                act.dump.open(r.dir+trace,std::ios::binary);
            }
            Stats a=simulate(r,*s,act,time,0,key.rfind("hold_",0)==0);
            std::cout<<key<<','<<s->service<<',';
            a.print(std::cout);
        }
    }
    if(!std::cin.eof()) throw std::runtime_error("bad simulation profile");
}

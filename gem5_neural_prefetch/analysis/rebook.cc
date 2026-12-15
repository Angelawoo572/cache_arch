#include "rebook.hh"
int main(int argc,char **argv) {
    using namespace rebook;
    Record r=load(argc,argv);
    Ledger observed(r),uniform(r,128);
    std::string key,file;
    Timing t;
    int frozen,both;
    std::cout<<"name,service,"<<Stats::fields()<<'\n';
    while(std::cin>>key>>file>>t.delay>>t.work>>t.shared>>frozen>>both>>t.addP>>t.addF) {
        rebook::Fixed p;
        if(file=="none") p.actions.resize(r.commits.size());
        else p.actions=read<int8_t>(r.dir+file);
        if(p.actions.size()!=r.commits.size()) throw std::runtime_error("bad action file "+file);
        for(auto *s:{&observed,&uniform}) {
            if(!both && s->service==128) continue;
            Stats a=simulate(r,*s,p,t,frozen);
            std::cout<<key<<','<<s->service<<',';
            a.print(std::cout);
        }
    }
    if(!std::cin.eof()) throw std::runtime_error("bad sweep input");
}

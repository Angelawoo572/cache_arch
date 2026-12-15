// Replay every original tap and interleave read-only B producer queries.
#include "b_indicator.hh"
#include "discover_online.hh"
using namespace study;
using indicator::Score;
struct Signal {
    U pc,address,consumer,value;
    I service;
    Byte outcome,width,relations,form;
};
static_assert(sizeof(Signal)==40);

struct Stream {
    std::string name;
    std::vector<discover::Edge> edges;
    std::vector<Score> scores;
    Stream(const std::string &dir,std::string tag):
        name(tag),edges(read<discover::Edge>(dir+"edges_"+name+".bin")) {
        scores.reserve(edges.size());
    }
};
int main(int argc,char **argv){
    if(argc<8)throw std::runtime_error("window period shift delay scores weights tags...");
    std::string w=argv[1],dir="raw/plan/"+w+"/",obs="raw/m12/"+w+"/";
    U period=std::stoull(argv[2]);
    std::ifstream file(argv[6]);
    indicator::Frozen model(file,std::stoul(argv[3]),std::stoul(argv[4]));
    std::vector<Stream> streams;
    for(int i=7;i<argc;++i)streams.emplace_back(dir,argv[i]);
    std::ifstream events(obs+"anchors.bin",std::ios::binary);
    std::ifstream signals(obs+"signals.bin",std::ios::binary);
    auto frozen=read<Score>(argv[5]);
    Header h;
    Signal s;
    U event=0,commits=0;
    I next=UINT32_MAX;
    for(auto &r:streams)if(!r.edges.empty())next=std::min(next,r.edges.front().ordinal);
    while(events.read(reinterpret_cast<char*>(&h),sizeof h)){
        if(!signals.read(reinterpret_cast<char*>(&s),sizeof s))throw std::runtime_error("signals");
        U t=h.tick/period;
        Score actual{};
        if(h.tap==Commit){
            if(commits==next){
                next=UINT32_MAX;
                U consumer=Never;
                Score value{};
                for(auto &r:streams){
                    if(r.scores.size()==r.edges.size())continue;
                    const auto &edge=r.edges[r.scores.size()];
                    if(edge.ordinal==commits){
                        if(edge.producer!=s.pc || s.width!=8 || !edge.age)
                            throw std::runtime_error("unaligned B producer");
                        if(consumer!=edge.consumer){
                            consumer=edge.consumer;
                            value=model.producer(t,consumer,s.address,s.width,s.service);
                        }
                        r.scores.push_back(value);
                    }
                    if(r.scores.size()<r.edges.size())
                        next=std::min(next,r.edges[r.scores.size()].ordinal);
                }
            }
            actual=model.commit(t,s.pc,s.address,s.width,s.service,s.relations,s.outcome);
            ++commits;
        }else if(h.tap==Producer){
            actual=model.producer(t,s.consumer,s.address,s.width,s.service,s.relations);
        }else{
            actual=model.fill(t,s.consumer,s.address,s.width,s.relations);
        }
        auto original=frozen.at(event);
        if(actual.utility!=original.utility || actual.risk!=original.risk)
            throw std::runtime_error("legacy score mismatch "+w+" at "+std::to_string(event));
        ++event;
    }
    if(!events.eof() || event!=frozen.size())throw std::runtime_error("stream length");
    for(auto &r:streams){
        if(r.scores.size()!=r.edges.size())throw std::runtime_error("edge count");
        std::string path=dir+"ind_"+r.name+".bin";
        if(std::filesystem::exists(path)){
            auto old=read<Score>(path);
            if(old.size()!=r.scores.size())throw std::runtime_error("old count");
            for(I i=0;i<old.size();++i)
                if(old[i].utility!=r.scores[i].utility || old[i].risk!=r.scores[i].risk)
                    throw std::runtime_error("old score mismatch");
        }else{
            std::ofstream out(path,std::ios::binary);
            out.exceptions(std::ios::failbit|std::ios::badbit);
            out.write(reinterpret_cast<const char*>(r.scores.data()),2*r.scores.size());
            out.close();
        }
        std::cout<<w<<','<<r.name<<','<<event<<','<<commits<<','<<model.drops<<','<<r.scores.size()<<'\n';
    }
}

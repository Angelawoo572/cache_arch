// Inference reads only the feature stream, event time and frozen gate images.
#define M12_REPLAY_TEST
#include "indicator_replay.cc"
using namespace m12;
using namespace study;
using X=std::array<uint16_t,32>;

struct Node {
    int left,right,column,cut;
    std::array<unsigned,5> out{};
};
struct Gate {
    std::vector<Node> nodes;
    int outputs;
    explicit Gate(std::string path) {
        std::ifstream f(path);
        int n;
        if (!(f>>n>>outputs) || n<=0 || (outputs!=1 && outputs!=5))
            throw std::runtime_error("bad gate "+path);
        nodes.resize(n);
        for (auto &r:nodes) {
            f>>r.left>>r.right>>r.column>>r.cut;
            for (int j=0;j<outputs;++j) f>>r.out[j];
        }
        if (!f) throw std::runtime_error("incomplete image");
    }
    const Node &leaf(const X &x) const {
        int i=0;
        for (;;) {
            const Node &r=nodes[i];
            if (r.left<0) return r;
            i=x[r.column]<=r.cut?r.left:r.right;
        }
    }
};
int main(int argc,char **argv) {
    if(argc<7) throw std::runtime_error("directory images period m11dir enable key=image ...");
    std::string dir=std::string(argv[1])+"/", images=std::string(argv[2])+"/";
    U period=std::stoull(argv[3]);
    auto features=read<X>(dir+"x32.bin");
    auto h=read<Header>(dir+"anchors.bin");
    size_t n=features.size();
    if(h.size()!=n) throw std::runtime_error("feature length");
    std::vector<Byte> q(n),lanes(n),eligible(n),react(n),recent(n),port(n);
    U next=0;
    for(size_t i=0;i<n;++i) {
        const X &x=features[i];
        assert((h[i].size!=0)==(x[0]!=Fill || x[23]>0));
        if(!h[i].size) continue;
        eligible[i]=1;
        react[i]=x[0]==Commit?x[8]:x[9];
        recent[i]=255*(x[10]+x[11])/std::max(1,int(x[7]));
        U t=ceilDiv(h[i].tick,period);
        if(t>=next) {
            port[i]=1;
            next=t+1;
        }
    }
    std::unordered_map<std::string,std::vector<Byte>> scores;
    auto save=[&](const std::string &key,const auto &v){scores[key+".u8"]=v;};
    save("all",eligible);
    save("react",react);
    save("recent",recent);
    std::vector<Byte> single(n);
    bool same=std::string(argv[6])=="--same";
    bool paired=same || std::string(argv[6])=="--paired";
    for(int a=6+int(paired);a<argc;++a) {
        std::string pair=argv[a];
        auto sep=pair.find('=');
        std::string key=pair.substr(0,sep);
        Gate gate(images+pair.substr(sep+1)+".txt");
        for(size_t i=0;i<n;++i) {
            if (!eligible[i]) {q[i]=0;continue;}
            const auto &v=gate.leaf(features[i]).out;
            if(gate.outputs==1) q[i]=v[0];
            else {
                q[i]=(v[1]+v[2]+1)/2;
                lanes[i]=std::clamp((4*v[4]+v[1]/2)/std::max(1u,v[1]),1u,4u);
            }
        }
        save(key,q);
        if(gate.outputs>1) save("lanes",lanes);
        if(key=="joint"||key=="portable"||key=="credit"||key=="lean"||key=="lean_credit"||key=="gap") {
            for(size_t i=0;i<n;++i) single[i]=port[i]?q[i]:0;
            save(key+"_one",single);
        }
    }
    if(scores.count("lean.u8")) {
        std::ifstream table(dir+"widths.txt");
        unsigned widths[3];
        if(!(table>>widths[0]>>widths[1]>>widths[2])) throw std::runtime_error("tap widths");
        std::vector<Byte> variable(n);
        for(size_t i=0;i<n;++i) variable[i]=widths[features[i][0]];
        save("bytap",variable);
    }
    std::cout<<n<<" "<<std::count(eligible.begin(),eligible.end(),1)<<" "
             <<std::count(port.begin(),port.end(),1)<<"\n";
    // Only a small audit sample leaves memory. It is never used in scoring.
    if(scores.count("unseen.u8")) {
        auto sample=read<I>(dir+"sample.bin");
        std::ofstream checks(dir+"audit.bin",std::ios::binary);
        for(int j=6;j<=argc;++j) {
            std::string arg=j==argc?"lanes":argv[j];
            const auto &v=scores.at(arg.substr(0,arg.find('='))+".u8");
            for(size_t i=0;i<sample.size();i+=64) checks.put(char(v.at(sample[i])));
        }
        checks.close();
        if(!checks) throw std::runtime_error("score sample");
    }
    if (paired) {
        save("all_one",port);
        for(size_t i=0;i<n;++i) single[i]=port[i]?react[i]:0;
        save("react_one",single);
        for(unsigned tap=0;tap<3;++tap) for(unsigned k:{2,4,8}) {
            for(size_t i=0;i<n;++i) single[i]=features[i][0]==tap?k:1;
            save(std::string(1,"CPF"[tap])+std::to_string(k),single);
        }
    }
    features.clear();
    features.shrink_to_fit();
    Dataset data;
    std::string src=std::string(argv[4])+"/";
    data.encode(read<Load>(src+"load.bin"),read<Byte>(src+"fragments.bin"),
                h,read<Byte>(src+"events.bin"),read<Epoch>(src+"issuer.bin"),
                period,std::stoull(argv[5]));
    if (paired) {
        std::ifstream configs(dir+"pairs.txt");
        std::ofstream detail(dir+"pairs.csv");
        std::ofstream diffs(dir+"changes.csv");
        detail<<Columns;
        diffs<<"name,choice,gained,lost,common,gained_ticks,lost_ticks,common_ticks\n";
        Config z{};
        scores["-"]={};
        std::vector<Byte> reference, hits;
        std::pair<int,unsigned> previous={0,0};
        while(configs>>z.name>>z.file>>z.cutoff>>z.decision>>z.service>>z.outputs>>z.interval>>z.queue>>z.laneFile) {
            run(data,z,scores.at(z.file),scores.at(z.laneFile),&hits).write(detail,z,data);
            if (z.file=="all_one.u8" && (same || z.laneFile=="-")) {
                reference=hits;
                previous={z.service,z.decision};
            }
            assert(previous==std::make_pair(z.service,z.decision));
            for(unsigned bit:{1,2}) {
                Counts a[4]{};
                for(size_t j=0;j<hits.size();++j) {
                    unsigned code=bool(hits[j]&bit)+2*bool(reference[j]&bit);
                    a[code].record(data.gaps[j]);
                }
                diffs<<z.name<<','<<(bit==1?"packed":"preset");
                for(auto i:{1,2,3}) diffs<<','<<a[i].n;
                for(auto i:{1,2,3}) diffs<<','<<a[i].ticks;
                diffs<<'\n';
            }
        }
        if (!configs.eof()||!detail||!diffs) throw std::runtime_error("paired data");
        return 0;
    }
    std::ifstream f(dir+"replay.txt");
    std::ofstream out(dir+"replay.csv");
    out<<Columns;
    Config z{};
    scores["-"]={};
    while(f>>z.name>>z.file>>z.cutoff>>z.decision>>z.service>>z.outputs>>z.interval>>z.queue>>z.laneFile)
        run(data,z,scores.at(z.file),scores.at(z.laneFile)).write(out,z,data);
    out.close();
    if(!f.eof() || !out) throw std::runtime_error("replay data");
}

// Reuse the pinned integer network unchanged. A read-only tap on its hidden
// vector supplies a new projection. No future demand graph is visible here.
#define NEURAL_INFER_TEST
#include "neural_infer.cc"

namespace {
using Hidden = std::array<Byte,4>;
struct Head {
    int seed, shift, bias, threshold;
    std::array<int,4> w;
    Byte score(const Hidden &h, const std::array<int,257> &lut) const {
        int acc=bias;
        for (size_t j=0;j<w.size();++j) acc+=w[j]*h[j];
        return Byte(lut[128+requantize(acc,shift,-128)]);
    }
};

int replay(int argc,char **argv) {
    if(argc!=11) throw std::runtime_error(
        "third_output window period slots shift delay fifo dest weights gate heads");
    std::string src=std::string(argv[1])+"/", dst=std::string(argv[7])+"/";
    auto period=std::stoull(argv[2]);
    auto slots=std::stoul(argv[3]);
    State state(slots,std::stoul(argv[4]),std::stoul(argv[5]),std::stoul(argv[6]));
    Model model(dst,"recomputed="+std::string(argv[8]),slots);
    if(model.layers.size()!=2 || model.layers.front().outputs!=4 || model.temporal.channels)
        throw std::runtime_error("expected frozen scalar MLP with four hidden units");
    std::vector<Head> readouts;
    std::vector<std::ofstream> scores;
    if(std::string(argv[10])!="-") {
        std::ifstream in(argv[10]);
        Head h{};
        while(in>>h.seed>>h.shift>>h.bias>>h.threshold) {
            for(auto &w:h.w) if(!(in>>w)) throw std::runtime_error("truncated third head");
            readouts.push_back(h);
            scores.emplace_back(dst+"confidence_"+std::to_string(h.seed)+".u8",std::ios::binary);
            scores.back().exceptions(std::ios::badbit|std::ios::failbit);
        }
        if(readouts.empty() || !in.eof()) throw std::runtime_error("invalid third output");
    }
    std::ifstream events(src+"anchors.bin",std::ios::binary),signals(src+"signals.bin",std::ios::binary);
    auto gate=read<Byte>(argv[9]);
    auto pressure=read<Pressure>(src+"occupancy.bin");
    std::ofstream hidden(dst+"hidden.u8",std::ios::binary);
    hidden.exceptions(std::ios::badbit|std::ios::failbit);
    Header event;
    Signal s;
    FlatRow none{};
    flatten(Sequence{},0,none); // No temporal history for the frozen MLP.
    size_t row=0,pos=0,kept=0;
    while(events.read(reinterpret_cast<char*>(&event),sizeof event)) {
        if(!signals.read(reinterpret_cast<char*>(&s),sizeof s)) throw std::runtime_error("signal");
        while(pos<pressure.size() && pressure[pos].tick<event.tick) ++pos;
        auto x=state.query(event,s,event.tick/period,pos?pressure[pos-1].packed:0);
        auto pair=model.score(x,0,x[7],nullptr,row,none);
        model.out.write(reinterpret_cast<const char*>(pair.data()),pair.size());
        if(event.tap==Commit && gate.at(row)==7) {
            Hidden h{};
            std::copy_n(model.layers.front().result.begin(),h.size(),h.begin());
            hidden.write(reinterpret_cast<const char*>(h.data()),h.size());
            for(size_t j=0;j<readouts.size();++j) {
                auto value=readouts[j].score(h,model.lut);
                scores[j].put(char(value));
            }
            ++kept;
        }
        ++row;
    }
    if(row!=gate.size() || !events.eof()) throw std::runtime_error("anchor count");
    model.out.close();
    hidden.close();
    for(auto &o:scores) o.close();
    std::cout<<row<<' '<<kept<<'\n';
    return 0;
}
} // namespace

int main(int argc,char **argv) {return replay(argc,argv);}

// Causal spatial evidence on the original decision positions. The calibration
// code looks up the witness count by ordinal only after this pass has finished.
#include "brain_c.hh"
#include "trigger_common.hh"

int main(int argc,char **argv){
    if(argc!=5)throw std::runtime_error("trace period model range");
    auto loads=study::read<study::Load>(argv[1]);
    const auto period=std::stoull(argv[2]);
    brain_c::C c;
    c.load(argv[3]);c.spatialRange(std::stoul(argv[4]));
    std::vector<uint8_t> n;
    n.reserve(loads.size());
    for(const auto &x:loads){
        auto t=(x.commit-loads[0].commit)/period;
        c.observe(t,x.pc,x.va,x.bytes,study::ceilDiv(x.service,period),x.flags,false,{});
        n.push_back(c.witnesses(x.pc));
    }
    std::cout.write(reinterpret_cast<const char*>(n.data()),n.size());
    return std::cout?0:1;
}

// Compare incremental state against direct convolution over the retained suffix.
#define NEURAL_INFER_TEST
#include "neural_infer.cc"
#include <random>
#include <sstream>

namespace {
std::vector<Value> direct(Temporal &t, const Sequence &steps) {
    std::vector<Value> x;
    for(const auto &s:steps) {
        for(int b=0;b<5;++b) x.push_back(127*((s.flags>>b)&1));
        x.push_back(std::min(127,divide(128*s.interval,12)));
        x.push_back(std::min(127,divide(128*s.service,12)));
        x.push_back(int(s.delta)-128);
    }
    x.erase(x.begin(),x.end()-8*t.history);
    for(auto &layer:t.conv) {
        std::vector<Value> output;
        for(size_t i=0;i<x.size();i+=layer.inputs) {
            auto y=layer.run(x.data()+i);
            output.insert(output.end(),y,y+layer.outputs);
        }
        x.swap(output);
    }
    return x;
}

void stream(int depth,int width) {
    std::mt19937 rng(55);
    std::stringstream text;
    for(int i=0;i<depth;++i) {
        int fan=i?2*width:16;
        text<<fan<<' '<<width<<" -5\n";
        for(int j=0;j<width*fan;++j) text<<int(rng()%15)-7<<' ';
        for(int j=0;j<width;++j) text<<100+int(rng()%500)<<' ';
        text<<'\n';
    }
    Temporal t;
    t.load(text,depth,width,1<<depth,{0,1,2,3,4,5,6,7},2);
    Sequence seq[2]{};
    auto cold=direct(t,{});
    assert(std::equal(cold.begin(),cold.end(),t.lookup(0,false)));
    for(unsigned n=0;n<500;++n) {
        unsigned slot=rng()%2;
        auto &s=seq[slot];
        bool reset=!s.back().flags || rng()%51==0;
        if(reset) s={};
        std::move(s.begin()+1,s.end(),s.begin());
        s.back()={Byte(1|(rng()%32)),Byte(rng()%13),Byte(rng()%13),Byte(1+rng()%255)};
        t.publish(slot,reset,s.back());
        for(unsigned j=0;j<2;++j) {
            auto expect=direct(t,seq[j]);
            assert(std::equal(expect.begin(),expect.end(),t.lookup(j,seq[j].back().flags)));
        }
        assert(std::equal(cold.begin(),cold.end(),t.lookup(slot,false)));
    }
}
void flatHistory() {
    Sequence seq{};
    FlatRow row{};
    // The first two real steps exercise both signs of half-way line steps.
    seq[13]={Byte(0b10101),12,1,134};
    seq[14]={Byte(0b01011),5,4,126};
    seq[15]={Byte(0b11111),0,12,122};
    for(unsigned span:{4,8,16}) {
        row.fill(-99);
        flatten(seq,span,row);
        auto start=row.end()-8*span;
        assert(std::all_of(row.begin(),start,[](auto x){return x==-99;}));
        assert(std::all_of(start,row.end()-24,[](auto x){return x==0;}));
        Value last[]={32,0,32,0,32,32,3,2, 32,32,0,32,0,13,11,0, 32,32,32,32,32,0,32,-2};
        assert(std::equal(row.end()-24,row.end(),last));
    }
    std::mt19937 rng(9);
    for(auto &s:seq)
        s={Byte(1|(rng()%32)),Byte(rng()%13),Byte(rng()%13),Byte(1+rng()%255)};
    flatten(seq,history::Depth,row);
    for(unsigned span:{1,2,4,8,16}) {
        FlatRow suffix{};
        flatten(seq,span,suffix);
        assert(std::equal(suffix.end()-8*span,suffix.end(),row.end()-8*span));
    }
}
} // namespace

int main() {
    flatHistory();
    assert(requantize(5,-1)==2 && requantize(7,-1)==4);
    assert(requantize(-5,-1,-128)==-2 && requantize(-7,-1,-128)==-4);
    assert(requantize(-40,3)==0 && requantize(40,3)==128);
    for(int depth:{2,3,4})
        for(int width:{2,4}) stream(depth,width);
    std::cout<<"Flat history packing and streaming TCN tests passed\n";
}

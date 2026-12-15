#pragma once
#include "trigger_common.hh"
#include <cmath>
namespace plan {
using namespace study;
constexpr I missing=UINT32_MAX;
constexpr std::array<I,9> distances{0,1,2,4,8,16,32,64,128};
using X=std::array<int8_t,24>;
struct Opportunity {
    U pc,va;
    I at,service;
    X x;
    int16_t stride,offset;
    I ordinal;
    U word(I k) const { return va+int64_t(stride)*distances.at(k); }
};
struct Response {U target; I id,due;};
using Outcomes=std::array<Response,distances.size()>;
struct Label {X x; Byte risk,split,kind,pad; float credit;};
static_assert(sizeof(Opportunity)==56 && sizeof(Outcomes)==144 && sizeof(Label)==32);
inline int feat(int x,int scale=127){return std::clamp(127*x/scale,-127,127);}
inline int logfeat(I n){return feat(31-__builtin_clz(std::min(n,4095u)+1),12);}
inline int byteStep(U a,U b){return a>b?std::min<U>(127,a-b):-int(std::min<U>(127,b-a));}
template<class T> void save(const std::string &name,const std::vector<T>& data){
    std::ofstream f(name,std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f.write(reinterpret_cast<const char*>(data.data()),sizeof(T)*data.size());
}
} // namespace plan

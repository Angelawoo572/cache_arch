// Plan-conditioned risk and signed value. Only published feature bytes enter inference.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

class Router {
    static constexpr int fields=24, width=16;
    int fan=0, hidden=0, shift0=0, shift1=0;
    std::array<int,fields> column{};
    std::array<int,fields*width> input{};
    std::array<int,width> bias{};
    std::array<int,2*width> projection{};
    std::array<int,2> offset{};

    // Round an integer divided by a power of two to nearest, breaking ties to even.
    static int rounded(int value,int shift) {
        if(!shift) return value;
        const unsigned magnitude=std::abs(value);
        const unsigned quotient=magnitude>>shift;
        const unsigned result=(magnitude+(1u<<(shift-1))-1+(quotient&1))>>shift;
        return value<0 ? -int(result) : int(result);
    }
  public:
    void load(const std::string &path) {
        std::ifstream f(path);
        std::string format;
        f>>format>>fan>>hidden>>shift0>>shift1;
        if(!f || format!="plan1" || fan<1 || fan>fields || hidden<1 || hidden>width ||
           shift0<0 || shift0>24 || shift1<0 || shift1>24)
            throw std::runtime_error("Cannot load plan indicator "+path);
        for(int i=0;i<fan;++i) {
            f>>column[i];
            if(column[i]<0 || column[i]>=fields) throw std::runtime_error("Invalid plan input");
        }
        for(int i=0;i<fan*hidden;++i) f>>input[i];
        for(int i=0;i<hidden;++i) f>>bias[i];
        for(int i=0;i<2*hidden;++i) f>>projection[i];
        f>>offset[0]>>offset[1];
        if(!f) throw std::runtime_error("Incomplete plan indicator "+path);
    }

    std::pair<int,int> score(const int8_t *x) const {
        int risk=offset[0], utility=offset[1];
        for(int h=0;h<hidden;++h) {
            int acc=bias[h];
            for(int i=0;i<fan;++i)
                acc+=x[column[i]]*input[h*fan+i];
            int a=std::clamp(rounded(acc,shift0),0,127);
            risk+=a*projection[h];
            utility+=a*projection[hidden+h];
        }
        return {std::clamp(rounded(risk,shift1),-512,511),
                std::clamp(rounded(utility,shift1),-512,511)};
    }
};

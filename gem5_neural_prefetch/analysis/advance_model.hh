#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

// Root distance head. The on-disk layout follows the two weight matrices
// (input-major) and their signed accumulator biases. Last logit = no send.
struct Advance {
    int n=0,h=0;
    int index[24]{},a[24][16]{},b[16]{},c[16][10]{},d[10]{};
    void load(const std::string &path) {
        std::ifstream f(path);
        f>>n>>h;
        if(!f || n<1 || n>24 || h<1 || h>16)throw std::runtime_error("invalid distance head");
        for(int j=0;j<n;++j){
            f>>index[j];
            if(index[j]<0 || index[j]>=24 || index[j]==21)throw std::runtime_error("invalid distance feature");
        }
        for(int j=0;j<n;++j)for(int i=0;i<h;++i)f>>a[j][i];
        for(int i=0;i<h;++i)f>>b[i];
        for(int i=0;i<h;++i)for(int z=0;z<10;++z)f>>c[i][z];
        for(int z=0;z<10;++z)f>>d[z];
        if(!f)throw std::runtime_error("truncated distance head");
    }
    std::array<int,10> score(const int8_t *x) const {
        std::array<int,10> out;
        std::copy_n(d,10,out.begin());
        for(int i=0;i<h;++i){
            int s=b[i];
            for(int j=0;j<n;++j)s+=int(x[index[j]])*a[j][i];
            int v=std::clamp((s+64)>>7,0,127);
            for(int z=0;z<10;++z)out[z]+=v*c[i][z];
        }
        return out;
    }
};

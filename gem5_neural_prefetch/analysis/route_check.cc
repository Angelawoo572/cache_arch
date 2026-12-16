#include "route_head.hh"
#include <iostream>
int main(int argc,char **argv){
    if(argc!=2)return 1;
    route::Head head;
    head.load(argv[1]);
    route::Vector x{};
    while(std::cin.read(reinterpret_cast<char*>(&x),sizeof(x))){
        int value=head.score(x);
        std::cout.write(reinterpret_cast<char*>(&value),sizeof(value));
    }
}

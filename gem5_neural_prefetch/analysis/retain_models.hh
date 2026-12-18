#pragma once
#include "retain_extra.hh"
#include "retain_graph.hh"
#include "retain_sequence.hh"
#include <variant>

namespace retain {
// One exported scorer is installed. The image tag selects its datapath.
struct Scorer {
    std::variant<Net,Extra,Graph,Sequence> model;
    int cut=0;

    void load(std::istream &in){
        const auto start=in.tellg();
        std::string tag;
        if(!(in>>tag))throw std::runtime_error("Missing path scorer");
        in.seekg(start);
        if(tag=="cnn" || tag=="tcn" || tag=="resnet")model.emplace<Extra>();
        else if(tag=="gnn" || tag=="encdec")model.emplace<Graph>();
        else if(tag=="rnn" || tag=="lstm" || tag=="attention1" || tag=="attention2")
            model.emplace<Sequence>();
        else model.emplace<Net>();
        std::visit([&](auto &net){net.load(in);cut=net.cut;},model);
    }
    bool active() const {return std::visit([](const auto &m){return m.active();},model);}
    unsigned latency(unsigned t) const {
        return std::visit([t](const auto &m){return m.latency(t);},model);
    }
    unsigned rounds(unsigned t) const {
        return std::visit([t](const auto &m){return m.rounds(t);},model);
    }
    unsigned macs(unsigned t) const {
        return std::visit([t](const auto &m){return m.macs(t);},model);
    }
    Net::Scores scores(const pathmem::Snapshot &x) const {
        return std::visit([&](const auto &m){return m.scores(x);},model);
    }
};
} // namespace retain

#pragma once
#include "distance_core.hh"
#include "rebook.hh"

namespace dist {
using namespace rebook;
struct Source {
    std::vector<Update> updates;
    std::vector<Meta> meta;
    std::vector<Fields> fields;
    explicit Source(const Record &r) {
        updates=read<Update>(r.dir+"updates.bin");
        meta=read<Meta>(r.old+"history_meta.bin");
        fields=read<Fields>(r.dir+"fields.bin");
        assert(fields.size()==meta.size()&&meta.size()==r.commits.size());
    }
};
struct Bank {
    Shape z;
    std::vector<Entry> table;
    const Source &src;
    size_t pos=0;
    Bank(Shape shape,const Source &data):z(shape),table(z.slots),src(data){z.check();}
    Entry &lookup(I i,I t,int8_t *x){
        while(pos<src.updates.size() && src.updates[pos].published<t) {
            auto &u=src.updates[pos++];
            table[z.index(u.pc)].observe(z,u);
        }
        U pc=src.meta[i].pc;
        auto &entry=table[z.index(pc)];
        if(!entry.n||entry.pc!=pc) {entry=Entry{};entry.pc=pc;}
        entry.input(z,t,src.fields[i],x);
        return entry;
    }
};
} // namespace dist

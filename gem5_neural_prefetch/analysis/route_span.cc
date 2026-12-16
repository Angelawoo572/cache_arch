// Retrospective local reach on the Fast timeline. No inference reads this file.
#include "trigger_common.hh"

using namespace study;

// A zero means no eligible predecessor, otherwise store one plus the
// largest available lead, in ticks. Scan all PCs without gate restrictions.
struct Lead {
    U forward = 0, same = 0, backward = 0;
};

int main(int argc, char **argv) {
    if (argc != 6)
        throw std::runtime_error("loads fast-outcomes span horizon-ticks leads");
    const auto loads = read<Load>(argv[1]);
    const auto fast = read<Byte>(argv[2]);
    const U span = std::stoull(argv[3]), horizon = std::stoull(argv[4]);
    assert(loads.size() == fast.size());
    std::ofstream out(argv[5], std::ios::binary);
    for (size_t i = 0; i < loads.size(); ++i) {
        const auto &t = loads[i];
        assert(!i || t.commit >= loads[i - 1].commit);
        const Byte f = fast[i];
        if (!(f & 32) || ((f & 3) != 1 && (f & 3) != 2))
            continue;
        Lead lead;
        const U target = t.va >> 6;
        for (size_t j = i; j > 0 && t.issue; ) {
            const auto &q = loads[--j];
            if (q.commit >= t.issue) continue;
            const U slack = t.issue - q.commit;
            if (slack > horizon) break;
            const U line = q.va >> 6;
            if (line < target && target - line <= span) {
                lead.forward = slack + 1;
                if (q.pc == t.pc) lead.same = slack + 1;
            }
            if (line > target && line - target <= span)
                lead.backward = slack + 1;
        }
        out.write(reinterpret_cast<const char*>(&lead), sizeof(lead));
    }
    if (!out) throw std::runtime_error("write local lead records");
}

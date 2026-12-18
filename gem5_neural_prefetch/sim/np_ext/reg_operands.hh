// Offline evidence from the single-thread O3 CPU. Nothing here can issue a
// request or publish a prediction. All times use the same ticks as demands.bin.
#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu/o3/cpu.hh"
#include "cpu/o3/dyn_inst.hh"

namespace gem5
{

class RegOperands
{
    using U = uint64_t;
    using Inst = o3::DynInstPtr;
    struct Writer {
        U value = 0, seq = 0, pc = 0, wb = 0, commit = 0;
        bool load = false;
    };
    std::vector<Writer> writers;
    std::map<U,U> pending;
    std::ofstream out;
    U rows = 0, loads = 0, flags = 0, unknown = 0, truncated = 0;

    void emit(const Inst &inst, U now, U wb, bool cc)
    {
        // A row starts with seq, PC, first issue, writeback, retirement,
        // kind (bit 0 load, bit 1 CC writer), VA, load value, width, nsrc.
        std::array<U,28> row{inst->seqNum, inst->pcState().instAddr(),
            inst->firstIssue, wb, now, U(inst->isLoad()) | (U(cc)<<1)};
        if (inst->isLoad()) {
            ++loads;
            row[6] = inst->effAddr;
            if (inst->memData && inst->effSize <= sizeof(U)) {
                std::memcpy(&row[7], inst->memData, inst->effSize);
                row[8] = inst->effSize;
            }
        }
        flags += cc;
        for (size_t i = 0; i < inst->numSrcRegs(); ++i) {
            const auto reg = inst->renamedSrcIdx(i);
            if (!reg || !reg->is(IntRegClass)) continue;
            if (row[9] == 3) {
                ++truncated;
                break;
            }
            const size_t id = reg->flatIndex();
            const Writer w = id < writers.size() ? writers[id] : Writer{};
            unknown += !w.seq;
            // Integer input in source order. Unknown producers at a window
            // boundary have seq zero and do not supply a known value.
            auto *src = row.data() + 10 + 6*row[9]++;
            src[0] = w.value;
            src[1] = w.seq;
            src[2] = w.pc;
            src[3] = w.wb;
            src[4] = w.commit;
            src[5] = U(uint16_t(inst->srcRegIdx(i).index())) |
                     (U(id)<<16) | (U(w.load)<<32);
        }
        out.write(reinterpret_cast<const char *>(row.data()), sizeof(row));
        ++rows;
    }

  public:
    void begin(const std::string &dir)
    {
        out.open(dir + "/operands.bin", std::ios::binary);
        if (!out) throw std::runtime_error("cannot open operand stream");
    }

    void writeback(const Inst &inst, U now)
    {
        if (inst->isExecuted() && !inst->isSquashed())
            pending[inst->seqNum] = now;
    }

    void commit(const Inst &inst, U now)
    {
        // Include warm-up writers. Remove discarded WB events in sequence
        // order so wrong-path values cannot survive physical tag recycling.
        const U seq = inst->seqNum;
        while (!pending.empty() && pending.begin()->first < seq)
            pending.erase(pending.begin());
        U wb = 0;
        if (!pending.empty() && pending.begin()->first == seq) {
            wb = pending.begin()->second;
            pending.erase(pending.begin());
        }
        if (out.is_open()) {
            bool cc = false;
            for (size_t i = 0; i < inst->numDestRegs(); ++i)
                cc |= inst->destRegIdx(i).is(CCRegClass);
            if (cc || inst->isLoad()) emit(inst, now, wb, cc);
        }
        // O3 updates the commit rename map before the Commit probe.
        // getArchReg reads that mapping without charging an extra CPU
        // register read. Resolve sources above before overwriting tags.
        for (size_t i = 0; i < inst->numDestRegs(); ++i) {
            const auto reg = inst->renamedDestIdx(i);
            if (!reg || !reg->is(IntRegClass)) continue;
            const size_t id = reg->flatIndex();
            if (id >= writers.size()) writers.resize(id+1);
            const auto value = inst->cpu->getArchReg(
                inst->flattenedDestIdx(i), inst->threadNumber);
            writers[id] = {value, seq, inst->pcState().instAddr(), wb,
                           now, inst->isLoad()};
        }
    }

    void report(std::map<std::string, U> &fields)
    {
        out.close();
        if (!out) throw std::runtime_error("incomplete operand stream");
        fields["operand_rows"] = rows;
        fields["operand_loads"] = loads;
        fields["operand_cc"] = flags;
        fields["operand_unknown_sources"] = unknown;
        fields["operand_truncated_rows"] = truncated;
    }
};

} // namespace gem5

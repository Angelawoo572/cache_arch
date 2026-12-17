// Host-side sensitivity experiment. The predictor never sees the plan.
#pragma once

#include <cstdint>
#include <map>
#include <string>

#include "cpu/o3/dyn_inst_ptr.hh"

namespace gem5::hold
{

void begin(const std::string &dir);
void data(const o3::DynInstPtr &inst);
void commit(const o3::DynInstPtr &inst);
void writeback(const o3::DynInstPtr &inst);
void report(std::map<std::string, uint64_t> &fields);

} // namespace gem5::hold

// Default build. Reject a requested intervention if the hook is missing.
#include "np_ext/brain_hold.hh"

#include <cstdlib>
#include "base/logging.hh"

namespace gem5::hold
{
void begin(const std::string &)
{
    fatal_if(std::getenv("NP_HOLD"), "Build with NP_HOLD_BUILD=1 before testing load delay");
}
void data(const o3::DynInstPtr &) {}
void writeback(const o3::DynInstPtr &) {}
void commit(const o3::DynInstPtr &) {}
void report(std::map<std::string, uint64_t> &) {}
} // namespace gem5::hold

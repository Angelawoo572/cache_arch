// M11 trace interchange. Packed byte addresses, gem5 ticks, x86 little endian.
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace study {
using U = uint64_t;
using I = uint32_t;
using Byte = uint8_t;
constexpr U Never = std::numeric_limits<U>::max();
enum Tap { Commit, Producer, Fill };
enum Kind { Direct, Scalar, Typed, Untyped, Armed, Fixed };
struct Load {
    U pc, va, pa, value, bytes, issue, commit, service, stall, flags;
    bool gap() const { return flags & 3; }
    bool whole() const { return bytes && (va & 63) + bytes <= 64; }
};
struct Line { U tick, pa, words[8]; };
struct Header { U tick; I ordinal, commits, size, tap; };
struct Match {
    I target, wait; // wait is the time to a matching root response, in ticks
    Byte page, delta, kind, param; // page age, absolute line distance, path, D/field
};
static_assert(sizeof(Load)==80 && sizeof(Line)==80 && sizeof(Header)==24 && sizeof(Match)==12);
template<class T>
std::vector<T> read(const std::string &path) {
    U bytes = std::filesystem::file_size(path);
    if (bytes % sizeof(T)) throw std::runtime_error("incomplete row in " + path);
    std::vector<T> v(bytes / sizeof(T));
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(v.data()), bytes)) throw std::runtime_error(path);
    return v;
}
inline U field(const Line &line, unsigned off, unsigned width) {
    assert(width && off % width == 0 && off + width <= 64);
    return (line.words[off / 8] >> (8 * (off % 8))) & (Never >> (64 - 8 * width));
}
inline U ceilDiv(U a, U b) { return a/b + (a%b != 0); }
} // namespace study

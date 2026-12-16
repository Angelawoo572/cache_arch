// Stream records: 16 signed features, one byte offset, signed little-endian
// 16-bit stride. Output one selected producer lead per record.
#include "route_position.hh"

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    position::Head model;
    model.load(argv[1]);
    std::array<uint8_t, 19> buf;
    ::route::Vector raw;
    while (std::cin.read(reinterpret_cast<char *>(buf.data()), buf.size())) {
        std::memcpy(raw.data(), buf.data(), raw.size());
        int stride = buf[17] | (int(buf[18]) << 8);
        if (stride >= 32768) stride -= 65536;
        const auto lead = model.choose(raw, buf[16], stride);
        if (lead > 255) return 2;
        std::cout.put(static_cast<char>(lead));
    }
    return std::cin.eof() && !std::cin.gcount() && std::cout ? 0 : 3;
}

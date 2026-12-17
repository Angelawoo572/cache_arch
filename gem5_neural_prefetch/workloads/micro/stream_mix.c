/* Change compute between independent line addresses. The access order and
 * values are invariant across the sweep. Report a hash to preserve the work. */
#include "np_common.h"

int main(int argc, char **argv)
{
    const uint64_t lines = np_arg(argc, argv, 1, 1u << 19);
    const uint64_t rounds = np_arg(argc, argv, 2, 1);
    uint64_t *a = np_alloc(64 * lines);
    uint64_t state = 88172645463325252ULL;
    for (uint64_t i = 0; i < lines; ++i)
        a[i * 8] = np_next(&state);

    uint64_t hash = 0;
    np_marker();
    for (uint64_t i = 0; i < lines; ++i) {
        hash += a[i * 8];
        for (uint64_t j = 0; j < rounds; ++j)
            np_next(&hash);
    }
    printf("stream_mix rounds %llu hash %016llx\n",
           (unsigned long long)rounds, (unsigned long long)hash);
    free(a);
    return 0;
}

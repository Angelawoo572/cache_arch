/* Compare X[I[i]] with X[J[I[i]]] on the same two permutations and values.
 * usage: multilevel [entries=1048576] [levels=2] [passes=1] [seed]
 */
#include "np_common.h"
#include <inttypes.h>

static void shuffle(uint32_t *index, uint64_t n, uint64_t *seed)
{
    for (uint64_t i = n; i > 1; i--) {
        uint64_t j = np_next(seed) % i;
        uint32_t tmp = index[i - 1];
        index[i - 1] = index[j];
        index[j] = tmp;
    }
}

int main(int argc, char **argv)
{
    const uint64_t n = np_arg(argc, argv, 1, 1u << 20);
    const uint64_t levels = np_arg(argc, argv, 2, 2);
    const uint64_t passes = np_arg(argc, argv, 3, 1);
    uint64_t seed = np_arg(argc, argv, 4, 88172645463325252ULL);
    if (!n || n > UINT32_MAX || (levels != 1 && levels != 2) || !passes || !seed) {
        fprintf(stderr, "usage: multilevel [entries] [1|2] [passes] [nonzero seed]\n");
        return 2;
    }

    uint32_t *I = np_alloc(n * sizeof(*I));
    uint32_t *J = np_alloc(n * sizeof(*J));
    uint64_t *X = np_alloc(n * sizeof(*X));
    for (uint64_t i = 0; i < n; i++) {
        I[i] = J[i] = (uint32_t)i;
        X[i] = np_next(&seed);
    }
    shuffle(I, n, &seed);
    shuffle(J, n, &seed);

    /* Both paths visit each value exactly once per pass. */
    uint64_t sum = 0;
    np_marker();
    if (levels == 1) {
        for (uint64_t p = 0; p < passes; p++)
            for (uint64_t i = 0; i < n; i++)
                sum += X[I[i]];
    } else {
        for (uint64_t p = 0; p < passes; p++)
            for (uint64_t i = 0; i < n; i++)
                sum += X[J[I[i]]];
    }

    printf("multilevel levels %" PRIu64 " sum %" PRIu64 "\n", levels, sum);
    return 0;
}

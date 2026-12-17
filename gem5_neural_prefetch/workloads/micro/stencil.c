/* Two-dimensional heat diffusion with fixed zero boundary temperatures.
 * Usage: stencil [rows=2048] [columns=4096] [steps=4]
 *
 * Each default grid occupies 64 MiB. One step updates 2046 x 4094 interior
 * points. Jacobi updates read five points of the old grid and write one
 * point of the new grid, then exchange the grids. At each column the
 * load offsets in doubles are 0, -1, +1, -columns, +columns. The streams
 * walk forward by eight bytes regardless of the temperatures.
 */
#include "np_common.h"
#include <string.h>

static void __attribute__((noinline))
diffuse(uint64_t rows, uint64_t cols, const double *src, double *restrict dst)
{
    for (uint64_t i = 1; i < rows - 1; ++i) {
        const double *mid = src + i * cols;
        const double *north = mid - cols, *south = mid + cols;
        double *out = dst + i * cols;
        for (uint64_t j = 1; j < cols - 1; ++j) {
            const double neighbors = north[j] + south[j] + mid[j - 1] + mid[j + 1];
            out[j] = 0.5 * mid[j] + 0.125 * neighbors;
        }
    }
}

int main(int argc, char **argv)
{
    const uint64_t rows = np_arg(argc, argv, 1, 2048);
    const uint64_t cols = np_arg(argc, argv, 2, 4096);
    const uint64_t steps = np_arg(argc, argv, 3, 4);
    if (rows < 3 || cols < 3 || !steps || rows > SIZE_MAX / sizeof(double) / cols) {
        fprintf(stderr, "usage: stencil [rows] [columns] [steps]\n");
        return 2;
    }

    const uint64_t n = rows * cols;
    double *src = np_alloc(n * sizeof(*src));
    double *dst = np_alloc(n * sizeof(*dst));
    uint64_t seed = 88172645463325252ULL;
    memset(src, 0, n * sizeof(*src));
    memset(dst, 0, n * sizeof(*dst));
    for (uint64_t i = 1; i < rows - 1; ++i)
        for (uint64_t j = 1; j < cols - 1; ++j)
            src[i * cols + j] = (np_next(&seed) & 1023) / 1024.0;

    np_marker();
    for (uint64_t step = 0; step < steps; ++step) {
        diffuse(rows, cols, src, dst);
        double *tmp = src;
        src = dst;
        dst = tmp;
    }

    /* Consume the final grid, including the unchanged boundary. */
    uint64_t hash = 14695981039346656037ULL;
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t bits;
        memcpy(&bits, &src[i], sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
        sum += src[i];
    }
    printf("stencil steps %llu sum %a checksum %016llx\n",
           (unsigned long long)steps, sum, (unsigned long long)hash);
    return 0;
}

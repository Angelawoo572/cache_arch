/* Sparse matrix-vector multiplication, y = A x, in double precision.
 * Usage: spmv [rows=524288] [columns=4194304] [mean_nonzeros=12]
 *
 * A synthetic rectangular measurement matrix has signed coefficients and
 * 6..18 nonzeros per row by default. Sample one column from each of that
 * row's equal-sized bands (up to rounding) to get sorted, unique indices.
 * The default matrix has about 6.29M entries and x occupies 32 MiB.
 *
 * After the marker the CSR row bounds, column indices and coefficients
 * stream forward. The irregular load is x[col[k]], a 4-byte index feeding
 * an 8-byte element address. The checksum consumes y after the product.
 */
#include "np_common.h"
#include <string.h>

static double sample(uint64_t *seed)
{
    /* Signed, nonzero binary fractions keep the product reproducible. */
    return (2 * (int)(np_next(seed) & 1023) - 1023) / 1024.0;
}

static void __attribute__((noinline))
multiply(uint64_t rows, const uint64_t *row, const uint32_t *col,
         const double *a, const double *x, double *restrict y)
{
    for (uint64_t i = 0; i < rows; ++i) {
        double dot = 0.0;
        for (uint64_t k = row[i]; k < row[i + 1]; ++k)
            dot += a[k] * x[col[k]];
        y[i] = dot;
    }
}

int main(int argc, char **argv)
{
    const uint64_t rows = np_arg(argc, argv, 1, 524288);
    const uint64_t cols = np_arg(argc, argv, 2, 4194304);
    const uint64_t mean = np_arg(argc, argv, 3, 12);
    const uint64_t spread = mean / 2;
    if (!rows || !mean || cols > UINT32_MAX || mean > cols ||
        mean + spread > cols || rows >= SIZE_MAX / sizeof(double) / (mean + spread)) {
        fprintf(stderr, "usage: spmv [rows] [columns] [mean_nonzeros]\n");
        return 2;
    }

    uint64_t seed = 88172645463325252ULL;
    uint64_t *row = np_alloc((rows + 1) * sizeof(*row));
    row[0] = 0;
    for (uint64_t i = 0; i < rows; ++i)
        row[i + 1] = row[i] + mean - spread + np_next(&seed) % (2 * spread + 1);

    const uint64_t nnz = row[rows];
    uint32_t *col = np_alloc(nnz * sizeof(*col));
    double *a = np_alloc(nnz * sizeof(*a));
    double *x = np_alloc(cols * sizeof(*x));
    double *y = np_alloc(rows * sizeof(*y));
    for (uint64_t j = 0; j < cols; ++j)
        x[j] = sample(&seed);
    for (uint64_t i = 0; i < rows; ++i) {
        const uint64_t n = row[i + 1] - row[i];
        const uint64_t band = cols / n, extra = cols % n;
        uint64_t start = 0;
        for (uint64_t k = row[i]; k < row[i + 1]; ++k) {
            const uint64_t width = band + (k - row[i] < extra);
            col[k] = (uint32_t)(start + np_next(&seed) % width);
            a[k] = sample(&seed);
            start += width;
        }
        y[i] = 0.0;
    }

    np_marker();
    multiply(rows, row, col, a, x, y);

    uint64_t hash = 14695981039346656037ULL;
    double sum = 0.0;
    for (uint64_t i = 0; i < rows; ++i) {
        uint64_t bits;
        memcpy(&bits, &y[i], sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
        sum += y[i];
    }
    printf("spmv nnz %llu sum %a checksum %016llx\n",
           (unsigned long long)nnz, sum, (unsigned long long)hash);
    return 0;
}

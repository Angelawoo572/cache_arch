/* Four-way radix trie for variable-length prefix lookups.
 * usage: trie [nodes=524289] [queries=262144] [layout_seed] [key_seed]
 * Each internal prefix has four children. Round the node budget down to
 * 1 + 4*k so every query ends at a real terminal route.
 */
#include "np_common.h"

struct node {
#ifdef TRIE_ROUTE_FIRST
    uint64_t route;
    struct node *child[4];
#else
    struct node *child[4];
    uint64_t route;
#endif
    uint64_t padding[3];
};
_Static_assert(sizeof(struct node) == 64, "one trie node per cache line");

int main(int argc, char **argv)
{
    const uint64_t budget = np_arg(argc, argv, 1, (1u << 19) + 1);
    const uint64_t queries = np_arg(argc, argv, 2, 1u << 18);
    uint64_t layout = np_arg(argc, argv, 3, 88172645463325252ULL);
    uint64_t probe = np_arg(argc, argv, 4, 1442695040888963407ULL);
    if (budget < 5 || budget > SIZE_MAX / sizeof(struct node) ||
        !queries || queries > SIZE_MAX / sizeof(uint64_t) || !layout || !probe)
        return 2;

    const uint64_t internal = (budget - 1) / 4;
    const uint64_t n = internal * 4 + 1;
    struct node *nodes = np_alloc(n * sizeof(*nodes));
    struct node **order = np_alloc(n * sizeof(*order));
    uint64_t *keys = np_alloc(queries * sizeof(*keys));

    /* The logical trie is breadth first. Permute its cache-line locations
     * independently of the query stream and of the route identifiers. */
    for (uint64_t i = 0; i < n; ++i)
        order[i] = nodes + i;
    for (uint64_t i = n - 1; i > 0; --i) {
        uint64_t j = np_next(&layout) % (i + 1);
        struct node *tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
    for (uint64_t i = 0; i < n; ++i) {
        struct node *p = order[i];
        p->route = i < internal ? 0 : i - internal + 1;
        for (unsigned j = 0; j < 4; ++j)
            p->child[j] = i < internal ? order[4*i + j + 1] : NULL;
    }
    const struct node *root = order[0];
    free(order);
    for (uint64_t i = 0; i < queries; ++i)
        keys[i] = np_next(&probe);

    np_marker();
    uint64_t checksum = 0, steps = 0;
    for (uint64_t i = 0; i < queries; ++i) {
        uint64_t key = keys[i];
        const struct node *p = root;
        while (!p->route) {
            p = p->child[key >> 62];
            key <<= 2;
            ++steps;
        }
        checksum += p->route;
    }

    printf("trie nodes %llu steps %llu checksum %llu\n",
           (unsigned long long)n, (unsigned long long)steps,
           (unsigned long long)checksum);
    return 0;
}

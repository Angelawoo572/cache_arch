/* Layout and bit order vary independently of both allocation and keys.
 * Arguments: nodes, probes, fanout, first pointer word, low bits first,
 *            field permutation, layout seed, probe seed.
 */
#include "np_common.h"
struct node { uint64_t word[8]; };
int main(int argc,char **argv)
{
    uint64_t n=np_arg(argc,argv,1,262145), m=np_arg(argc,argv,2,262144);
    unsigned ways=np_arg(argc,argv,3,4), start=np_arg(argc,argv,4,2);
    unsigned low=np_arg(argc,argv,5,0), perm=np_arg(argc,argv,6,0);
    uint64_t layout=np_arg(argc,argv,7,77149), probe=np_arg(argc,argv,8,92881);
    if((ways!=2 && ways!=4) || start>7-ways || !n || !m ||
       n>SIZE_MAX/64 || m>SIZE_MAX/8 || n<ways+1 || !layout || !probe)return 2;
    unsigned shift=ways==2?1:2;
    uint64_t inner=(n-1)/ways;
    n=1+inner*ways;
    struct node *nodes=np_alloc(n*sizeof(*nodes));
    struct node **order=np_alloc(n*sizeof(*order));
    uint64_t *keys=np_alloc(m*sizeof(*keys));
    for(uint64_t i=0;i<n;i++)order[i]=nodes+i;
    for(uint64_t i=n-1;i;i--){
        uint64_t j=np_next(&layout)%(i+1);
        struct node *tmp=order[i];order[i]=order[j];order[j]=tmp;
    }
    for(uint64_t i=0;i<n;i++){
        struct node *p=order[i];
        for(unsigned k=0;k<8;k++)p->word[k]=0;
        for(unsigned j=0;j<ways;j++)
            if(i<inner)p->word[start+j]=(uintptr_t)order[ways*i+1+j];
        p->word[7]=i<inner?0:i-inner+1;
    }
    const struct node *root=order[0];
    free(order);
    for(uint64_t i=0;i<m;i++)keys[i]=np_next(&probe);
    np_marker();
    uint64_t checksum=0,steps=0;
    for(uint64_t i=0;i<m;i++){
        uint64_t key=keys[i];
        const struct node *p=root;
        while(!p->word[7]){
            unsigned index=(low?key:(key>>(64-shift)))&(ways-1);
            p=(struct node *)(uintptr_t)p->word[start+((index^perm)&(ways-1))];
            key=low?key>>shift:key<<shift;
            ++steps;
        }
        checksum+=p->word[7];
    }
    printf("steps %llu checksum %llu\n",(unsigned long long)steps,(unsigned long long)checksum);
    return 0;
}

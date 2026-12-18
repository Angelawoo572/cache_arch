// A cached decision follows the feature vector, never the old field number.
#include "retain_memo.hh"
#include <cassert>

int main() {
    retain::Memo m;
    relay::Offer q{};
    q.n=2;
    q.features[0][0]=12;
    q.features[1][0]=3;
    q.word={2,5};
    unsigned mask=0;
    m.offer(20,q,1u<<5);
    assert(!m.read(21,q,mask));
    m.enabled=true;
    m.offer(30,q,1u<<5);
    assert(!m.read(30,q,mask));
    assert(m.read(31,q,mask) && mask==(1u<<5));
    q.word={7,1};
    assert(m.read(32,q,mask) && mask==(1u<<1));
    q.features[1][7]=1;
    assert(!m.read(33,q,mask));
    m.offer(40,q,0);
    m.offer(41,q,1u<<7);
    assert(!m.read(40,q,mask));
    assert(m.read(41,q,mask) && !mask);
    assert(m.read(42,q,mask) && !mask);
    q.n=1;
    assert(!m.read(43,q,mask));
}

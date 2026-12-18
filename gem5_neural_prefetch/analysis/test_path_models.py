"""Check the eight offline gradient implementations and padding behavior."""
import numpy as np
import path_encoders as enc


def check(kind):
    rng = np.random.default_rng(11)
    x = rng.uniform(.1, .9, (4, 4, enc.D))
    x[1, 2:] = 0
    x[2] = 0
    valid = np.any(x != 0, axis=2)
    y = rng.integers(2, size=valid.shape)
    wt = valid*rng.uniform(.2, 1., size=valid.shape)
    p = {k: rng.normal(0, .12, shape) for k, shape in enc._shapes(kind, 4).items()}
    data = enc._tokens(kind, x)
    result = enc._pass(kind, p, data, valid, labels=y, weight=wt)
    assert result.keys() == p.keys()

    def objective():
        z = enc._pass(kind, p, data, valid)[valid]
        return np.sum(wt[valid]*(np.logaddexp(0, z) - y[valid]*z))

    for key, value in p.items():
        assert value.shape == result[key].shape
        direction = rng.normal(size=value.shape)
        step = 1.e-6
        p[key] = value + step*direction
        plus = objective()
        p[key] = value - step*direction
        minus = objective()
        p[key] = value
        np.testing.assert_allclose((plus-minus)/(2*step), (direction*result[key]).sum(),
                                   atol=1.e-7, rtol=1.e-4, err_msg=kind+" "+key)
    z = enc.logits(enc.Model(kind, 4, p), x)
    assert np.all(np.isfinite(z[valid])) and np.all(np.isneginf(z[~valid]))


if __name__ == "__main__":
    for name in enc.KINDS:
        check(name)
        print(name, "passed")

"""Checks on joint utility, channel symmetry and the fixed-point decoder."""

import unittest

import dual_model as model
import numpy as np


class DualTraining(unittest.TestCase):
    def test_joint_gradient_with_single_and_paired_consumers(self):
        rng = np.random.default_rng(15)
        x = rng.normal(0, 0.25, (3, 2, 16))
        mask = np.array([[True, False], [True, True], [True, True]])
        credit = rng.random((3, 2, 3))
        credit[~mask] = 0
        for heads in (0, 1, 2):
            params = tuple(p.astype("f8") for p in model._initial(17, heads, 4, 3))
            # Start away from the zero-value initialization to exercise Q and K.
            for v in params[5::3]:
                v[:] = rng.normal(0, 0.5, v.shape)

            def loss():
                return model._loss_grad(x, mask, credit, params)[0]

            _, gradients = model._loss_grad(x, mask, credit, params)
            for w, grad in zip(params, gradients, strict=True):
                step = 1e-5
                numeric = np.empty_like(w)
                for j in np.ndindex(w.shape):
                    saved = w[j]
                    w[j] = saved + step
                    hi = loss()
                    w[j] = saved - step
                    lo = loss()
                    w[j] = saved
                    numeric[j] = (hi - lo) / (2 * step)
                np.testing.assert_allclose(numeric, grad, atol=1e-7)

    def test_joint_lane_scale_and_integer_symmetry(self):
        # One feature distinguishes the valuable consumer, the other selects
        # its lead. Per-consumer normalization would lose the first signal.
        n = 96
        i = np.arange(n)
        x = np.zeros((n, 2, 16), "i1")
        x[i, i % 2, 0] = 32
        x[:, :, 1] = np.where(i[:, None] % 4 < 2, -32, 32)
        mask = np.ones((n, 2), dtype=bool)
        credit = np.zeros((n, 2, 2), "f")
        credit[i, i % 2, i % 4 // 2] = 1
        for heads in (0, 1, 2):
            ((_, image),) = model.train(x, mask, credit, heads, 8, 17, 0.02, [100])
            logits = model.score(x, mask, image)
            self.assertEqual(logits.dtype, np.int32)
            np.testing.assert_array_equal(
                logits.reshape(n, 4).argmax(1), credit.reshape(n, 4).argmax(1)
            )
            swap = model.score(x[:, ::-1], mask[:, ::-1], image)
            np.testing.assert_array_equal(
                swap.reshape(n, 4).argmax(1), credit[:, ::-1].reshape(n, 4).argmax(1)
            )
            single = mask.copy()
            single[:, 1] = False
            first = model.score(x, single, image)
            masked = x.copy()
            masked[:, 1] = 127
            np.testing.assert_array_equal(first, model.score(masked, single, image))
            self.assertFalse(first[:, 1].any())

    def test_signed_rounding_at_a_half_step(self):
        # Python and gem5 both add half and round down. A signed difference
        # of +0.5 becomes +1, while -0.5 becomes zero. Swapping lanes need
        # not preserve identical integer logits at this boundary.
        w = np.zeros((16, 4), "i4")
        w[0, 0] = 1
        q = np.zeros((4, 2), "i4")
        q[0, 0] = 1
        v = np.ones((4, 1), "i4")
        image = model.Image(0, w, np.zeros(4, "i4"), 0 * v, ((0, 0, 1, q, q, v),), 13)
        x = np.zeros((2, 2, 16), "i1")
        x[0, 0, 0] = x[1, 1, 0] = 1
        out = model.score(x, np.ones((2, 2), dtype=bool), image)
        np.testing.assert_array_equal(out[:, :, 0], [[132, 128], [128, 128]])

    def test_half_weight_tie_and_single_lane(self):
        w = np.zeros((16, 4), "i4")
        w[0, 0] = 1
        q = np.zeros((4, 2), "i4")
        v = np.ones((4, 1), "i4")
        image = model.Image(0, w, np.zeros(4, "i4"), -v, ((0, 0, 0, q, q, v),), 13)
        x = np.zeros((2, 2, 16), "i1")
        x[:, 0, 0] = 8
        x[:, 1, 0] = 2
        mask = np.array([[True, True], [True, False]])
        out = model.score(x, mask, image)
        np.testing.assert_array_equal(out[:, :, 0], [[-3 * 256, 3 * 256], [0, 0]])


if __name__ == "__main__":
    unittest.main()

"""Independent checks for the CPU implementation. Run python -m unittest discover -s tests."""

from itertools import product
import unittest

import numpy as np

from paired_kv import allocate, pack_labels, read_cost, unpack_labels


class ReadCostTests(unittest.TestCase):
    def test_unsealed_mass_is_preserved(self):
        # Only 25% of this reader's attention lands in the sealed block.
        p = [[0.2, 0.05, 0.0]]
        z = np.array([[[[1.0, -1.0, 0.0]], [[0.0, 1.0, 0.0]], [[1e5] * 3]]])
        actual = read_cost(p, z)
        expected = [[0.2 * (np.e - 2), 0.2 / np.e + 0.05 * (np.e - 2), 0.0]]
        np.testing.assert_allclose(actual, expected)

    def test_batched_readers_add(self):
        rng = np.random.default_rng(8)
        z = rng.normal(size=(4, 7, 8, 3))
        p = rng.dirichlet(np.ones(8), size=4)[:, :-1]
        np.testing.assert_allclose(
            read_cost(p, z),
            read_cost(p[:2], z[:2]) + read_cost(p[2:], z[2:]),
        )

    def test_bad_probability(self):
        with self.assertRaises(ValueError):
            read_cost([[0.9, 0.5]], np.zeros((1, 2, 8, 3)))


class AllocationTests(unittest.TestCase):
    def test_against_exhaustive_search(self):
        rng = np.random.default_rng(41)
        for d in range(1, 7):
            costs = rng.random((4, d, 3))
            feasible = [w for w in product(range(3), repeat=d) if sum(w) == d]
            plans = allocate(costs)
            for head, plan in zip(costs, plans):
                self.assertEqual(plan.sum(), 2 * d)
                optimum = min(head[np.arange(d), w].sum() for w in feasible)
                self.assertAlmostEqual(head[np.arange(d), plan - 1].sum(), optimum)
                np.testing.assert_array_equal(plan, allocate(head))

    def test_ties_and_nonfinite_cost(self):
        # Ties favor the smaller width for the last visited channel.
        np.testing.assert_array_equal(allocate(np.ones((2, 3))), [3, 1])
        with self.assertRaises(ValueError):
            allocate([[1.0, 2.0, np.nan]])


class PackingTests(unittest.TestCase):
    def test_bit_order(self):
        # Receiver labels 4, 5, 6, 7 place high bits in the donor slots.
        widths = [1, 3, 2]
        labels = np.tile([[0, 1, 0, 1], [4, 5, 6, 7], [0, 1, 2, 3]], (1, 16))
        data = pack_labels(labels, widths)
        np.testing.assert_array_equal(data[:, 0], [0xEE, 0xE4, 0xE4])
        np.testing.assert_array_equal(unpack_labels(data, widths), labels)

    def test_mixed_and_uniform(self):
        rng = np.random.default_rng(12)
        for widths in [np.full(128, 2), rng.permutation([1, 2, 3, 2] * 32)]:
            labels = rng.integers(0, 1 << widths[:, None], size=(128, 64))
            data = pack_labels(labels, widths)
            self.assertEqual(data.nbytes, 2048)
            np.testing.assert_array_equal(unpack_labels(data, widths), labels)

    def test_rejects_invalid_blocks(self):
        for widths, label in (([1, 2], 0), ([1, 3], 2), ([1, 3], -1)):
            with self.assertRaises(ValueError):
                pack_labels(np.full((2, 64), label), widths)


if __name__ == "__main__":
    unittest.main()

import itertools
import math
import random
import unittest

from monogenic_norms import MonogenicOrder, determinant


def leibniz(a):
    total = 0
    for p in itertools.permutations(range(len(a))):
        odd = sum(x > y for i, x in enumerate(p) for y in p[i+1:]) % 2
        total += (-1 if odd else 1) * math.prod(a[i][j] for i, j in enumerate(p))
    return total


class TestMonogenicNorms(unittest.TestCase):
    def test_validation(self):
        for bad in ([], [1], [1, 2], [1, 1, 0]):
            with self.assertRaises(ValueError):
                MonogenicOrder(bad)
        with self.assertRaises(TypeError):
            MonogenicOrder([1.5, 1])
        with self.assertRaises(ValueError):
            determinant([[1, 2]])

    def test_determinant_against_leibniz(self):
        rng = random.Random(2027)
        for n in range(6):
            for _ in range(100):
                a = [[rng.randrange(-5, 6) for _ in range(n)] for _ in range(n)]
                self.assertEqual(determinant(a), leibniz(a))

    def test_reduction_and_matrix_columns(self):
        order = MonogenicOrder([2, -1, 0, 1])
        self.assertEqual(order.reduce([0, 0, 0, 1, 1]), (-2, -1, 1))
        a = [2, -7, 4, 6, 1]
        cols = tuple(zip(*order.multiplication_matrix(a)))
        for i, col in enumerate(cols):
            self.assertEqual(col, order.multiply(a, [0] * i + [1]))

    def test_norm_multiplicativity_and_unit_certificates(self):
        rng = random.Random(9813)
        for d in range(1, 6):
            for _ in range(120):
                order = MonogenicOrder([rng.randrange(-3, 4) for _ in range(d)] + [1])
                a = [rng.randrange(-5, 6) for _ in range(d + 4)]
                b = [rng.randrange(-5, 6) for _ in range(d + 1)]
                self.assertEqual(order.norm(order.multiply(a, b)), order.norm(a)*order.norm(b))
                inv = order.unit_inverse(a)
                self.assertEqual(inv is not None, abs(order.norm(a)) == 1)
                if inv is not None:
                    self.assertEqual(order.multiply(a, inv), order.reduce([1]))

    def test_reducible_and_nonreduced_quotients(self):
        order = MonogenicOrder([-1, 0, 1])
        self.assertEqual(order.norm([1, 1]), 0)
        self.assertIsNone(order.unit_inverse([1, 1]))
        self.assertEqual(order.unit_inverse([0, 1]), (0, 1))
        nil = MonogenicOrder([0, 0, 0, 1])
        self.assertEqual(nil.unit_inverse([1, 7, -4]), (1, -7, 53))
        self.assertIsNone(nil.unit_inverse([2, 1]))

    def test_large_exact_integers(self):
        a = (1 << 509) + 11
        order = MonogenicOrder([0, 0, 1])
        self.assertEqual(order.norm([a, -a]), a*a)
        self.assertEqual(order.unit_inverse([1, a]), (1, -a))
        self.assertEqual(determinant([[0, a], [a, 1]]), -a*a)


if __name__ == "__main__":
    unittest.main()

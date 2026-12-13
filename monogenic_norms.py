"""Exact arithmetic in Z[t]/(f) for any positive-degree monic f."""

from dataclasses import dataclass
from operator import index


def determinant(matrix):
    """Return an exact determinant using pivoted fraction-free elimination."""
    a = [list(map(index, row)) for row in matrix]
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError("expected a square matrix")
    if n == 0:
        return 1
    sign = last = 1
    for k in range(n - 1):
        pivot_row = next((i for i in range(k, n) if a[i][k]), None)
        if pivot_row is None:
            return 0
        if pivot_row != k:
            a[k], a[pivot_row] = a[pivot_row], a[k]
            sign = -sign
        pivot = a[k][k]
        for i in range(k + 1, n):
            cross = a[i][k]
            for j in range(k + 1, n):
                a[i][j], remainder = divmod(
                    a[i][j] * pivot - cross * a[k][j], last
                )
                if remainder:
                    raise ArithmeticError("fraction-free division was not exact")
            a[i][k] = 0
        last = pivot
    return sign * a[-1][-1]


@dataclass(frozen=True)
class MonogenicOrder:
    """A monic integer-polynomial quotient, not necessarily a domain."""
    modulus: tuple

    def __init__(self, modulus):
        mod = tuple(map(index, modulus))
        if len(mod) < 2 or mod[-1] != 1:
            raise ValueError("expected a positive-degree monic modulus")
        object.__setattr__(self, "modulus", mod)

    @property
    def degree(self):
        return len(self.modulus) - 1

    def reduce(self, coefficients):
        """Reduce ascending integer coefficients to a fixed-length tuple."""
        d = self.degree
        a = list(map(index, coefficients))
        a.extend([0] * max(0, d - len(a)))
        for k in range(len(a) - 1, d - 1, -1):
            top = a[k]
            if top:
                for j in range(d):
                    a[k - d + j] -= top * self.modulus[j]
        return tuple(a[:d])

    def multiply(self, left, right):
        a, b = self.reduce(left), self.reduce(right)
        coeffs = [0] * (2 * self.degree - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                coeffs[i + j] += x * y
        return self.reduce(coeffs)

    def multiplication_matrix(self, coefficients):
        """Rows of the action of multiplication on the power basis."""
        col = self.reduce(coefficients)
        cols = []
        for _ in range(self.degree):
            cols.append(col)
            col = self.reduce((0, *col))
        return tuple(zip(*cols))

    def norm(self, coefficients):
        return determinant(self.multiplication_matrix(coefficients))

    def unit_inverse(self, coefficients):
        """Return the canonical inverse of a unit, or None for a nonunit."""
        a = self.reduce(coefficients)
        rows = self.multiplication_matrix(a)
        n = determinant(rows)
        if abs(n) != 1:
            return None
        out = []
        for col in range(self.degree):
            replaced = (r[:col] + (int(i == 0),) + r[col+1:]
                        for i, r in enumerate(rows))
            out.append(n * determinant(replaced))
        result = tuple(out)
        if self.multiply(a, result) != self.reduce([1]):
            raise ArithmeticError("unit inverse failed verification")
        return result

# Monogenic norms

Dependency-free Python arithmetic in a quotient Z[t]/(f) for a monic integer
polynomial f. The quotient need not be a domain. Coefficients are ordered
from constant to highest degree. The norm here is the signed determinant
of multiplication on the integer power basis, not a Euclidean norm.

```python
from monogenic_norms import MonogenicOrder

ring = MonogenicOrder([-1, -1, 1])  # t² − t − 1
assert ring.multiply([0, 1], [0, 1]) == (1, 1)
assert ring.norm([0, 1]) == -1
assert ring.unit_inverse([0, 1]) == (-1, 1)
```

`reduce` gives canonical coefficients; `multiplication_matrix` returns matrix
rows. `unit_inverse` returns `None` for a nonunit. A unimodular multiplication
matrix gives an integral preimage of 1; the implementation finds it by
Cramer's rule and verifies it by multiplication.

Test with `python3 -m unittest -v`. MIT license.

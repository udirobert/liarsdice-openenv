# Exact evaluator

`exact.py` builds a small local C++ shared library with the system C++ compiler.
No Python binding dependency is required; Python calls it through `ctypes`.

```python
from liarsdice_openenv.evaluation.exact import exact_evaluate

# Null strategy tables mean the authors' all-zero/uniform-over-legal-actions convention.
print(exact_evaluate(faces=3))  # regression check against the supplementary fixture
print(exact_evaluate(faces=5))  # paper-scoped LiDi 2D5F; uses large exact workspaces
```

Behavior tables, when supplied, use backend row order:

- dice types are sorted private-dice multisets in lexicographic order;
- masks are ascending bitsets over lexicographically ordered bids;
- rows are grouped by dice type, then same-parity mask order;
- action columns use the authors' local available-action indexing, with call after
  the legal bid actions;
- non-positive rows are interpreted as uniform over legal actions.

LiDi 2D5F exact evaluation is inherently large: each behavior table is millions
of rows, and the exact dynamic-programming workspace is hundreds of MB. That is
a property of exact imperfect-information evaluation, not of the gameplay server.
For uniform baselines pass `None` rather than materializing giant zero tables.

The implementation is a clean Python/C++ evaluation utility written for this
environment from the public game semantics, with row/mask conventions matched to
the authors' supplementary evaluator. The `faces=3` regression target is
`ev0≈0.009259259259`, `expl0≈0.741157855253`, `expl1≈0.736834009802`.

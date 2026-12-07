"""Ranking metrics over judged retrieval results.

Inputs are the ranked results, each reduced to the set of relevance targets it contains (empty
when the result is not relevant), and the grade of every target (1 = relevant, higher = more
important). A target is whatever the dataset judges: here, an evidence passage (see
:mod:`rag_system.evaluation.dataset`).

Definitions, for the first ``k`` results:

- **Recall@k**: share of targets contained in at least one result.
- **Precision@k**: share of the ``k`` positions holding a result that contains any target.
  Positions past the end of a shorter list count as not relevant.
- **Reciprocal rank**: ``1 / rank`` of the first result containing any target; 0 if none.
- **nDCG@k**: graded, with gain = grade and discount ``log2(rank + 1)``. Each target is credited
  once, at the first result that contains it, and each result is credited with at most one
  target (the highest-graded one not yet credited). Overlapping chunks that repeat a passage
  therefore earn nothing extra, and the score never exceeds 1.
"""

import math
from collections.abc import Mapping, Sequence

type Judged = Sequence[frozenset[str]]


def _check(judged: Judged, grades: Mapping[str, int], k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    if not grades:
        raise ValueError("a query needs at least one relevance target")
    if any(grade < 1 for grade in grades.values()):
        raise ValueError("grades must be at least 1")
    unknown = set().union(*judged) - grades.keys() if judged else set()
    if unknown:
        raise ValueError(f"results name targets without a grade: {sorted(unknown)}")


def recall_at_k(judged: Judged, grades: Mapping[str, int], k: int) -> float:
    _check(judged, grades, k)
    found: set[str] = set().union(*judged[:k]) if judged[:k] else set()
    return len(found) / len(grades)


def precision_at_k(judged: Judged, grades: Mapping[str, int], k: int) -> float:
    _check(judged, grades, k)
    return sum(1 for targets in judged[:k] if targets) / k


def reciprocal_rank(judged: Judged, grades: Mapping[str, int]) -> float:
    _check(judged, grades, 1)
    for rank, targets in enumerate(judged, start=1):
        if targets:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(judged: Judged, grades: Mapping[str, int], k: int) -> float:
    _check(judged, grades, k)
    credited: set[str] = set()
    dcg = 0.0
    for rank, targets in enumerate(judged[:k], start=1):
        fresh = targets - credited
        if not fresh:
            continue
        best = max(fresh, key=lambda target: (grades[target], target))
        credited.add(best)
        dcg += grades[best] / math.log2(rank + 1)
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(ideal, start=1))
    return dcg / idcg

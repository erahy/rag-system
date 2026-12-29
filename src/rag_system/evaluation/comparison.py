"""Compare two recorded retrieval runs query by query.

A mean can rise because one query gained a lot while several lost a little. :func:`compare_records`
pairs the queries of two :class:`ExperimentRecord` rows by the rank of the first relevant chunk,
and :func:`summarize` counts how many got better, worse or stayed the same, for all queries and per
group, with an exact sign test as a check on how much such a count can mean.

Nothing is run again: the rank is ``1 / reciprocal rank``, which every record already holds.
"""

import math
from collections.abc import Sequence
from statistics import fmean

from pydantic import BaseModel, ConfigDict, Field

from rag_system.evaluation.experiment import ExperimentRecord

ALL_QUERIES = "all"
OTHER_QUERIES = "other"


class NotComparableError(ValueError):
    """The two records measured different corpora, datasets or cut-offs."""


class QueryComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    query_id: str
    baseline_rank: int | None = Field(
        description="Rank of the first relevant chunk; None when none was retrieved."
    )
    candidate_rank: int | None

    @property
    def gain(self) -> int:
        """1 when the candidate ranks a relevant chunk higher, -1 when lower, 0 when equal."""
        baseline = math.inf if self.baseline_rank is None else self.baseline_rank
        candidate = math.inf if self.candidate_rank is None else self.candidate_rank
        return (candidate < baseline) - (candidate > baseline)


class ComparisonSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    queries: int
    better: int
    worse: int
    same: int = Field(description="Equal ranks, including queries neither run found.")
    sign_test_p: float
    baseline_mrr: float
    candidate_mrr: float


def compare_records(
    baseline: ExperimentRecord, candidate: ExperimentRecord
) -> list[QueryComparison]:
    """Pair every query of the two runs, in dataset order.

    Raises:
        NotComparableError: the runs differ in corpus, dataset or cut-offs.
    """
    if not baseline.comparable_with(candidate):
        raise NotComparableError(
            "the runs differ in corpus, dataset or cut-offs, so their ranks do not compare"
        )
    return [
        QueryComparison(
            query_id=query_id,
            baseline_rank=_first_rank(metrics["mrr"]),
            candidate_rank=_first_rank(candidate.per_query[query_id]["mrr"]),
        )
        for query_id, metrics in baseline.per_query.items()
    ]


def summarize(
    comparisons: Sequence[QueryComparison], prefixes: Sequence[str] = ()
) -> list[ComparisonSummary]:
    """All queries, then one summary per query-id prefix, then the queries no prefix matches.

    A query belongs to the first prefix it starts with. Groups without queries are left out.
    """
    groups: dict[str, list[QueryComparison]] = {ALL_QUERIES: list(comparisons)}
    if prefixes:
        groups |= {prefix: [] for prefix in prefixes}
        rest: list[QueryComparison] = []
        for comparison in comparisons:
            matching = (p for p in prefixes if comparison.query_id.startswith(p))
            prefix = next(matching, None)
            (rest if prefix is None else groups[prefix]).append(comparison)
        groups[OTHER_QUERIES] = rest
    return [_summary(name, group) for name, group in groups.items() if group]


def sign_test_p(better: int, worse: int) -> float:
    """Two-sided exact sign test: the chance of a split at least this uneven if a changed query
    were equally likely to get better or worse. Unchanged queries are left out; 1.0 without any
    change."""
    changed = better + worse
    tail = sum(math.comb(changed, k) for k in range(min(better, worse) + 1))
    return min(1.0, 2 * tail / (1 << changed))


def _summary(name: str, group: Sequence[QueryComparison]) -> ComparisonSummary:
    gains = [comparison.gain for comparison in group]
    better, worse = gains.count(1), gains.count(-1)
    return ComparisonSummary(
        name=name,
        queries=len(group),
        better=better,
        worse=worse,
        same=gains.count(0),
        sign_test_p=sign_test_p(better, worse),
        baseline_mrr=fmean(_reciprocal(c.baseline_rank) for c in group),
        candidate_mrr=fmean(_reciprocal(c.candidate_rank) for c in group),
    )


def _first_rank(reciprocal_rank: float) -> int | None:
    """Exact for ranks below 1000: records round metrics to six decimals."""
    return None if reciprocal_rank == 0 else round(1 / reciprocal_rank)


def _reciprocal(rank: int | None) -> float:
    return 0.0 if rank is None else 1 / rank

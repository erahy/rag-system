"""Ranking metrics checked against values worked out by hand."""

import math

import pytest

from rag_system.evaluation import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

NONE: frozenset[str] = frozenset()
A, B, C = frozenset({"a"}), frozenset({"b"}), frozenset({"c"})
GRADES = {"a": 3, "b": 2, "c": 1}


def test_recall_counts_distinct_targets_found_in_the_top_k() -> None:
    judged = [NONE, A, A, B]
    assert recall_at_k(judged, GRADES, 1) == 0.0
    assert recall_at_k(judged, GRADES, 2) == pytest.approx(1 / 3)
    assert recall_at_k(judged, GRADES, 3) == pytest.approx(1 / 3), "a repeated hit adds nothing"
    assert recall_at_k(judged, GRADES, 10) == pytest.approx(2 / 3)
    assert recall_at_k([A | B | C], GRADES, 1) == 1.0, "one chunk may hold several passages"


def test_precision_counts_relevant_positions_and_pads_short_lists() -> None:
    judged = [A, NONE, B]
    assert precision_at_k(judged, GRADES, 1) == 1.0
    assert precision_at_k(judged, GRADES, 2) == 0.5
    assert precision_at_k(judged, GRADES, 3) == pytest.approx(2 / 3)
    assert precision_at_k(judged, GRADES, 6) == pytest.approx(2 / 6)


def test_reciprocal_rank_of_the_first_relevant_result() -> None:
    assert reciprocal_rank([A], GRADES) == 1.0
    assert reciprocal_rank([NONE, NONE, C], GRADES) == pytest.approx(1 / 3)
    assert reciprocal_rank([NONE, NONE], GRADES) == 0.0
    assert reciprocal_rank([], GRADES) == 0.0


def test_ndcg_is_one_for_the_ideal_order_and_lower_otherwise() -> None:
    assert ndcg_at_k([A, B, C], GRADES, 3) == pytest.approx(1.0)
    # Reversed: DCG = 1/1 + 2/log2(3) + 3/2; ideal = 3/1 + 2/log2(3) + 1/2.
    expected = (1 + 2 / math.log2(3) + 3 / 2) / (3 + 2 / math.log2(3) + 1 / 2)
    assert ndcg_at_k([C, B, A], GRADES, 3) == pytest.approx(expected)
    assert ndcg_at_k([NONE, NONE], GRADES, 2) == 0.0


def test_ndcg_credits_each_target_once_and_never_exceeds_one() -> None:
    # Overlapping chunks repeating the best passage earn nothing after the first.
    repeated = ndcg_at_k([A, A, A], GRADES, 3)
    assert repeated == pytest.approx(3 / (3 + 2 / math.log2(3) + 1 / 2))
    # A chunk holding every passage is credited with its best one only.
    assert ndcg_at_k([A | B | C], GRADES, 1) == pytest.approx(1.0)
    assert ndcg_at_k([A | B | C, B | C, C], GRADES, 3) == pytest.approx(1.0)


def test_ndcg_ideal_is_cut_at_k() -> None:
    # With k=1 only the best grade counts toward the ideal, so finding 'a' first is perfect.
    assert ndcg_at_k([A, NONE], GRADES, 1) == pytest.approx(1.0)
    assert ndcg_at_k([B], GRADES, 1) == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("judged", "grades", "k", "message"),
    [
        ([A], GRADES, 0, "k must be positive"),
        ([A], {}, 1, "at least one relevance target"),
        ([A], {"a": 0}, 1, "at least 1"),
        ([frozenset({"z"})], GRADES, 1, "without a grade"),
    ],
)
def test_invalid_inputs_are_rejected(
    judged: list[frozenset[str]], grades: dict[str, int], k: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ndcg_at_k(judged, grades, k)

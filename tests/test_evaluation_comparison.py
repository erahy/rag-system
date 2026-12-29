"""Per-query comparison of recorded runs, and ``python -m rag_system compare``."""

import io
from pathlib import Path

import pytest

from rag_system.cli import EXIT_OK, EXIT_USAGE, main
from rag_system.evaluation import (
    ExperimentRecord,
    NotComparableError,
    append_record,
    compare_records,
    load_records,
    sign_test_p,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
V2_RESULTS = ROOT / "benchmarks" / "driftwood" / "v2" / "results.jsonl"


@pytest.fixture(scope="module")
def recorded() -> ExperimentRecord:
    return load_records(V2_RESULTS)[1]


def with_ranks(record: ExperimentRecord, ranks: dict[str, int | None]) -> ExperimentRecord:
    """``record`` reduced to these queries, with the metrics a run with these ranks records."""
    per_query = {
        query_id: {"mrr": 0.0 if rank is None else round(1 / rank, 6)}
        for query_id, rank in ranks.items()
    }
    return record.model_copy(update={"per_query": per_query})


def compare(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    return main(["compare", *argv], out=out, err=err), out.getvalue(), err.getvalue()


def test_ranks_are_paired_and_not_found_is_worse_than_any_rank(recorded: ExperimentRecord) -> None:
    baseline = with_ranks(recorded, {"a": 3, "b": 1, "c": None, "d": 10, "e": None, "f": 7})
    candidate = with_ranks(recorded, {"f": 7, "e": None, "d": None, "c": 9, "b": 2, "a": 1})

    comparisons = compare_records(baseline, candidate)

    assert [(c.query_id, c.baseline_rank, c.candidate_rank, c.gain) for c in comparisons] == [
        ("a", 3, 1, 1),
        ("b", 1, 2, -1),
        ("c", None, 9, 1),
        ("d", 10, None, -1),
        ("e", None, None, 0),
        ("f", 7, 7, 0),
    ]


def test_ranks_survive_the_rounding_of_records(recorded: ExperimentRecord) -> None:
    ranks: dict[str, int | None] = {str(rank): rank for rank in range(1, 1000)}
    record = with_ranks(recorded, ranks)
    assert {c.query_id: c.baseline_rank for c in compare_records(record, record)} == ranks


def test_groups_split_the_queries_without_overlap(recorded: ExperimentRecord) -> None:
    baseline = with_ranks(recorded, {"id-x-1": 2, "id-2": 2, "para-1": 1, "plain": None})
    candidate = with_ranks(recorded, {"id-x-1": 1, "id-2": 4, "para-1": 1, "plain": 2})

    rows = summarize(compare_records(baseline, candidate), ["id-x-", "id-", "para-", "unused-"])

    assert [(r.name, r.queries, r.better, r.worse, r.same) for r in rows] == [
        ("all", 4, 2, 1, 1),
        ("id-x-", 1, 1, 0, 0),
        ("id-", 1, 0, 1, 0),
        ("para-", 1, 0, 0, 1),
        ("other", 1, 1, 0, 0),
    ]
    assert (rows[-1].baseline_mrr, rows[-1].candidate_mrr) == (0.0, 0.5)


@pytest.mark.parametrize(
    ("better", "worse", "expected"),
    [(0, 0, 1.0), (1, 0, 1.0), (3, 3, 1.0), (6, 0, 0.03125), (0, 6, 0.03125), (9, 4, 0.266846)],
)
def test_sign_test(better: int, worse: int, expected: float) -> None:
    assert sign_test_p(better, worse) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("field", ["corpus", "dataset", "k_values"])
def test_runs_on_different_inputs_are_refused(recorded: ExperimentRecord, field: str) -> None:
    value: object = (1, 3)
    if field != "k_values":
        value = getattr(recorded, field).model_copy(update={"sha256": "0" * 64})
    with pytest.raises(NotComparableError):
        compare_records(recorded, recorded.model_copy(update={field: value}))


def test_the_recorded_reranking_run_matches_what_the_readme_reports() -> None:
    code, out, err = compare(str(V2_RESULTS), "2", "7", "--group", "id-", "--group", "para-")

    assert (code, err) == (EXIT_OK, "")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"```text\n{out}```" in readme
    assert "MRR improves for 9\n  queries and gets worse for 4" in readme


def test_group_means_equal_the_recorded_means() -> None:
    records = load_records(V2_RESULTS)
    for candidate in records[1:]:
        [row] = summarize(compare_records(records[0], candidate))
        assert row.baseline_mrr == pytest.approx(records[0].mean["mrr"], abs=1e-6)
        assert row.candidate_mrr == pytest.approx(candidate.mean["mrr"], abs=1e-6)


def test_without_row_numbers_the_rows_are_listed() -> None:
    code, out, err = compare(str(V2_RESULTS))
    lines = out.splitlines()
    assert (code, err, len(lines)) == (EXIT_OK, "", len(load_records(V2_RESULTS)))
    assert lines[1] == "  2  MRR 0.630  bm25:k1=1.2,b=0.75 markdown size=300 overlap=50"


def test_unusable_input_is_refused(recorded: ExperimentRecord, tmp_path: Path) -> None:
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"schema_version": 3}\n', encoding="utf-8")
    mixed = tmp_path / "mixed.jsonl"
    append_record(mixed, recorded)
    append_record(mixed, recorded.model_copy(update={"k_values": (1, 3)}))
    cases = [
        ((str(tmp_path / "missing.jsonl"),), "cannot read"),
        ((str(broken),), "cannot read"),
        ((str(V2_RESULTS), "1"), "needs two row numbers"),
        ((str(V2_RESULTS), "0", "1"), "no row 0"),
        ((str(V2_RESULTS), "1", "11"), "no row 11"),
        ((str(mixed), "1", "2"), "rows 1 and 2: the runs differ in corpus, dataset or cut-offs"),
    ]
    for argv, message in cases:
        code, out, err = compare(*argv)
        assert (code, out) == (EXIT_USAGE, ""), argv
        assert message in err, argv

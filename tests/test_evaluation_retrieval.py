"""Evaluation datasets and the end-to-end retrieval evaluation over the fixture corpus."""

import json
from pathlib import Path

import pytest

from rag_system.chunking import RecursiveChunker
from rag_system.embeddings import HashingEmbedder
from rag_system.evaluation import (
    DatasetError,
    EvalQuery,
    evaluate_retrieval,
    load_dataset,
    normalize_for_match,
)
from rag_system.ingestion import ingest_directory
from rag_system.models import Chunk, Document
from rag_system.retrieval import DenseRetriever
from rag_system.storage import InMemoryVectorStore, MetadataFilter, SearchHit

QUERIES = [
    {
        "id": "install-macos",
        "query": "install python homebrew macos",
        "passages": [{"text": "Install Python with Homebrew", "grade": 2}],
    },
    {
        "id": "hybrid",
        "query": "hybrid search keyword vector scores",
        "passages": [{"text": "Hybrid search mixes keyword and vector scores."}],
    },
    {
        "id": "retriever-role",
        "query": "what does a retriever find",
        "passages": [
            {"text": "A retriever finds passages that are relevant to a question.", "grade": 3},
            {"text": "The generator then answers using only those passages", "grade": 1},
        ],
    },
]


def write_jsonl(path: Path, rows: list[object]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def chunk(text: str) -> Chunk:
    document = Document.create(source="s.txt", media_type="text/plain", text=text)
    return Chunk.from_span(document, index=0, start=0, end=len(text))


class TestDataset:
    def test_passages_match_chunks_regardless_of_case_and_whitespace(self) -> None:
        query = EvalQuery.model_validate(QUERIES[1])
        assert query.targets_in(chunk("BM25\nHybrid search   mixes\n keyword and VECTOR scores."))
        assert not query.targets_in(chunk("Hybrid search mixes keyword scores."))
        assert normalize_for_match("  A\tB\n\nc ") == "a b c"

    def test_loads_jsonl_skipping_blank_lines(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "eval.jsonl", [*QUERIES])
        path.write_text(path.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
        assert [q.id for q in load_dataset(path)] == ["install-macos", "hybrid", "retriever-role"]

    @pytest.mark.parametrize(
        ("rows", "message"),
        [
            ([QUERIES[0], QUERIES[0]], "2: duplicate query id 'install-macos'"),
            ([{"id": "q", "query": "x", "passages": []}], r"(?s)1: .*passages"),
            ([{"id": "q", "query": "x", "passages": [{"text": "a", "grade": 4}]}], "grade"),
            (
                [{"id": "q", "query": "x", "passages": [{"text": "A b"}, {"text": "a  B"}]}],
                "distinct",
            ),
            ([{"id": "q", "query": "x", "passages": [{"text": "a"}], "extra": 1}], "extra"),
            ([], "no queries"),
        ],
    )
    def test_invalid_datasets_name_the_line(
        self, tmp_path: Path, rows: list[object], message: str
    ) -> None:
        with pytest.raises(DatasetError, match=message):
            load_dataset(write_jsonl(tmp_path / "eval.jsonl", rows))

    def test_unreadable_file(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="cannot read"):
            load_dataset(tmp_path / "missing.jsonl")


def fixture_retriever(fixtures_dir: Path) -> DenseRetriever:
    ingested = ingest_directory(fixtures_dir)
    assert ingested.failures == []
    chunker = RecursiveChunker(chunk_size=200, chunk_overlap=0)
    chunks = [c for document in ingested.documents for c in chunker.chunk(document)]
    embedder = HashingEmbedder(dimensions=512)
    retriever = DenseRetriever(
        embedder,
        InMemoryVectorStore(model_name=embedder.model_name, dimensions=embedder.dimensions),
    )
    retriever.index(chunks)
    return retriever


def test_dense_baseline_on_the_fixture_corpus(fixtures_dir: Path, tmp_path: Path) -> None:
    dataset = load_dataset(write_jsonl(tmp_path / "eval.jsonl", [*QUERIES]))
    report = evaluate_retrieval(fixture_retriever(fixtures_dir), dataset, k_values=(1, 3))

    assert report.query_count == 3
    assert report.k_values == (1, 3)
    by_id = {q.query_id: q for q in report.queries}
    # Deterministic baseline values, kept as a regression reference. With 200-character
    # recursive chunks the "## macOS" heading ends up in the Linux chunk, which outranks the
    # Homebrew sentence: the kind of miss heading-aware chunking is meant to fix.
    assert by_id["install-macos"].metrics["mrr"] == 0.5
    assert by_id["install-macos"].metrics["recall@1"] == 0.0
    assert by_id["install-macos"].metrics["recall@3"] == 1.0
    assert by_id["hybrid"].metrics["recall@1"] == 1.0
    assert by_id["retriever-role"].metrics["recall@3"] == 1.0
    assert by_id["retriever-role"].missed == ()
    for evaluation in report.queries:
        assert len(evaluation.retrieved) <= 3
        assert all(0.0 <= value <= 1.0 for value in evaluation.metrics.values())
    assert set(report.mean) == {
        "recall@1",
        "precision@1",
        "ndcg@1",
        "recall@3",
        "precision@3",
        "ndcg@3",
        "mrr",
    }
    assert report.mean["mrr"] == pytest.approx(sum(q.metrics["mrr"] for q in report.queries) / 3)
    summary = report.summary()
    assert summary.startswith("dense:hashing")
    assert "recall@3" in summary
    assert summary.splitlines()[-1].strip().startswith("mrr")


class EmptyRetriever:
    name = "empty"

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        return []


def test_queries_with_no_results_score_zero_and_list_every_passage_as_missed() -> None:
    query = EvalQuery.model_validate(QUERIES[2])
    report = evaluate_retrieval(EmptyRetriever(), [query], k_values=(5,))
    [evaluation] = report.queries
    assert set(evaluation.metrics.values()) == {0.0}
    assert len(evaluation.missed) == 2
    assert evaluation.found == ()


def test_invalid_evaluation_arguments() -> None:
    query = EvalQuery.model_validate(QUERIES[0])
    with pytest.raises(ValueError, match="dataset"):
        evaluate_retrieval(EmptyRetriever(), [])
    with pytest.raises(ValueError, match="positive"):
        evaluate_retrieval(EmptyRetriever(), [query], k_values=(0, 3))

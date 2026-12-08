"""Experiment records, fingerprints, the committed Driftwood benchmark and the evaluate CLI."""

import io
import json
import shutil
from pathlib import Path

import pytest

from rag_system.cli import EXIT_OK, EXIT_USAGE, main
from rag_system.config import ChunkingSettings, ChunkingStrategy
from rag_system.embeddings import HashingEmbedder
from rag_system.evaluation import (
    ExperimentError,
    ExperimentRecord,
    append_record,
    load_dataset,
    load_records,
    normalize_for_match,
    run_experiment,
)
from rag_system.evaluation.experiment import corpus_fingerprint, dataset_fingerprint
from rag_system.ingestion import ingest_directory

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood"
CORPUS = BENCHMARK / "corpus"
QUERIES = BENCHMARK / "queries.jsonl"
RESULTS = BENCHMARK / "results.jsonl"


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def experiment(corpus: Path = CORPUS, **chunking: object) -> ExperimentRecord:
    settings = ChunkingSettings.model_validate(
        {"strategy": "recursive", "chunk_size": 300, "chunk_overlap": 50, **chunking}
    )
    return run_experiment(
        corpus,
        load_dataset(QUERIES),
        chunking=settings,
        embedder=HashingEmbedder(dimensions=256),
        dataset_path=QUERIES,
    )


class TestCommittedBenchmark:
    def test_every_passage_occurs_in_exactly_one_document(self) -> None:
        documents = ingest_directory(CORPUS)
        assert documents.failures == []
        texts = {Path(d.source).name: normalize_for_match(d.text) for d in documents.documents}
        problems = []
        for query in load_dataset(QUERIES):
            for passage in query.passages:
                needle = normalize_for_match(passage.text)
                found = [name for name, text in texts.items() if needle in text]
                if len(found) != 1:
                    problems.append((query.id, passage.text, found))
        assert problems == []

    def test_passages_are_shorter_than_the_smallest_recorded_chunk_size(self) -> None:
        smallest = min(r.chunking.chunk_size for r in load_records(RESULTS))
        longest = max(len(p.text) for q in load_dataset(QUERIES) for p in q.passages)
        assert longest < smallest // 2, "a passage split across chunks is found in neither"

    def test_recorded_results_reproduce_exactly(self) -> None:
        records = load_records(RESULTS)
        assert records, "the benchmark has recorded baselines"
        for recorded in records:
            assert recorded.embedding.model_name == "hashing-blake2b-256"
            rerun = run_experiment(
                CORPUS,
                load_dataset(QUERIES),
                chunking=recorded.chunking,
                embedder=HashingEmbedder(dimensions=recorded.embedding.dimensions),
                dataset_path=QUERIES,
                k_values=recorded.k_values,
            )
            assert rerun.comparable_with(recorded), recorded.label()
            assert rerun.chunks == recorded.chunks, recorded.label()
            assert rerun.mean == recorded.mean, recorded.label()
            assert rerun.per_query == recorded.per_query, recorded.label()


class TestFingerprints:
    def test_corpus_fingerprint_ignores_line_endings_and_location(self, tmp_path: Path) -> None:
        copy = tmp_path / "elsewhere" / "corpus"
        copy.mkdir(parents=True)
        for path in CORPUS.iterdir():
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
            (copy / path.name).write_bytes(text.replace("\n", "\r\n").encode())
        original = ingest_directory(CORPUS).documents
        copied = ingest_directory(copy).documents
        assert corpus_fingerprint(copy, copied) == corpus_fingerprint(CORPUS, original)

    def test_corpus_fingerprint_changes_with_content_and_names(self, tmp_path: Path) -> None:
        copy = tmp_path / "corpus"
        shutil.copytree(CORPUS, copy)
        before = corpus_fingerprint(copy, ingest_directory(copy).documents)

        (copy / "changelog.md").rename(copy / "history.md")
        renamed = corpus_fingerprint(copy, ingest_directory(copy).documents)
        assert renamed != before

        with (copy / "history.md").open("a", encoding="utf-8") as handle:
            handle.write("\n- One more entry.\n")
        assert corpus_fingerprint(copy, ingest_directory(copy).documents) != renamed

    def test_dataset_fingerprint_changes_when_a_judgement_changes(self) -> None:
        dataset = load_dataset(QUERIES)
        changed = [dataset[0].model_copy(update={"query": "something else"}), *dataset[1:]]
        assert dataset_fingerprint(dataset) == dataset_fingerprint(load_dataset(QUERIES))
        assert dataset_fingerprint(changed) != dataset_fingerprint(dataset)


class TestRunExperiment:
    def test_record_describes_the_run(self) -> None:
        record = experiment()
        assert record.retriever == "dense:hashing-blake2b-256"
        assert record.corpus.documents == 7
        assert record.dataset.queries == 31
        assert record.chunking.strategy is ChunkingStrategy.RECURSIVE
        assert record.k_values == (1, 3, 5, 10)
        assert set(record.per_query) == {q.id for q in load_dataset(QUERIES)}
        assert set(record.mean) == set(next(iter(record.per_query.values())))
        assert all(record.missed[q] for q in record.missed)
        assert record.label() == "dense:hashing-blake2b-256 recursive size=300 overlap=50"

    def test_paths_outside_the_working_directory_are_reduced_to_names(self) -> None:
        # The test runs in a temporary working directory (see conftest).
        record = experiment()
        assert record.corpus.path == "corpus"
        assert record.dataset.path == "queries.jsonl"

    def test_same_inputs_give_the_same_metrics(self) -> None:
        assert experiment().per_query == experiment().per_query

    def test_records_with_other_cutoffs_are_not_comparable(self) -> None:
        record = experiment()
        other = record.model_copy(update={"k_values": (1, 5)})
        assert record.comparable_with(record)
        assert not record.comparable_with(other)

    def test_a_corpus_file_that_fails_to_load_stops_the_experiment(self, tmp_path: Path) -> None:
        shutil.copytree(CORPUS, tmp_path / "corpus")
        (tmp_path / "corpus" / "notes.xyz").write_text("?", encoding="utf-8")
        with pytest.raises(ExperimentError, match=r"notes\.xyz \(UnsupportedFormatError\)"):
            experiment(tmp_path / "corpus")

    def test_missing_and_empty_corpora_are_errors(self, tmp_path: Path) -> None:
        with pytest.raises(ExperimentError, match="not a directory"):
            experiment(tmp_path / "missing")
        (tmp_path / "empty").mkdir()
        with pytest.raises(ExperimentError, match="no documents"):
            experiment(tmp_path / "empty")

    def test_records_round_trip_through_a_results_file(self, tmp_path: Path) -> None:
        results = tmp_path / "out" / "results.jsonl"
        first, second = experiment(), experiment(strategy="fixed")
        append_record(results, first)
        append_record(results, second)
        assert load_records(results) == [first, second]
        assert results.read_bytes().count(b"\n") == 2


class TestEvaluateCommand:
    def test_prints_metrics_and_appends_the_record(self, tmp_path: Path) -> None:
        output = tmp_path / "results.jsonl"
        code, out, err = run_cli(
            "evaluate", str(CORPUS), str(QUERIES), "--chunk-size", "300", "--chunk-overlap",
            "50", "--k", "1", "5", "--output", str(output),
        )  # fmt: skip
        assert (code, err) == (EXIT_OK, "")
        assert out.startswith("dense:hashing-blake2b-256 recursive size=300 overlap=50\n")
        assert "corpus corpus: 7 documents" in out
        assert "  recall@5 " in out
        assert "recall@10" not in out
        [line] = output.read_text(encoding="utf-8").splitlines()
        assert json.loads(line)["k_values"] == [1, 5]

    def test_uses_embedding_settings_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RAG_EMBEDDINGS__DIMENSIONS", "64")
        code, out, _ = run_cli("evaluate", str(CORPUS), str(QUERIES))
        assert code == EXIT_OK
        assert out.startswith("dense:hashing-blake2b-64 recursive size=1000 overlap=150")

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            (["--k", "0"], "--k values must be positive"),
            (["--chunk-size", "50", "--chunk-overlap", "60"], "must be smaller than chunk_size"),
        ],
    )
    def test_bad_options_are_usage_errors(self, extra: list[str], message: str) -> None:
        code, _, err = run_cli("evaluate", str(CORPUS), str(QUERIES), *extra)
        assert code == EXIT_USAGE
        assert message in err

    def test_bad_dataset_and_corpus_are_usage_errors(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.jsonl"
        bad.write_text('{"id": "q"}\n', encoding="utf-8")
        code, _, err = run_cli("evaluate", str(CORPUS), str(bad))
        assert code == EXIT_USAGE
        assert "bad.jsonl:1" in err

        code, _, err = run_cli("evaluate", str(tmp_path / "nope"), str(QUERIES))
        assert code == EXIT_USAGE
        assert "is not a directory" in err

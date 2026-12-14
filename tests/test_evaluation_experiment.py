"""Experiment records, fingerprints, the committed Driftwood benchmark and the evaluate CLI."""

import io
import json
import re
import shutil
from pathlib import Path

import pytest

from rag_system.cli import EXIT_OK, EXIT_USAGE, main
from rag_system.config import (
    ChunkingSettings,
    ChunkingStrategy,
    RerankerProvider,
    RerankingSettings,
    RetrievalMethod,
    RetrievalSettings,
)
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
from rag_system.retrieval.keyword import tokenize

BENCHMARK = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood"
CORPUS = BENCHMARK / "corpus"
QUERIES = BENCHMARK / "queries.jsonl"
RESULTS = BENCHMARK / "results.jsonl"
V2 = BENCHMARK / "v2"

# Each version keeps its own corpus/, queries.jsonl and results.jsonl (see ADR 0006).
VERSIONS = {"v1": BENCHMARK, "v2": V2}

# A v2 query id names how it was written: "id-" asks for an exact identifier that its evidence
# contains, "para-" shares no word with its evidence except the ones below.
IDENTIFIER = re.compile(r"--?[a-z][\w-]*|\b[A-Z]{3,}\b|\w*\d[\w.]*|\w+(?:[_.]\w+)+")
FUNCTION_WORDS = frozenset(
    {"a", "an", "and", "for", "in", "is", "it", "of", "on", "or", "the", "to"}
)


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def experiment(
    corpus: Path = CORPUS,
    retrieval: RetrievalSettings | None = None,
    reranking: RerankingSettings | None = None,
    **chunking: object,
) -> ExperimentRecord:
    settings = ChunkingSettings.model_validate(
        {"strategy": "recursive", "chunk_size": 300, "chunk_overlap": 50, **chunking}
    )
    return run_experiment(
        corpus,
        load_dataset(QUERIES),
        chunking=settings,
        embedder=HashingEmbedder(dimensions=256),
        dataset_path=QUERIES,
        retrieval=retrieval,
        reranking=reranking,
    )


@pytest.mark.parametrize("version", sorted(VERSIONS))
class TestCommittedBenchmark:
    def test_every_passage_occurs_in_exactly_one_document(self, version: str) -> None:
        documents = ingest_directory(VERSIONS[version] / "corpus")
        assert documents.failures == []
        texts = {Path(d.source).name: normalize_for_match(d.text) for d in documents.documents}
        problems = []
        for query in load_dataset(VERSIONS[version] / "queries.jsonl"):
            for passage in query.passages:
                needle = normalize_for_match(passage.text)
                found = [name for name, text in texts.items() if needle in text]
                if len(found) != 1:
                    problems.append((query.id, passage.text, found))
        assert problems == []

    def test_passages_are_shorter_than_the_smallest_recorded_chunk_size(self, version: str) -> None:
        root = VERSIONS[version]
        smallest = min(r.chunking.chunk_size for r in load_records(root / "results.jsonl"))
        longest = max(len(p.text) for q in load_dataset(root / "queries.jsonl") for p in q.passages)
        assert longest < smallest // 2, "a passage split across chunks is found in neither"

    def test_recorded_results_reproduce_exactly(self, version: str) -> None:
        root = VERSIONS[version]
        corpus, queries = root / "corpus", root / "queries.jsonl"
        records = load_records(root / "results.jsonl")
        assert {r.retrieval.method for r in records} == set(RetrievalMethod)
        for recorded in records:
            embedder = None
            if recorded.embedding is not None:
                assert recorded.embedding.model_name == "hashing-blake2b-256"
                embedder = HashingEmbedder(dimensions=recorded.embedding.dimensions)
            rerun = run_experiment(
                corpus,
                load_dataset(queries),
                chunking=recorded.chunking,
                embedder=embedder,
                dataset_path=queries,
                k_values=recorded.k_values,
                retrieval=recorded.retrieval,
                reranking=recorded.reranking,
            )
            assert rerun.retriever == recorded.retriever, recorded.label()
            assert rerun.comparable_with(recorded), recorded.label()
            assert rerun.chunks == recorded.chunks, recorded.label()
            assert rerun.mean == recorded.mean, recorded.label()
            assert rerun.per_query == recorded.per_query, recorded.label()


class TestDriftwoodV2:
    def test_reranked_rows_are_recorded_beside_their_first_stage_baselines(self) -> None:
        records = load_records(V2 / "results.jsonl")
        reranked = [r for r in records if r.reranking is not None]
        assert len(reranked) == 4
        for record in reranked:
            assert record.schema_version == 3
            assert record.reranking == RerankingSettings(
                provider=RerankerProvider.LEXICAL_COVERAGE, candidate_depth=20, identifier_weight=2
            )
            [baseline] = [
                r
                for r in records
                if r.reranking is None
                and r.retrieval == record.retrieval
                and r.chunking == record.chunking
            ]
            assert record.comparable_with(baseline)
            assert (
                record.retriever == f"rerank:lexical-coverage:idw=2,depth=20[{baseline.retriever}]"
            )
        assert {(r.retrieval.method, r.chunking.strategy) for r in reranked} == {
            (method, strategy)
            for method in (RetrievalMethod.BM25, RetrievalMethod.HYBRID)
            for strategy in (ChunkingStrategy.MARKDOWN, ChunkingStrategy.RECURSIVE)
        }

    def test_contains_every_v1_document_and_query_unchanged(self) -> None:
        v1 = {Path(d.source).name: d.text for d in ingest_directory(CORPUS).documents}
        v2 = {Path(d.source).name: d.text for d in ingest_directory(V2 / "corpus").documents}
        assert {name: v2.get(name) for name in v1} == v1
        assert len(v2) > len(v1)
        v1_queries = load_dataset(QUERIES)
        assert load_dataset(V2 / "queries.jsonl")[: len(v1_queries)] == v1_queries

    def test_new_queries_are_labelled_by_how_they_were_written(self) -> None:
        v1_ids = {q.id for q in load_dataset(QUERIES)}
        new = [q for q in load_dataset(V2 / "queries.jsonl") if q.id not in v1_ids]
        assert new
        assert all(q.id.startswith(("id-", "para-")) for q in new)
        assert {q.id.split("-")[0] for q in new} == {"id", "para"}

    def test_identifier_queries_name_an_identifier_their_evidence_contains(self) -> None:
        problems = []
        for query in load_dataset(V2 / "queries.jsonl"):
            if not query.id.startswith("id-"):
                continue
            evidence = " ".join(normalize_for_match(p.text) for p in query.passages)
            names = IDENTIFIER.findall(query.query)
            if not any(name.casefold() in evidence for name in names):
                problems.append((query.id, names))
        assert problems == []

    def test_paraphrased_queries_share_no_word_with_their_evidence(self) -> None:
        problems = []
        for query in load_dataset(V2 / "queries.jsonl"):
            if not query.id.startswith("para-"):
                continue
            evidence = {token for p in query.passages for token in tokenize(p.text)}
            shared = (set(tokenize(query.query)) & evidence) - FUNCTION_WORDS
            if shared:
                problems.append((query.id, sorted(shared)))
        assert problems == []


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

    def test_bm25_needs_no_embedder_and_records_its_parameters(self) -> None:
        retrieval = RetrievalSettings.model_validate({"method": "bm25", "bm25": {"k1": 0.9}})
        record = run_experiment(
            CORPUS,
            load_dataset(QUERIES),
            chunking=ChunkingSettings(strategy=ChunkingStrategy.MARKDOWN, chunk_size=300,
                                      chunk_overlap=50),
            embedder=None,
            dataset_path=QUERIES,
            retrieval=retrieval,
        )  # fmt: skip
        assert record.retriever == "bm25:k1=0.9,b=0.75"
        assert record.retrieval == retrieval
        assert record.embedding is None
        assert record.schema_version == 3
        assert record.reranking is None

    def test_hybrid_records_both_parts(self) -> None:
        record = experiment(retrieval=RetrievalSettings(method=RetrievalMethod.HYBRID))
        assert record.retriever == (
            "rrf:k=60,depth=50[dense:hashing-blake2b-256, bm25:k1=1.2,b=0.75]"
        )
        assert record.embedding is not None
        assert record.retrieval.fusion is not None

    def test_dense_and_hybrid_need_an_embedder(self) -> None:
        for method in (RetrievalMethod.DENSE, RetrievalMethod.HYBRID):
            with pytest.raises(ValueError, match="needs an embedder"):
                run_experiment(
                    CORPUS,
                    load_dataset(QUERIES),
                    chunking=ChunkingSettings(),
                    embedder=None,
                    dataset_path=QUERIES,
                    retrieval=RetrievalSettings(method=method),
                )

    def test_schema_1_records_load_as_dense_runs(self) -> None:
        committed = [
            json.loads(line)
            for line in RESULTS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        old = [row for row in committed if row["schema_version"] == 1]
        assert old
        assert all("retrieval" not in row for row in old)
        for row in old:
            record = ExperimentRecord.model_validate(row)
            assert record.retrieval == RetrievalSettings()
            assert record.retriever.startswith("dense:")

    def test_schema_1_and_2_records_load_without_reranking(self) -> None:
        for results in (RESULTS, V2 / "results.jsonl"):
            rows = [
                json.loads(line)
                for line in results.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            old = [row for row in rows if row["schema_version"] < 3]
            assert {row["schema_version"] for row in old} >= {2}
            for row in old:
                assert "reranking" not in row
                record = ExperimentRecord.model_validate(row)
                assert record.reranking is None
                assert record.schema_version == row["schema_version"]
                assert not record.retriever.startswith("rerank:")

    def test_reranking_is_recorded_with_its_settings(self) -> None:
        retrieval = RetrievalSettings(method=RetrievalMethod.BM25)
        reranking = RerankingSettings(candidate_depth=15, identifier_weight=1.5)
        record = experiment(retrieval=retrieval, reranking=reranking)
        plain = experiment(retrieval=retrieval)
        assert record.schema_version == 3
        assert record.reranking == reranking
        assert record.retrieval == retrieval
        assert record.retriever == "rerank:lexical-coverage:idw=1.5,depth=15[bm25:k1=1.2,b=0.75]"
        assert record.label() == f"{record.retriever} recursive size=300 overlap=50"
        assert record.embedding is None
        assert record.comparable_with(plain)
        assert plain.reranking is None
        assert json.loads(record.model_dump_json())["reranking"] == {
            "provider": "lexical_coverage",
            "candidate_depth": 15,
            "identifier_weight": 1.5,
        }
        assert ExperimentRecord.model_validate_json(record.model_dump_json()) == record

    def test_reranking_only_reorders_the_first_stage_candidates(self) -> None:
        # With one candidate per requested result the reranker can reorder the ten BM25 hits but
        # not change which ten they are, so recall at the deepest cut-off is unchanged.
        retrieval = RetrievalSettings(method=RetrievalMethod.BM25)
        plain = experiment(retrieval=retrieval)
        reranked = experiment(retrieval=retrieval, reranking=RerankingSettings(candidate_depth=10))
        assert {q: m["recall@10"] for q, m in reranked.per_query.items()} == {
            q: m["recall@10"] for q, m in plain.per_query.items()
        }
        assert reranked.missed == plain.missed
        assert reranked.per_query != plain.per_query

    def test_records_round_trip_through_a_results_file(self, tmp_path: Path) -> None:
        results = tmp_path / "out" / "results.jsonl"
        first = experiment()
        second = experiment(
            retrieval=RetrievalSettings(method=RetrievalMethod.BM25), strategy="fixed"
        )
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

    def test_retriever_option_selects_and_records_the_method(self, tmp_path: Path) -> None:
        output = tmp_path / "results.jsonl"
        code, out, err = run_cli(
            "evaluate", str(CORPUS), str(QUERIES), "--retriever", "bm25", "--bm25-b", "0.5",
            "--output", str(output),
        )  # fmt: skip
        assert (code, err) == (EXIT_OK, "")
        assert out.startswith("bm25:k1=1.2,b=0.5 recursive size=1000 overlap=150\n")

        code, out, err = run_cli(
            "evaluate", str(CORPUS), str(QUERIES), "--retriever", "hybrid", "--rrf-k", "10",
            "--candidate-depth", "20", "--output", str(output),
        )  # fmt: skip
        assert (code, err) == (EXIT_OK, "")
        assert out.startswith("rrf:k=10,depth=20[dense:hashing-blake2b-256, bm25:k1=1.2,b=0.75]")

        bm25, hybrid = (json.loads(line) for line in output.read_text("utf-8").splitlines())
        assert bm25["retrieval"] == {
            "method": "bm25",
            "bm25": {"k1": 1.2, "b": 0.5},
            "fusion": None,
        }
        assert bm25["embedding"] is None
        assert hybrid["retrieval"]["fusion"] == {"rrf_k": 10, "candidate_depth": 20}
        assert hybrid["embedding"] == {"model_name": "hashing-blake2b-256", "dimensions": 256}

    def test_reranker_options_wrap_the_retriever_and_are_recorded(self, tmp_path: Path) -> None:
        output = tmp_path / "results.jsonl"
        code, out, err = run_cli(
            "evaluate", str(CORPUS), str(QUERIES), "--retriever", "bm25", "--reranker",
            "lexical_coverage", "--rerank-depth", "15", "--output", str(output),
        )  # fmt: skip
        assert (code, err) == (EXIT_OK, "")
        assert out.startswith(
            "rerank:lexical-coverage:idw=2,depth=15[bm25:k1=1.2,b=0.75] recursive size=1000 "
            "overlap=150\n"
        )
        [row] = (json.loads(line) for line in output.read_text("utf-8").splitlines())
        assert row["schema_version"] == 3
        assert row["reranking"] == {
            "provider": "lexical_coverage",
            "candidate_depth": 15,
            "identifier_weight": 2.0,
        }
        assert row["retrieval"]["method"] == "bm25"

    def test_reranker_defaults_come_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        code, out, _ = run_cli("evaluate", str(CORPUS), str(QUERIES), "--reranker",
                               "lexical_coverage")  # fmt: skip
        assert code == EXIT_OK
        assert out.startswith("rerank:lexical-coverage:idw=2,depth=20[dense:hashing-blake2b-256]")

        monkeypatch.setenv("RAG_RERANKING__CANDIDATE_DEPTH", "12")
        monkeypatch.setenv("RAG_RERANKING__IDENTIFIER_WEIGHT", "0.5")
        code, out, _ = run_cli("evaluate", str(CORPUS), str(QUERIES), "--reranker",
                               "lexical_coverage")  # fmt: skip
        assert code == EXIT_OK
        assert out.startswith("rerank:lexical-coverage:idw=0.5,depth=12[dense:")

    def test_without_the_reranker_option_nothing_is_reranked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("RAG_RERANKING__CANDIDATE_DEPTH", "12")
        output = tmp_path / "results.jsonl"
        code, out, _ = run_cli("evaluate", str(CORPUS), str(QUERIES), "--output", str(output))
        assert code == EXIT_OK
        assert out.startswith("dense:hashing-blake2b-256 ")
        assert load_records(output)[0].reranking is None

    def test_unknown_reranker_is_rejected_by_argparse(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            run_cli("evaluate", str(CORPUS), str(QUERIES), "--reranker", "cross_encoder")
        assert exit_info.value.code == EXIT_USAGE

    def test_dense_is_the_default_retriever(self, tmp_path: Path) -> None:
        output = tmp_path / "results.jsonl"
        code, _, _ = run_cli("evaluate", str(CORPUS), str(QUERIES), "--output", str(output))
        assert code == EXIT_OK
        record = load_records(output)[0]
        assert record.retrieval == RetrievalSettings()

    def test_unknown_retriever_is_rejected_by_argparse(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            run_cli("evaluate", str(CORPUS), str(QUERIES), "--retriever", "sparse")
        assert exit_info.value.code == EXIT_USAGE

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
            (["--bm25-k1", "1.5"], "bm25 parameters apply only"),
            (["--retriever", "bm25", "--rrf-k", "10"], "fusion parameters apply only"),
            (["--retriever", "bm25", "--bm25-b", "2"], "less than or equal to 1"),
            (["--rerank-depth", "10"], "--rerank-depth needs --reranker"),
            (["--reranker", "lexical_coverage", "--rerank-depth", "0"], "greater than 0"),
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

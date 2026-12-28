"""The ``demo`` command: fixed output on the committed benchmark, without a model server."""

import io
import json
import shutil
from pathlib import Path

import pytest

from rag_system.cli import EXIT_OK, EXIT_USAGE, main
from rag_system.evaluation import load_records

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = REPO / "benchmarks" / "driftwood" / "v2"


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["demo", *argv], out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_the_readme_shows_the_real_output() -> None:
    code, out, err = run("--benchmark", str(BENCHMARK))
    assert (code, err) == (EXIT_OK, "")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert f"```text\n{out}```" in readme


def test_the_means_are_the_recorded_ones() -> None:
    _, out, _ = run("--benchmark", str(BENCHMARK))
    rows = {
        (record.retrieval.method.value, record.reranking is not None): record.mean
        for record in load_records(BENCHMARK / "results.jsonl")
        if record.chunking.strategy.value == "markdown"
    }
    for label, key in {
        "dense (token hashing)": ("dense", False),
        "BM25 ": ("bm25", False),
        "hybrid (both, RRF)": ("hybrid", False),
        "BM25, reranked": ("bm25", True),
    }.items():
        [line] = [line for line in out.splitlines() if line.startswith(label)]
        assert line.split()[-2:] == [f"{rows[key][name]:.3f}" for name in ("recall@5", "mrr")]


def test_settings_from_the_environment_do_not_change_the_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, expected, _ = run("--benchmark", str(BENCHMARK))
    monkeypatch.setenv("RAG_CHUNKING__CHUNK_SIZE", "2000")
    monkeypatch.setenv("RAG_EMBEDDINGS__DIMENSIONS", "64")
    monkeypatch.setenv("RAG_GENERATION__TOP_K", "1")
    assert run("--benchmark", str(BENCHMARK)) == (EXIT_OK, expected, "")


def test_outside_the_repository_it_says_what_to_do() -> None:
    code, out, err = run()  # tests run in an empty folder
    assert (code, out) == (EXIT_USAGE, "")
    assert "pass --benchmark DIR" in err


def test_a_folder_without_the_question_or_the_corpus_is_refused(tmp_path: Path) -> None:
    other = {"id": "q", "query": "Why?", "passages": [{"text": "because"}]}
    (tmp_path / "queries.jsonl").write_text(json.dumps(other), encoding="utf-8")
    code, _, err = run("--benchmark", str(tmp_path))
    assert code == EXIT_USAGE
    assert "has no query 'id-e3001'" in err

    shutil.copy(BENCHMARK / "queries.jsonl", tmp_path / "queries.jsonl")
    code, out, err = run("--benchmark", str(tmp_path))
    assert (code, out) == (EXIT_USAGE, "")
    assert "corpus" in err

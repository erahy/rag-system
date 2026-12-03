import io
import subprocess
import sys
from pathlib import Path

import pytest

from rag_system.cli import EXIT_FAILURES, EXIT_OK, EXIT_USAGE, main


def run(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_ingest_fixtures_prints_counts(fixtures_dir: Path) -> None:
    code, out, _ = run("ingest", str(fixtures_dir), "--strategy", "markdown")

    assert code == EXIT_OK
    assert "strategy=markdown chunk_size=1000 chunk_overlap=150" in out
    assert "documents: 4" in out
    assert "failures: 0" in out
    assert "[application/pdf]" in out


def test_ingest_reports_failures_and_exit_code(tmp_path: Path) -> None:
    (tmp_path / "ok.txt").write_text("fine", encoding="utf-8")
    (tmp_path / "bad.xyz").write_text("nope", encoding="utf-8")

    code, out, _ = run("ingest", str(tmp_path))

    assert code == EXIT_FAILURES
    assert "documents: 1" in out
    assert "failures: 1" in out
    assert "FAILED" in out
    assert "UnsupportedFormatError" in out


def test_ingest_uses_environment_settings(
    fixtures_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_CHUNKING__STRATEGY", "fixed")
    monkeypatch.setenv("RAG_CHUNKING__CHUNK_SIZE", "64")
    monkeypatch.setenv("RAG_CHUNKING__CHUNK_OVERLAP", "8")

    code, out, _ = run("ingest", str(fixtures_dir / "plain.txt"), "--chunk-overlap", "0")

    assert code == EXIT_OK
    assert "strategy=fixed chunk_size=64 chunk_overlap=0" in out


def test_invalid_settings_are_a_usage_error(fixtures_dir: Path) -> None:
    code, _, err = run("ingest", str(fixtures_dir), "--chunk-size", "50", "--chunk-overlap", "50")
    assert code == EXIT_USAGE
    assert "chunk_overlap (50) must be smaller than chunk_size (50)" in err


def test_missing_path_is_a_usage_error(tmp_path: Path) -> None:
    code, _, err = run("ingest", str(tmp_path / "missing"))
    assert code == EXIT_USAGE
    assert "does not exist" in err


def test_unknown_strategy_is_rejected_by_argparse(fixtures_dir: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run("ingest", str(fixtures_dir), "--strategy", "semantic")
    assert exit_info.value.code == EXIT_USAGE


def test_module_entry_point(fixtures_dir: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "rag_system", "ingest", str(fixtures_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == EXIT_OK, completed.stderr
    assert "documents: 4" in completed.stdout

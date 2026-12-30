"""What the README, the changelog and .env.example promise, against the code."""

import json
import re
import shutil
import tomllib
from collections.abc import Iterator
from enum import Enum
from pathlib import Path

import pytest
from pydantic import BaseModel

import rag_system
from rag_system.config import Settings

REPO = Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (REPO / name).read_text(encoding="utf-8")


def variables(group: BaseModel, prefix: str = "RAG_") -> Iterator[tuple[str, object]]:
    """Every environment variable of a settings group, nested groups included, and its value."""
    for name in type(group).model_fields:
        value = getattr(group, name)
        if isinstance(value, BaseModel):
            yield from variables(value, f"{prefix}{name.upper()}__")
        else:
            yield f"{prefix}{name.upper()}", value


@pytest.fixture
def defaults(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    for name, _ in variables(Settings.model_construct()):
        monkeypatch.delenv(name, raising=False)
    return dict(variables(Settings(_env_file=None)))


def as_documented(value: object) -> str:
    if value is None:
        return "unset"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value.value if isinstance(value, Enum) else value) or "empty"


def test_the_readme_table_lists_every_setting_with_its_default(
    defaults: dict[str, object],
) -> None:
    rows = re.findall(r"^\| `(RAG_\w+)` \| `?([^|`]+?)`? \|", read("README.md"), re.MULTILINE)
    assert len(rows) == len(defaults)
    assert dict(rows) == {name: as_documented(value) for name, value in defaults.items()}


def test_the_env_example_names_every_setting_and_changes_none(
    defaults: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = re.findall(r"^(# )?(RAG_\w+)=(.*)$", read(".env.example"), re.MULTILINE)
    assert {name for _, name, _ in lines} == set(defaults)

    for commented, name, value in lines:
        if not commented:
            monkeypatch.setenv(name, value)
    assert dict(variables(Settings(_env_file=None))) == defaults


@pytest.fixture
def examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The README's Python examples, in a folder with the files they read."""
    for folder in ("benchmarks/driftwood/corpus", "tests/fixtures"):
        shutil.copytree(REPO / folder, tmp_path / folder)
    [dataset] = [
        block
        for block in re.findall(r"```json\n(.*?)```", read("README.md"), re.DOTALL)
        if "passages" in json.loads(block)
    ]
    (tmp_path / "eval.jsonl").write_text(dataset, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return re.findall(r"```python\n(.*?)```", read("README.md"), re.DOTALL)


def test_the_readme_examples_print_what_the_text_says(
    examples: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    answering, evaluating = examples

    exec(compile(answering, "README.md", "exec"), {"__name__": "readme"})
    assert capsys.readouterr().out.splitlines() == ["1 overview.md 0 979", "[7] False"]

    exec(compile(evaluating, "README.md", "exec"), {"__name__": "readme"})
    assert f"```text\n{capsys.readouterr().out}```" in read("README.md")


def headings(text: str) -> set[str]:
    """The ``#section`` names GitHub gives the headings of a page."""
    return {
        re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        for heading in re.findall(r"^#+ (.+)$", without_code(text), re.MULTILINE)
    }


def without_code(text: str) -> str:
    return re.sub(r"^```.*?^```$", "", text, flags=re.DOTALL | re.MULTILINE)


@pytest.mark.parametrize(
    "name", ["README.md", "CHANGELOG.md", "docs/architecture.md", "docs/modules.md"]
)
def test_links_to_files_and_sections_exist(name: str) -> None:
    targets = re.findall(r"\]\(([^)]+)\)", without_code(read(name)))
    assert targets
    for target in targets:
        if target.startswith("https://"):
            continue
        path, _, section = target.partition("#")
        page = (REPO / name).parent / path if path else REPO / name
        assert page.exists(), target
        if section:
            assert section in headings(page.read_text(encoding="utf-8")), target


def test_the_package_version_is_stated_once() -> None:
    project = tomllib.loads(read("pyproject.toml"))["project"]
    assert project["version"] == rag_system.__version__

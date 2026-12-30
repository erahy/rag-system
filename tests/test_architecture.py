"""docs/architecture.md against the code: its module table is the import graph of the package."""

import ast
import re
from graphlib import TopologicalSorter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "rag_system"
DOCUMENT = REPO / "docs" / "architecture.md"


def imported_modules() -> dict[str, set[str]]:
    """The top-level modules of ``rag_system`` that each one imports, itself left out."""
    graph: dict[str, set[str]] = {}
    for path in PACKAGE.rglob("*.py"):
        module = path.relative_to(PACKAGE).parts[0].removesuffix(".py")
        uses = graph.setdefault(module, set())
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"{path} uses a relative import, which this test skips"
                if node.module == "rag_system":
                    names = [f"rag_system.{alias.name}" for alias in node.names]
                elif node.module is not None:
                    names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            uses |= {
                parts[1]
                for parts in (name.split(".") for name in names)
                if len(parts) > 1 and parts[0] == "rag_system" and parts[1] != "__version__"
            } - {module}
    # The package itself and the `python -m` entry point are not modules of the design.
    return {name: uses for name, uses in graph.items() if name not in ("__init__", "__main__")}


def documented_modules() -> dict[str, set[str]]:
    text = DOCUMENT.read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(\w+)` \| [^|]+ \| ([^|]+) \|", text, re.MULTILINE)
    return {module: set(re.findall(r"`(\w+)`", uses)) for module, uses in rows}


def test_the_module_table_is_the_import_graph() -> None:
    assert documented_modules() == imported_modules()


def test_the_module_graph_has_no_cycle() -> None:
    TopologicalSorter(imported_modules()).prepare()


def test_the_pipeline_does_not_depend_on_its_evaluation() -> None:
    graph = imported_modules()
    reached = {"api"}
    while more := set().union(*(graph[module] for module in reached)) - reached:
        reached |= more
    assert "retrieval" in reached
    assert not reached & {"evaluation", "demo", "cli"}


def test_every_link_of_the_document_exists() -> None:
    links = re.findall(r"\]\(([^)#]+)\)", DOCUMENT.read_text(encoding="utf-8"))
    assert links
    assert [link for link in links if not (DOCUMENT.parent / link).exists()] == []

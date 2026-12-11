"""End-to-end generation over the Driftwood corpus with BM25 and a scripted (non-LLM) model."""

from pathlib import Path

import pytest

from rag_system.chunking import build_chunker
from rag_system.config import (
    ChunkingSettings,
    ChunkingStrategy,
    GenerationSettings,
    RetrievalMethod,
    RetrievalSettings,
)
from rag_system.evaluation.experiment import build_retriever
from rag_system.generation import (
    INSUFFICIENT_CONTEXT_ANSWER,
    SYSTEM_PROMPT,
    ScriptedChatModel,
    ScriptExhaustedError,
    generate_answer,
)
from rag_system.ingestion import ingest_directory
from rag_system.models import Document
from rag_system.retrieval import BM25Retriever

CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "driftwood" / "corpus"
QUESTION = "What happens to a job when its worker process dies mid-task?"
EVIDENCE = (
    "If a worker dies while holding a lease, the lease expires and the job becomes ready again"
)


@pytest.fixture(scope="module")
def driftwood() -> tuple[BM25Retriever, dict[str, Document]]:
    ingested = ingest_directory(CORPUS)
    assert not ingested.failures
    chunker = build_chunker(
        ChunkingSettings(strategy=ChunkingStrategy.MARKDOWN, chunk_size=300, chunk_overlap=50)
    )
    chunks = [chunk for document in ingested.documents for chunk in chunker.chunk(document)]
    retriever = build_retriever(RetrievalSettings(method=RetrievalMethod.BM25), None, chunks)
    assert isinstance(retriever, BM25Retriever)
    return retriever, {document.id: document for document in ingested.documents}


def test_answer_cites_exact_driftwood_spans(
    driftwood: tuple[BM25Retriever, dict[str, Document]],
) -> None:
    retriever, documents = driftwood
    model = ScriptedChatModel(
        [
            "The lease expires and the job becomes ready again [3]. Because delivery is at least "
            "once, the job may run twice [2][3]. Workers also poll [9]."
        ]
    )

    answer = generate_answer(
        QUESTION,
        retriever,
        model,
        documents,
        GenerationSettings(top_k=5),
        source_root=CORPUS,
    )

    assert answer.model == "scripted-test-double"
    assert answer.retriever == retriever.name
    assert answer.model_called
    assert [p.rank for p in answer.context] == [1, 2, 3, 4, 5]
    assert answer.dropped == []
    assert EVIDENCE in answer.context[2].chunk.text
    assert [c.number for c in answer.citations] == [3, 2]
    assert answer.invalid_markers == [9]
    assert not answer.uncited
    assert not answer.declined

    evidence_citation = answer.citations[0]
    assert evidence_citation.label == "overview.md"
    assert evidence_citation.source == (CORPUS / "overview.md").resolve().as_posix()
    for citation in answer.citations:
        document = documents[citation.document_id]
        passage = answer.context[citation.number - 1]
        assert citation.chunk_id == passage.chunk.id
        assert document.text[citation.start : citation.end] == passage.chunk.text
    assert (
        EVIDENCE
        in documents[evidence_citation.document_id].text[
            evidence_citation.start : evidence_citation.end
        ]
    )

    (messages,) = model.calls
    assert messages[0].content == SYSTEM_PROMPT
    user = messages[1].content
    assert "[3] source: overview.md | title: Driftwood overview" in user
    assert str(CORPUS.resolve().as_posix()) not in user
    assert user.endswith(f"Question: {QUESTION}")


def test_budget_drops_low_ranked_passages(
    driftwood: tuple[BM25Retriever, dict[str, Document]],
) -> None:
    retriever, documents = driftwood
    settings = GenerationSettings(top_k=5, context_char_budget=700)

    answer = generate_answer(
        QUESTION, retriever, ScriptedChatModel(["Ready again [2]."]), documents, settings
    )

    used = sum(len(p.chunk.text) for p in answer.context)
    assert 1 <= len(answer.context) < 5
    assert used <= 700
    assert [p.rank for p in answer.context + answer.dropped] == [1, 2, 3, 4, 5]


def test_uncited_answer_is_flagged(driftwood: tuple[BM25Retriever, dict[str, Document]]) -> None:
    retriever, documents = driftwood
    answer = generate_answer(
        QUESTION,
        retriever,
        ScriptedChatModel(["The job becomes ready again."]),
        documents,
        GenerationSettings(),
    )
    assert answer.citations == []
    assert answer.uncited
    assert not answer.declined


def test_declined_answer_is_not_flagged_as_uncited(
    driftwood: tuple[BM25Retriever, dict[str, Document]],
) -> None:
    retriever, documents = driftwood
    answer = generate_answer(
        "Which GPU does Driftwood need?",
        retriever,
        ScriptedChatModel([INSUFFICIENT_CONTEXT_ANSWER]),
        documents,
        GenerationSettings(),
    )
    assert answer.declined
    assert not answer.uncited
    assert answer.model_called


def test_model_is_not_called_without_context(
    driftwood: tuple[BM25Retriever, dict[str, Document]],
) -> None:
    retriever, documents = driftwood
    model = ScriptedChatModel(["unused"])

    no_hits = generate_answer("zzzqqq", retriever, model, documents, GenerationSettings())
    too_small = generate_answer(
        QUESTION, retriever, model, documents, GenerationSettings(context_char_budget=10)
    )

    assert model.calls == []
    for answer in (no_hits, too_small):
        assert answer.text == INSUFFICIENT_CONTEXT_ANSWER
        assert answer.declined
        assert not answer.model_called
        assert answer.context == []
    assert no_hits.dropped == []
    assert len(too_small.dropped) == 5


def test_blank_question_is_rejected(
    driftwood: tuple[BM25Retriever, dict[str, Document]],
) -> None:
    retriever, documents = driftwood
    with pytest.raises(ValueError, match="question"):
        generate_answer("  ", retriever, ScriptedChatModel([]), documents, GenerationSettings())


def test_scripted_model_replays_in_order_then_fails() -> None:
    model = ScriptedChatModel(["first ", "second"], model_name="demo")
    assert model.model_name == "demo"
    assert model.complete([]) == "first"
    assert model.complete([]) == "second"
    with pytest.raises(ScriptExhaustedError, match="2 replies"):
        model.complete([])


def test_scripted_model_rejects_empty_replies() -> None:
    with pytest.raises(ValueError, match="empty"):
        ScriptedChatModel(["ok", " "])

"""A demonstration of the whole pipeline that needs no model server.

``python -m rag_system demo`` takes one judged question of the Driftwood v2 benchmark and shows
where each retrieval method ranks its evidence, next to each method's means over the whole
benchmark, because one question proves nothing. It then sends the best-ranked passages through
answer generation twice, with replies written in advance: one that cites its evidence and one that
cites the wrong passage and a passage that does not exist. Citation parsing and scoring are the
real ones; no language model is involved, so the answers say nothing about answer quality.

Settings are fixed here and ``RAG_*`` variables are ignored, so the output is the same everywhere.
"""

import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO

from rag_system.config import (
    ChunkingSettings,
    ChunkingStrategy,
    EmbeddingSettings,
    GenerationSettings,
    RerankerProvider,
    RerankingSettings,
    RetrievalMethod,
    RetrievalSettings,
)
from rag_system.corpus_index import CorpusIndex, build_corpus_index
from rag_system.embeddings import build_embedder
from rag_system.evaluation import DatasetError, EvalQuery, evaluate_retrieval, load_dataset
from rag_system.evaluation.answers import score_answer
from rag_system.generation import Answer, ScriptedChatModel, generate_answer

DEFAULT_BENCHMARK: Final = Path("benchmarks/driftwood/v2")
QUERY_ID: Final = "id-e3001"
DEPTH: Final = 10

CHUNKING: Final = ChunkingSettings(
    strategy=ChunkingStrategy.MARKDOWN, chunk_size=300, chunk_overlap=50
)
RERANKING: Final = RerankingSettings(provider=RerankerProvider.LEXICAL_COVERAGE)
METHODS: Final[tuple[tuple[str, RetrievalMethod, RerankingSettings | None], ...]] = (
    ("dense (token hashing)", RetrievalMethod.DENSE, None),
    ("BM25", RetrievalMethod.BM25, None),
    ("hybrid (both, RRF)", RetrievalMethod.HYBRID, None),
    ("BM25, reranked", RetrievalMethod.BM25, RERANKING),
)
"""The last one retrieves the passages for the answers."""

CITED_REPLY: Final = (
    "The job names a task that no imported module has registered, which happens when a task is "
    "renamed while old jobs are still queued [1]. List the former name in the `aliases` argument "
    "of the task decorator until the queue has drained [1]."
)
MISCITED_REPLY: Final = (
    "Raise driftwood.PermanentError so that the job is not retried [3]. "
    "Then restart the worker [9]."
)


@dataclass(frozen=True)
class MethodResult:
    label: str
    evidence_rank: int | None
    """Rank of the first retrieved chunk that holds judged evidence; None below ``DEPTH``."""
    recall_at_5: float
    mrr: float


def run_demo(benchmark: Path, out: TextIO) -> None:
    """Print the demonstration for the ``corpus/`` and ``queries.jsonl`` in ``benchmark``.

    Raises:
        DatasetError: the dataset cannot be read or lacks the demo's question.
        NotADirectoryError, EmptyCorpusError: there is no usable corpus.
    """
    dataset = load_dataset(benchmark / "queries.jsonl")
    query = next((item for item in dataset if item.id == QUERY_ID), None)
    if query is None:
        raise DatasetError(f"{benchmark / 'queries.jsonl'} has no query {QUERY_ID!r}")
    indexes = [_build(benchmark / "corpus", method, rerank) for _, method, rerank in METHODS]
    results = [
        _measure(label, index, dataset, query)
        for (label, _, _), index in zip(METHODS, indexes, strict=True)
    ]
    index = indexes[-1]

    def show(text: str = "") -> None:
        print(text, file=out)

    show("Demo without a model server: the embedder hashes words, the reranker matches terms, and")
    show("both answers were written in advance. None of them is a trained model.")
    show()
    show(
        f"Corpus: {len(index.documents)} documents, {index.chunk_count} chunks. "
        f"Benchmark: {len(dataset)} judged queries."
    )
    show(f"Question: {query.query}")
    show()
    show(f"{'':<24}{'this question':>18}{'all queries':>22}")
    show(f"{'retrieval':<24}{'evidence rank':>18}{'Recall@5':>14}{'MRR':>8}")
    for result in results:
        rank = f"not in top {DEPTH}" if result.evidence_rank is None else str(result.evidence_rank)
        show(f"{result.label:<24}{rank:>18}{result.recall_at_5:>14.3f}{result.mrr:>8.3f}")
    show()
    answers = [
        ("Prepared answer that cites its evidence", CITED_REPLY),
        ("Prepared answer with wrong citations", MISCITED_REPLY),
    ]
    for number, (title, reply) in enumerate(answers):
        answer = generate_answer(
            query.query,
            index.retriever,
            ScriptedChatModel([reply]),
            index.documents,
            GenerationSettings(),
            source_root=index.root,
        )
        if number == 0:
            _show_context(answer, METHODS[-1][0], out)
        show()
        show(title)
        _show_answer(query, answer, out)


def _build(
    corpus: Path, method: RetrievalMethod, reranking: RerankingSettings | None
) -> CorpusIndex:
    return build_corpus_index(
        corpus,
        chunking=CHUNKING,
        retrieval=RetrievalSettings(method=method),
        embedder=build_embedder(EmbeddingSettings()),
        reranking=reranking,
    )


def _measure(
    label: str, index: CorpusIndex, dataset: Sequence[EvalQuery], query: EvalQuery
) -> MethodResult:
    mean = evaluate_retrieval(index.retriever, dataset, k_values=(5, DEPTH)).mean
    hits = index.retriever.retrieve(query.query, DEPTH)
    rank = next((n for n, hit in enumerate(hits, start=1) if query.targets_in(hit.chunk)), None)
    return MethodResult(label, rank, recall_at_5=mean["recall@5"], mrr=mean["mrr"])


def _show_context(answer: Answer, label: str, out: TextIO) -> None:
    print(f"Passages sent with the question ({label}):", file=out)
    for passage in answer.context:
        first_line = passage.chunk.text.strip().splitlines()[0]
        text = first_line if len(first_line) <= 60 else first_line[:57].rstrip() + "..."
        print(f"  [{passage.rank}] {passage.label:<20} {text}", file=out)


def _show_answer(query: EvalQuery, answer: Answer, out: TextIO) -> None:
    scores = score_answer(query, answer)
    print(textwrap.fill(answer.text, 90, initial_indent="  ", subsequent_indent="  "), file=out)
    for citation in answer.citations:
        print(
            f"  [{citation.number}] is {citation.label}, characters "
            f"{citation.start}-{citation.end}",
            file=out,
        )
    for marker in answer.invalid_markers:
        print(f"  [{marker}] names no passage", file=out)
    print(
        f"  citation precision {_score(scores.citation_precision)}, "
        f"evidence coverage {_score(scores.evidence_coverage)}, "
        f"invalid markers {_score(scores.invalid_marker_share)}",
        file=out,
    )


def _score(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.2f}"

"""The lexical baseline reranker and retrieve-then-rerank composition."""

import pytest

from rag_system.config import RerankingSettings, RetrievalMethod, RetrievalSettings
from rag_system.evaluation import EvalQuery, evaluate_retrieval
from rag_system.evaluation.experiment import build_retriever
from rag_system.models import Chunk, Document
from rag_system.reranking import (
    LexicalCoverageReranker,
    RerankedHit,
    RerankingRetriever,
    build_reranker,
    query_identifiers,
)
from rag_system.retrieval import BM25Retriever
from rag_system.storage import MetadataFilter, SearchHit


def chunks_of(*texts: str, **metadata: str) -> list[Chunk]:
    document = Document.create(source="doc.txt", media_type="text/plain", text="\n".join(texts))
    chunks: list[Chunk] = []
    start = 0
    for index, text in enumerate(texts):
        chunks.append(
            Chunk.from_span(
                document, index=index, start=start, end=start + len(text), metadata=metadata
            )
        )
        start += len(text) + 1
    return chunks


def candidates(*texts: str) -> list[SearchHit]:
    """First-stage hits in the given order, with scores 10, 9, 8, ..."""
    return [SearchHit(chunk, 10.0 - rank) for rank, chunk in enumerate(chunks_of(*texts))]


def ranked(hits: list[RerankedHit]) -> list[tuple[str, float]]:
    return [(hit.chunk.text, hit.score) for hit in hits]


class RecordingRetriever:
    """Returns fixed hits, truncated to ``k``, and records how it was called."""

    name = "fixed"

    def __init__(self, hits: list[SearchHit]) -> None:
        self._hits = hits
        self.calls: list[tuple[str, int, MetadataFilter | None]] = []

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        self.calls.append((query, k, where))
        return self._hits[:k]


class TestQueryIdentifiers:
    def test_finds_codes_keys_flags_file_names_and_versions(self) -> None:
        query = "Does `--max-jobs` or wal_autocheckpoint in driftwood.toml (v3.0.0) fix E1042."
        assert query_identifiers(query) == [
            "--max-jobs", "wal_autocheckpoint", "driftwood.toml", "v3.0.0", "e1042",
        ]  # fmt: skip

    def test_plain_words_hyphenated_words_and_bare_punctuation_are_not_identifiers(self) -> None:
        assert query_identifiers("What happens mid-task, e.g. when a worker dies -- or not?") == [
            "e.g"
        ]
        assert query_identifiers("a - b __ ...") == []

    def test_repeats_count_once_whatever_their_case(self) -> None:
        assert query_identifiers("E1042 e1042 'E1042'?") == ["e1042"]


class TestLexicalCoverageReranker:
    # Terms: what, does, e1042, mean (4). Identifiers: e1042 (1). Total weight 4 + 2 * 1 = 6.
    query = "What does E1042 mean?"
    hits = candidates(
        "what does it mean",  # 3 terms -> 3 / 6
        "E1042 means the lease expired",  # 1 term + identifier -> (1 + 2) / 6
        "What does E1042 mean? The lease expired.",  # 4 terms + identifier -> 6 / 6
        "E10420 is another code",  # nothing: e10420 is a different token
    )

    def test_scores_match_the_formula_and_ties_keep_the_first_stage_order(self) -> None:
        assert ranked(LexicalCoverageReranker().rerank(self.query, self.hits, 10)) == [
            ("What does E1042 mean? The lease expired.", 1.0),
            ("what does it mean", 0.5),
            ("E1042 means the lease expired", 0.5),
            ("E10420 is another code", 0.0),
        ]

    def test_identifier_weight_changes_the_balance(self) -> None:
        # Weight 0: plain term coverage over 4 terms.
        assert ranked(
            LexicalCoverageReranker(identifier_weight=0).rerank(self.query, self.hits, 10)
        ) == [
            ("What does E1042 mean? The lease expired.", 1.0),
            ("what does it mean", 0.75),
            ("E1042 means the lease expired", 0.25),
            ("E10420 is another code", 0.0),
        ]
        # Weight 6: total 10; the identifier chunk (1 + 6) / 10 passes the three-term chunk 3 / 10.
        heavy = LexicalCoverageReranker(identifier_weight=6).rerank(self.query, self.hits, 3)
        assert ranked(heavy) == [
            ("What does E1042 mean? The lease expired.", 1.0),
            ("E1042 means the lease expired", 0.7),
            ("what does it mean", 0.3),
        ]

    def test_first_stage_rank_and_score_are_kept(self) -> None:
        best, second, *_ = LexicalCoverageReranker().rerank(self.query, self.hits, 10)
        assert (best.retrieval_rank, best.retrieval_score) == (3, 8.0)
        assert (second.retrieval_rank, second.retrieval_score) == (1, 10.0)
        assert best.chunk is self.hits[2].chunk

    def test_top_k_cuts_after_sorting(self) -> None:
        top = LexicalCoverageReranker().rerank(self.query, self.hits, 2)
        assert [hit.retrieval_rank for hit in top] == [3, 1]

    def test_no_candidates_give_no_hits(self) -> None:
        assert LexicalCoverageReranker().rerank(self.query, [], 5) == []

    def test_an_identifier_must_occur_exactly_and_not_inside_a_longer_word(self) -> None:
        # Terms: 3, 0 (2). Identifiers: 3.0.0 (1). Total 4.
        hits = candidates("3.0.0b1 is a beta", "version 3.0.0 is out", "x3.0.0 and 3 0")
        assert ranked(LexicalCoverageReranker().rerank("3.0.0", hits, 10)) == [
            ("version 3.0.0 is out", 1.0),
            ("3.0.0b1 is a beta", 0.5),
            ("x3.0.0 and 3 0", 0.5),
        ]

    def test_a_flag_spelled_apart_gets_term_credit_only(self) -> None:
        # Terms: max, jobs (2). Identifiers: --max-jobs (1). Total 4.
        hits = candidates("the max number of jobs", "pass --max-jobs 8", "jobs only")
        assert ranked(LexicalCoverageReranker().rerank("--max-jobs", hits, 10)) == [
            ("pass --max-jobs 8", 1.0),
            ("the max number of jobs", 0.5),
            ("jobs only", 0.25),
        ]

    def test_matching_ignores_case_and_compatibility_forms(self) -> None:
        fullwidth_e1042 = "".join(chr(0xFEE0 + ord(char)) for char in "E1042")
        hits = candidates("unrelated", f"code {fullwidth_e1042} here")
        assert ranked(LexicalCoverageReranker().rerank("e1042", hits, 1)) == [
            (f"code {fullwidth_e1042} here", 1.0)
        ]

    def test_repeated_query_terms_count_once(self) -> None:
        hits = candidates("lease", "lease worker")
        assert ranked(LexicalCoverageReranker().rerank("lease lease worker", hits, 10)) == [
            ("lease worker", 1.0),
            ("lease", 0.5),
        ]

    def test_a_query_without_terms_scores_zero_and_keeps_the_order(self) -> None:
        hits = candidates("first", "second", "third")
        assert ranked(LexicalCoverageReranker().rerank("?!", hits, 2)) == [
            ("first", 0.0),
            ("second", 0.0),
        ]

    def test_same_input_gives_the_same_output(self) -> None:
        reranker = LexicalCoverageReranker()
        assert reranker.rerank(self.query, self.hits, 4) == reranker.rerank(
            self.query, self.hits, 4
        )

    @pytest.mark.parametrize("query", ["", "   "])
    def test_empty_query_is_rejected(self, query: str) -> None:
        with pytest.raises(ValueError, match="query must not be empty"):
            LexicalCoverageReranker().rerank(query, self.hits, 3)

    @pytest.mark.parametrize("top_k", [0, -1])
    def test_top_k_must_be_positive(self, top_k: int) -> None:
        with pytest.raises(ValueError, match="top_k must be positive"):
            LexicalCoverageReranker().rerank(self.query, self.hits, top_k)

    @pytest.mark.parametrize("weight", [-0.5, float("inf"), float("nan")])
    def test_identifier_weight_must_be_finite_and_not_negative(self, weight: float) -> None:
        with pytest.raises(ValueError, match="identifier_weight"):
            LexicalCoverageReranker(identifier_weight=weight)

    def test_name_says_it_is_lexical_and_carries_the_weight(self) -> None:
        assert LexicalCoverageReranker().name == "lexical-coverage:idw=2"
        assert LexicalCoverageReranker(identifier_weight=0.5).name == "lexical-coverage:idw=0.5"


class TestBuildReranker:
    def test_builds_the_lexical_baseline_with_the_configured_weight(self) -> None:
        reranker = build_reranker(RerankingSettings(identifier_weight=3))
        assert isinstance(reranker, LexicalCoverageReranker)
        assert reranker.name == "lexical-coverage:idw=3"


class TestRerankingRetriever:
    query = "What does E1042 mean?"
    hits = TestLexicalCoverageReranker.hits

    def test_reranks_the_candidates_and_returns_search_hits(self) -> None:
        inner = RecordingRetriever(self.hits)
        retriever = RerankingRetriever(inner, LexicalCoverageReranker(), candidate_depth=4)
        hits = retriever.retrieve(self.query, 2)
        assert all(type(hit) is SearchHit for hit in hits)
        assert [(hit.chunk.text, hit.score) for hit in hits] == [
            ("What does E1042 mean? The lease expired.", 1.0),
            ("what does it mean", 0.5),
        ]
        assert inner.calls == [(self.query, 4, None)]

    def test_retrieve_reranked_keeps_the_first_stage_rank_and_score(self) -> None:
        retriever = RerankingRetriever(RecordingRetriever(self.hits), LexicalCoverageReranker())
        details = retriever.retrieve_reranked(self.query, 3)
        assert [(hit.retrieval_rank, hit.retrieval_score) for hit in details] == [
            (3, 8.0),
            (1, 10.0),
            (2, 9.0),
        ]
        assert [(hit.chunk, hit.score) for hit in details] == retriever.retrieve(self.query, 3)

    def test_a_chunk_below_the_candidate_depth_cannot_be_returned(self) -> None:
        # The full-coverage chunk is third; with two candidates the reranker never sees it.
        retriever = RerankingRetriever(
            RecordingRetriever(self.hits), LexicalCoverageReranker(), candidate_depth=2
        )
        assert [hit.chunk.text for hit in retriever.retrieve(self.query, 2)] == [
            "what does it mean",
            "E1042 means the lease expired",
        ]

    def test_asks_for_at_least_k_candidates(self) -> None:
        inner = RecordingRetriever(self.hits)
        retriever = RerankingRetriever(inner, LexicalCoverageReranker(), candidate_depth=1)
        assert len(retriever.retrieve(self.query, 3)) == 3
        assert inner.calls == [(self.query, 3, None)]

    def test_the_filter_is_passed_to_the_first_stage(self) -> None:
        inner = RecordingRetriever(self.hits)
        where = {"lang": "en"}
        RerankingRetriever(inner, LexicalCoverageReranker()).retrieve(self.query, 1, where)
        assert inner.calls == [(self.query, 20, where)]

    def test_filters_and_missing_terms_behave_as_in_the_first_stage(self) -> None:
        english = chunks_of("E1042 means the lease expired", "what does it mean", lang="en")
        german = chunks_of("What does E1042 mean? Lease abgelaufen.", lang="de")
        bm25 = BM25Retriever()
        bm25.index([*english, *german])
        retriever = RerankingRetriever(bm25, LexicalCoverageReranker())
        assert retriever.retrieve(self.query, 5)[0].chunk == german[0]
        filtered = retriever.retrieve(self.query, 5, {"lang": "en"})
        # Both score 0.5, so they stay in BM25's order (three matching terms beat one).
        assert [(hit.chunk.text, hit.score) for hit in filtered] == [
            ("what does it mean", 0.5),
            ("E1042 means the lease expired", 0.5),
        ]
        assert filtered == [
            SearchHit(hit.chunk, 0.5) for hit in bm25.retrieve(self.query, 5, {"lang": "en"})
        ]
        assert retriever.retrieve("zebra", 5) == []

    def test_name_shows_the_reranker_the_depth_and_the_first_stage(self) -> None:
        retriever = RerankingRetriever(
            BM25Retriever(), LexicalCoverageReranker(), candidate_depth=30
        )
        assert retriever.name == "rerank:lexical-coverage:idw=2,depth=30[bm25:k1=1.2,b=0.75]"

    def test_invalid_arguments_are_rejected(self) -> None:
        inner = RecordingRetriever(self.hits)
        with pytest.raises(ValueError, match="candidate_depth must be positive"):
            RerankingRetriever(inner, LexicalCoverageReranker(), candidate_depth=0)
        retriever = RerankingRetriever(inner, LexicalCoverageReranker())
        with pytest.raises(ValueError, match="query must not be empty"):
            retriever.retrieve(" ", 3)
        with pytest.raises(ValueError, match="k must be positive"):
            retriever.retrieve(self.query, 0)
        assert inner.calls == []

    def test_evaluation_runs_on_it_like_on_any_retriever(self) -> None:
        dataset = [
            EvalQuery.model_validate(
                {"id": "q", "query": self.query, "passages": [{"text": "The lease expired."}]}
            )
        ]
        inner = RecordingRetriever(self.hits)
        plain = evaluate_retrieval(inner, dataset, k_values=(1, 3))
        reranked = evaluate_retrieval(
            RerankingRetriever(inner, LexicalCoverageReranker()), dataset, k_values=(1, 3)
        )
        # The evidence chunk is third in the first stage and first after reranking.
        assert (plain.mean["recall@1"], plain.mean["mrr"]) == (0.0, pytest.approx(1 / 3))
        assert (reranked.mean["recall@1"], reranked.mean["mrr"]) == (1.0, 1.0)
        assert reranked.retriever == "rerank:lexical-coverage:idw=2,depth=20[fixed]"


class TestBuildRetrieverWithReranking:
    chunks = chunks_of("E1042 means the lease expired", "what does it mean", "unrelated text")

    def test_wraps_the_configured_retriever(self) -> None:
        retrieval = RetrievalSettings(method=RetrievalMethod.BM25)
        reranking = RerankingSettings(candidate_depth=7, identifier_weight=1.5)
        retriever = build_retriever(retrieval, None, self.chunks, reranking)
        assert isinstance(retriever, RerankingRetriever)
        assert retriever.name == "rerank:lexical-coverage:idw=1.5,depth=7[bm25:k1=1.2,b=0.75]"

    def test_without_reranking_settings_the_retriever_is_unchanged(self) -> None:
        retriever = build_retriever(
            RetrievalSettings(method=RetrievalMethod.BM25), None, self.chunks
        )
        assert isinstance(retriever, BM25Retriever)

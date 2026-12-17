"""BM25 keyword retrieval and reciprocal-rank-fusion hybrid retrieval."""

import math

import pytest

from rag_system.embeddings import HashingEmbedder
from rag_system.models import Chunk, Document
from rag_system.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from rag_system.retrieval.keyword import tokenize
from rag_system.storage import InMemoryVectorStore, MetadataFilter, SearchHit, matches


def chunks_of(*texts: str, source: str = "doc.txt", **metadata: str) -> list[Chunk]:
    document = Document.create(source=source, media_type="text/plain", text="\n".join(texts))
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


def bm25(*chunks: Chunk, k1: float = 1.2, b: float = 0.75) -> BM25Retriever:
    retriever = BM25Retriever(k1=k1, b=b)
    retriever.index(chunks)
    return retriever


def scores(retriever: BM25Retriever, query: str, k: int = 10) -> dict[str, float]:
    return {hit.chunk.text: hit.score for hit in retriever.retrieve(query, k)}


class TestTokenize:
    def test_casefolds_and_splits_on_everything_but_letters_and_digits(self) -> None:
        assert tokenize("Set MAX_RETRIES=5; see E1042 (v2.1)") == [
            "set", "max", "retries", "5", "see", "e1042", "v2", "1",
        ]  # fmt: skip

    def test_no_stemming_and_unicode_letters_are_kept(self) -> None:
        fullwidth_abc = chr(0xFF21) + chr(0xFF22) + chr(0xFF23)
        assert tokenize("finds find Straße " + fullwidth_abc) == ["finds", "find", "strasse", "abc"]

    def test_punctuation_only_has_no_terms(self) -> None:
        assert tokenize(" -- ?! __ ") == []


class TestBM25Scoring:
    corpus = chunks_of("apple banana apple", "banana cherry", "cherry date elderberry fig")

    def test_single_term_score_matches_the_formula(self) -> None:
        # N = 3 chunks, avgdl = (3 + 2 + 4) / 3 = 3. "apple": df = 1, tf = 2 in a 3-token chunk.
        idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
        expected = idf * 2 * (1.2 + 1) / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / 3))
        assert expected == pytest.approx(math.log(8 / 3) * 1.375)
        assert scores(bm25(*self.corpus), "apple") == {
            "apple banana apple": pytest.approx(expected)
        }

    def test_multi_term_scores_sum_per_term_and_rank_best_first(self) -> None:
        idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))  # banana and cherry: df = 2 each

        def weight(length: int) -> float:
            return (1.2 + 1) / (1 + 1.2 * (1 - 0.75 + 0.75 * length / 3))

        hits = bm25(*self.corpus).retrieve("Banana, CHERRY?", 10)
        assert [hit.chunk.text for hit in hits] == [
            "banana cherry",
            "apple banana apple",
            "cherry date elderberry fig",
        ]
        assert [hit.score for hit in hits] == pytest.approx(
            [2 * idf * weight(2), idf * weight(3), idf * weight(4)]
        )

    def test_rarer_terms_weigh_more(self) -> None:
        retriever = bm25(*chunks_of("common rare", "common other", "common more"))
        common = math.log(1 + 0.5 / 3.5)
        rare = math.log(1 + 2.5 / 1.5)
        assert rare > common > 0
        [hit] = retriever.retrieve("rare", 5)
        assert hit.score > scores(retriever, "common")["common rare"]

    def test_shorter_chunks_score_higher_unless_b_is_zero(self) -> None:
        corpus = chunks_of("needle hay", "needle hay hay hay hay hay")
        normalized = scores(bm25(*corpus), "needle")
        assert normalized["needle hay"] > normalized["needle hay hay hay hay hay"]

        flat = scores(bm25(*corpus, b=0), "needle")
        assert flat["needle hay"] == flat["needle hay hay hay hay hay"]

    def test_term_counts_saturate_and_k1_zero_ignores_them(self) -> None:
        corpus = chunks_of("echo echo echo echo x", "echo x y z w")
        counted = scores(bm25(*corpus, b=0), "echo")
        ratio = counted["echo echo echo echo x"] / counted["echo x y z w"]
        assert ratio == pytest.approx(4 * 2.2 / (4 + 1.2) / (2.2 / (1 + 1.2)))
        assert 1 < ratio < 4

        binary = scores(bm25(*corpus, k1=0, b=0), "echo")
        assert binary["echo echo echo echo x"] == binary["echo x y z w"]

    def test_repeated_query_terms_count_once(self) -> None:
        retriever = bm25(*self.corpus)
        assert scores(retriever, "apple apple apple") == scores(retriever, "apple")


class TestBM25Retrieval:
    def test_chunks_without_a_query_term_are_not_returned(self) -> None:
        retriever = bm25(*chunks_of("alpha beta", "gamma delta", "beta epsilon"))
        hits = retriever.retrieve("beta", 10)
        assert sorted(hit.chunk.text for hit in hits) == ["alpha beta", "beta epsilon"]
        assert all(hit.score > 0 for hit in hits)
        assert retriever.retrieve("omega", 10) == []

    def test_k_limits_the_results(self) -> None:
        retriever = bm25(*chunks_of("term a", "term b", "term c"))
        assert len(retriever.retrieve("term", 2)) == 2

    def test_ties_are_ordered_by_text_whatever_the_index_order_or_source_path(self) -> None:
        for prefix in ("/home/runner/work", "C:/Users/someone"):
            chunks = [
                *chunks_of("words bravo", source=f"{prefix}/b.md"),
                *chunks_of("words alpha", source=f"{prefix}/a.md"),
                *chunks_of("words charlie", source=f"{prefix}/c.md"),
            ]
            for order in (chunks, chunks[::-1]):
                hits = bm25(*order).retrieve("words", 3)
                assert [hit.chunk.text for hit in hits] == [
                    "words alpha",
                    "words bravo",
                    "words charlie",
                ]
                assert len({hit.score for hit in hits}) == 1

    def test_identical_chunks_fall_back_to_chunk_id_whatever_the_index_order(self) -> None:
        chunks = [
            chunk
            for source in ("c.md", "a.md", "b.md")
            for chunk in chunks_of("same words here", source=source)
        ]
        expected = sorted(chunk.id for chunk in chunks)
        for order in (chunks, chunks[::-1]):
            hits = bm25(*order).retrieve("words", 3)
            assert [hit.chunk.id for hit in hits] == expected
            assert len({hit.score for hit in hits}) == 1

    def test_metadata_and_document_filters(self) -> None:
        manual = chunks_of("install guide", source="a.md", kind="manual")
        notes = chunks_of("install notes", source="b.md", kind="notes")
        retriever = bm25(*manual, *notes)

        assert [h.chunk for h in retriever.retrieve("install", 5, {"kind": "notes"})] == notes
        by_doc = retriever.retrieve("install", 5, {"document_id": manual[0].document_id})
        assert [h.chunk for h in by_doc] == manual
        assert retriever.retrieve("install", 5, {"missing_key": "x"}) == []

    def test_filters_do_not_change_collection_statistics(self) -> None:
        kept = chunks_of("rare word", source="a.md", kind="kept")
        dropped = chunks_of("other text", "more text", source="b.md", kind="dropped")
        retriever = bm25(*kept, *dropped)
        [unfiltered] = retriever.retrieve("rare", 5)
        [filtered] = retriever.retrieve("rare", 5, {"kind": "kept"})
        assert filtered.score == unfiltered.score
        assert filtered.score != scores(bm25(*kept), "rare")["rare word"]

    def test_reindexing_a_chunk_replaces_it(self) -> None:
        chunks = chunks_of("apple pie", "banana split")
        retriever = bm25(*chunks)
        before = scores(retriever, "apple banana")
        assert retriever.index(chunks) == 2
        assert len(retriever) == 2
        assert scores(retriever, "apple banana") == before

    def test_empty_queries_and_bad_arguments(self) -> None:
        retriever = bm25(*chunks_of("text"))
        with pytest.raises(ValueError, match="query must not be empty"):
            retriever.retrieve("  ", 3)
        with pytest.raises(ValueError, match="k must be positive"):
            retriever.retrieve("text", 0)
        assert retriever.retrieve("?!", 3) == []
        assert BM25Retriever().retrieve("text", 3) == []
        with pytest.raises(ValueError, match="k1"):
            BM25Retriever(k1=-0.1)
        with pytest.raises(ValueError, match="k1"):
            BM25Retriever(k1=math.inf)
        with pytest.raises(ValueError, match="b must be between 0 and 1"):
            BM25Retriever(b=1.5)

    def test_name_shows_parameters(self) -> None:
        assert BM25Retriever().name == "bm25:k1=1.2,b=0.75"
        assert BM25Retriever(k1=2, b=0).name == "bm25:k1=2,b=0"


class Ranked:
    """Returns a fixed ranking (filtered) and records each call."""

    def __init__(self, name: str, ranking: list[Chunk]) -> None:
        self._name = name
        self._ranking = ranking
        self.calls: list[tuple[str, int, MetadataFilter | None]] = []

    @property
    def name(self) -> str:
        return self._name

    def retrieve(self, query: str, k: int, where: MetadataFilter | None = None) -> list[SearchHit]:
        self.calls.append((query, k, where))
        allowed = [chunk for chunk in self._ranking if matches(chunk, where)]
        return [SearchHit(chunk, 1.0 / rank) for rank, chunk in enumerate(allowed[:k], start=1)]


class TestHybridRetriever:
    x, y, z = chunks_of("x", "y", "z")

    def test_fused_score_is_the_sum_of_reciprocal_ranks(self) -> None:
        hybrid = HybridRetriever(
            [Ranked("a", [self.x, self.y, self.z]), Ranked("b", [self.z, self.x])]
        )
        hits = hybrid.retrieve("q", 10)
        assert [(hit.chunk, hit.score) for hit in hits] == [
            (self.x, pytest.approx(1 / 61 + 1 / 62)),
            (self.z, pytest.approx(1 / 63 + 1 / 61)),
            (self.y, pytest.approx(1 / 62)),
        ]

    def test_rrf_k_changes_the_weights(self) -> None:
        hybrid = HybridRetriever([Ranked("a", [self.x, self.y]), Ranked("b", [self.y])], rrf_k=0)
        assert [hit.score for hit in hybrid.retrieve("q", 10)] == pytest.approx([1 + 1 / 2, 1])
        assert [hit.chunk for hit in hybrid.retrieve("q", 10)] == [self.y, self.x]

    def test_equal_fused_scores_are_ordered_by_text(self) -> None:
        first, second = self.x, self.y
        for a, b in ([first, second], [second, first]):
            hits = HybridRetriever([Ranked("a", [a, b]), Ranked("b", [b, a])]).retrieve("q", 2)
            assert [hit.chunk for hit in hits] == [first, second]
            assert hits[0].score == hits[1].score

    def test_each_retriever_fetches_the_candidate_depth_with_the_filter(self) -> None:
        a, b = Ranked("a", [self.x]), Ranked("b", [self.y])
        hybrid = HybridRetriever([a, b], candidate_depth=7)
        where = {"document_id": self.x.document_id}
        hybrid.retrieve("query", 3, where)
        hybrid.retrieve("query", 20)
        assert a.calls == b.calls == [("query", 7, where), ("query", 20, None)]

    def test_k_limits_the_fused_results(self) -> None:
        hybrid = HybridRetriever([Ranked("a", [self.x, self.y]), Ranked("b", [self.z])])
        assert len(hybrid.retrieve("q", 2)) == 2

    def test_fuses_more_than_two_retrievers(self) -> None:
        rankings = [[self.x, self.y], [self.y], [self.y, self.z]]
        hybrid = HybridRetriever([Ranked(str(i), r) for i, r in enumerate(rankings)])
        hits = hybrid.retrieve("q", 10)
        assert [hit.chunk for hit in hits] == [self.y, self.x, self.z]
        assert hits[0].score == pytest.approx(1 / 62 + 1 / 61 + 1 / 61)

    def test_dense_and_bm25_with_a_filter(self) -> None:
        manual = chunks_of("install the queue worker", source="a.md", kind="manual")
        notes = chunks_of("install notes for the worker", source="b.md", kind="notes")
        embedder = HashingEmbedder(dimensions=64)
        dense = DenseRetriever(
            embedder, InMemoryVectorStore(model_name=embedder.model_name, dimensions=64)
        )
        dense.index([*manual, *notes])
        hybrid = HybridRetriever([dense, bm25(*manual, *notes)])
        assert [h.chunk for h in hybrid.retrieve("install worker", 5, {"kind": "notes"})] == notes
        assert hybrid.name == "rrf:k=60,depth=50[dense:hashing-blake2b-64, bm25:k1=1.2,b=0.75]"

    def test_bad_arguments(self) -> None:
        one = Ranked("a", [self.x])
        with pytest.raises(ValueError, match="at least two retrievers"):
            HybridRetriever([one])
        with pytest.raises(ValueError, match="rrf_k"):
            HybridRetriever([one, one], rrf_k=-1)
        with pytest.raises(ValueError, match="candidate_depth"):
            HybridRetriever([one, one], candidate_depth=0)
        hybrid = HybridRetriever([one, one])
        with pytest.raises(ValueError, match="query must not be empty"):
            hybrid.retrieve(" ", 3)
        with pytest.raises(ValueError, match="k must be positive"):
            hybrid.retrieve("q", 0)

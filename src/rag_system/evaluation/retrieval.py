"""Run a retriever over an evaluation dataset and report per-query and mean metrics."""

from collections.abc import Sequence
from statistics import fmean

from pydantic import BaseModel, ConfigDict, Field

from rag_system.evaluation.dataset import EvalQuery
from rag_system.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from rag_system.retrieval.dense import Retriever

DEFAULT_K_VALUES = (1, 3, 5, 10)


class QueryEvaluation(BaseModel):
    model_config = ConfigDict(frozen=True)

    query_id: str
    retrieved: tuple[str, ...] = Field(description="Chunk ids, best first.")
    found: tuple[str, ...] = Field(description="Passages found in the retrieved chunks.")
    missed: tuple[str, ...] = Field(description="Passages not found in any retrieved chunk.")
    metrics: dict[str, float]


class RetrievalReport(BaseModel):
    """Metrics are named ``recall@k``, ``precision@k``, ``ndcg@k`` and ``mrr``."""

    model_config = ConfigDict(frozen=True)

    retriever: str
    k_values: tuple[int, ...]
    query_count: int
    mean: dict[str, float]
    queries: tuple[QueryEvaluation, ...]

    def summary(self) -> str:
        """One line per metric, in a stable order, for logs and the CLI."""
        names = [f"{m}@{k}" for m in ("recall", "precision", "ndcg") for k in self.k_values]
        lines = [f"{self.retriever}: {self.query_count} queries"]
        lines += [f"  {name:<14} {self.mean[name]:.3f}" for name in [*names, "mrr"]]
        return "\n".join(lines)


def evaluate_retrieval(
    retriever: Retriever,
    dataset: Sequence[EvalQuery],
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> RetrievalReport:
    """Retrieve ``max(k_values)`` chunks per query once and score every cut-off from that list.

    MRR is computed over the same ``max(k_values)`` results.
    """
    if not dataset:
        raise ValueError("dataset must not be empty")
    ks = tuple(sorted(set(k_values)))
    if not ks or ks[0] < 1:
        raise ValueError(f"k values must be positive, got {list(k_values)}")
    depth = ks[-1]

    evaluations: list[QueryEvaluation] = []
    for query in dataset:
        hits = retriever.retrieve(query.query, depth)
        judged = [query.targets_in(hit.chunk) for hit in hits]
        grades = query.grades
        metrics: dict[str, float] = {}
        for k in ks:
            metrics[f"recall@{k}"] = recall_at_k(judged, grades, k)
            metrics[f"precision@{k}"] = precision_at_k(judged, grades, k)
            metrics[f"ndcg@{k}"] = ndcg_at_k(judged, grades, k)
        metrics["mrr"] = reciprocal_rank(judged, grades)
        found = set().union(*judged) if judged else set()
        evaluations.append(
            QueryEvaluation(
                query_id=query.id,
                retrieved=tuple(hit.chunk.id for hit in hits),
                found=tuple(p for p in grades if p in found),
                missed=tuple(p for p in grades if p not in found),
                metrics=metrics,
            )
        )

    names = list(evaluations[0].metrics)
    mean = {name: fmean(e.metrics[name] for e in evaluations) for name in names}
    return RetrievalReport(
        retriever=retriever.name,
        k_values=ks,
        query_count=len(evaluations),
        mean=mean,
        queries=tuple(evaluations),
    )

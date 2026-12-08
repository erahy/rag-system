"""Retrieval evaluation: judged datasets, ranking metrics and a report runner."""

from rag_system.evaluation.dataset import (
    DatasetError,
    EvalQuery,
    EvidencePassage,
    load_dataset,
    normalize_for_match,
)
from rag_system.evaluation.experiment import (
    ExperimentError,
    ExperimentRecord,
    append_record,
    load_records,
    run_experiment,
)
from rag_system.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from rag_system.evaluation.retrieval import (
    DEFAULT_K_VALUES,
    QueryEvaluation,
    RetrievalReport,
    evaluate_retrieval,
)

__all__ = [
    "DEFAULT_K_VALUES",
    "DatasetError",
    "EvalQuery",
    "EvidencePassage",
    "ExperimentError",
    "ExperimentRecord",
    "QueryEvaluation",
    "RetrievalReport",
    "append_record",
    "evaluate_retrieval",
    "load_dataset",
    "load_records",
    "ndcg_at_k",
    "normalize_for_match",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_experiment",
]

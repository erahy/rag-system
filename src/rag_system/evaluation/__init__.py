"""Evaluation: judged datasets, retrieval metrics, experiment records and answer scoring."""

from rag_system.evaluation.answers import (
    AnswerEvaluation,
    AnswerGroup,
    AnswerReport,
    AnswerRun,
    AnswerRunError,
    AnswerRunInterrupted,
    AnswerRunStoppedError,
    JudgeUnavailableError,
    ResumeMismatchError,
    evaluate_answers,
    resume_problem,
    score_answer,
)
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
from rag_system.evaluation.judging import (
    AnswerJudgement,
    SentenceJudgement,
    judge_answer,
    split_sentences,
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
    "AnswerEvaluation",
    "AnswerGroup",
    "AnswerJudgement",
    "AnswerReport",
    "AnswerRun",
    "AnswerRunError",
    "AnswerRunInterrupted",
    "AnswerRunStoppedError",
    "DatasetError",
    "EvalQuery",
    "EvidencePassage",
    "ExperimentError",
    "ExperimentRecord",
    "JudgeUnavailableError",
    "QueryEvaluation",
    "ResumeMismatchError",
    "RetrievalReport",
    "SentenceJudgement",
    "append_record",
    "evaluate_answers",
    "evaluate_retrieval",
    "judge_answer",
    "load_dataset",
    "load_records",
    "ndcg_at_k",
    "normalize_for_match",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "resume_problem",
    "run_experiment",
    "score_answer",
    "split_sentences",
]

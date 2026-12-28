"""Common evaluation framework, comparative study, and error analysis."""

from src.evaluation.comparative import (
    MODEL_DISPLAY_NAMES,
    compute_pairwise_significance,
    discover_ablation_artifacts,
    discover_model_artifacts,
    evaluate_model_suite,
    run_comparative_evaluation,
)
from src.evaluation.error_analysis import analyze_model_errors, export_error_analysis
from src.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    PREDICTION_COLUMNS,
    bootstrap_metric_ci,
    build_predictions_df,
    compute_calibration_data,
    compute_classification_metrics,
    compute_classification_report,
    compute_roc_data,
    export_predictions,
    load_predictions_with_meta,
    mcnemar_test,
    paired_bootstrap_test,
    select_optimal_threshold,
)

__all__ = [
    "DEFAULT_THRESHOLD",
    "MODEL_DISPLAY_NAMES",
    "PREDICTION_COLUMNS",
    "analyze_model_errors",
    "bootstrap_metric_ci",
    "build_predictions_df",
    "compute_calibration_data",
    "compute_classification_metrics",
    "compute_classification_report",
    "compute_pairwise_significance",
    "compute_roc_data",
    "discover_ablation_artifacts",
    "discover_model_artifacts",
    "evaluate_model_suite",
    "export_error_analysis",
    "export_predictions",
    "load_predictions_with_meta",
    "mcnemar_test",
    "paired_bootstrap_test",
    "run_comparative_evaluation",
    "select_optimal_threshold",
]

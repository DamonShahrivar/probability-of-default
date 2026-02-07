"""
Evaluation reporting: metrics, HTML report, and YDF model analysis.

All reporting logic lives here; training only orchestrates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Test-set classification metrics including calibration."""

    roc_auc: float
    pr_auc: float
    f1: float
    brier_score: float
    ece: float
    confusion_matrix: np.ndarray


def _expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error: weighted mean of |mean_pred - mean_actual| per bin."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        mean_pred = y_prob[mask].mean()
        mean_actual = y_true[mask].mean()
        ece += mask.sum() / n * abs(mean_pred - mean_actual)
    return float(ece)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    positive_class: int = 1,
    n_bins: int = 10,
) -> EvaluationMetrics:
    """Compute ROC AUC, PR AUC, F1, Brier, ECE, and confusion matrix."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=positive_class)
    precision, recall, _ = precision_recall_curve(y_true, y_prob, pos_label=positive_class)
    return EvaluationMetrics(
        roc_auc=auc(fpr, tpr),
        pr_auc=average_precision_score(y_true, y_prob, pos_label=positive_class),
        f1=f1_score(y_true, y_pred, pos_label=positive_class, zero_division=0),
        brier_score=float(brier_score_loss(y_true, y_prob, pos_label=positive_class)),
        ece=_expected_calibration_error(y_true, y_prob, n_bins=n_bins),
        confusion_matrix=confusion_matrix(y_true, y_pred),
    )


def write_evaluation_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
    *,
    ydf_report_filename: str | None = None,
    positive_class: int = 1,
    n_bins: int = 10,
) -> None:
    """Write a single HTML file with metrics, confusion matrix, ROC/PR curves, and calibration."""
    metrics = compute_metrics(y_true, y_prob, positive_class=positive_class, n_bins=n_bins)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = _format_metrics_table(metrics)
    cm_html = _confusion_matrix_html(metrics.confusion_matrix)
    roc_html = _roc_curve_html(y_true, y_prob, metrics.roc_auc, positive_class)
    pr_html = _pr_curve_html(y_true, y_prob, metrics.pr_auc, positive_class)
    calibration_html = _reliability_diagram_html(y_true, y_prob, n_bins=n_bins)
    ydf_section = _format_ydf_section(ydf_report_filename)

    html = _assemble_html(
        summary=summary,
        cm_html=cm_html,
        roc_html=roc_html,
        pr_html=pr_html,
        calibration_html=calibration_html,
        ydf_section=ydf_section,
    )
    output_path.write_text(html, encoding="utf-8")


def _format_metrics_table(metrics: EvaluationMetrics) -> str:
    return f"""
    <h2>Test set metrics</h2>
    <table style="border-collapse: collapse; margin-bottom: 24px;">
    <tr><td style="padding: 6px 12px;"><b>AUC (ROC)</b></td><td style="padding: 6px 12px;">{metrics.roc_auc:.4f}</td></tr>
    <tr><td style="padding: 6px 12px;"><b>PR-AUC (Average Precision)</b></td><td style="padding: 6px 12px;">{metrics.pr_auc:.4f}</td></tr>
    <tr><td style="padding: 6px 12px;"><b>F1 score</b></td><td style="padding: 6px 12px;">{metrics.f1:.4f}</td></tr>
    <tr><td style="padding: 6px 12px;"><b>Brier score</b></td><td style="padding: 6px 12px;">{metrics.brier_score:.4f}</td></tr>
    <tr><td style="padding: 6px 12px;"><b>Expected Calibration Error (ECE)</b></td><td style="padding: 6px 12px;">{metrics.ece:.4f}</td></tr>
    </table>
    <p style="margin-top: -8px; color: #555; font-size: 0.9em;">Lower Brier and ECE indicate better probabilistic calibration. See the reliability diagram below.</p>
    """


def _confusion_matrix_html(cm: np.ndarray) -> str:
    cm_list = np.asarray(cm).tolist()
    fig = go.Figure(
        data=go.Heatmap(
            z=cm_list,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            text=cm_list,
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale="Blues",
            showscale=True,
        ),
        layout=go.Layout(
            title="Confusion Matrix (test set)",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            width=450,
            height=400,
            margin=dict(t=50, b=50, l=80, r=50),
        ),
    )
    # Include Plotly.js from CDN in the first fragment so all three plots render
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def _roc_curve_html(y_true: np.ndarray, y_prob: np.ndarray, roc_auc: float, positive_class: int) -> str:
    fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=positive_class)
    fig = go.Figure(
        data=[
            go.Scatter(x=fpr.tolist(), y=tpr.tolist(), mode="lines", name=f"ROC (AUC = {roc_auc:.4f})", line=dict(width=2)),
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray")),
        ],
        layout=go.Layout(
            title="ROC Curve (test set)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            width=450,
            height=400,
            margin=dict(t=50, b=50, l=60, r=50),
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        ),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _pr_curve_html(y_true: np.ndarray, y_prob: np.ndarray, pr_auc: float, positive_class: int) -> str:
    precision, recall, _ = precision_recall_curve(y_true, y_prob, pos_label=positive_class)
    fig = go.Figure(
        data=go.Scatter(x=recall.tolist(), y=precision.tolist(), mode="lines", name=f"PR (AP = {pr_auc:.4f})", line=dict(width=2)),
        layout=go.Layout(
            title="Precision–Recall Curve (test set)",
            xaxis_title="Recall",
            yaxis_title="Precision",
            width=450,
            height=400,
            margin=dict(t=50, b=50, l=60, r=50),
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        ),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _reliability_diagram_html(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> str:
    """Build a reliability diagram (calibration curve): mean predicted vs mean observed per bin."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    mean_predicted_list = []
    mean_observed_list = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        mean_predicted_list.append(float(y_prob[mask].mean()))
        mean_observed_list.append(float(y_true[mask].mean()))

    fig = go.Figure(
        data=[
            go.Bar(
                x=mean_predicted_list,
                y=mean_observed_list,
                name="Mean observed (in bin)",
                marker_color="steelblue",
                width=0.04,
            ),
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect calibration",
                line=dict(dash="dash", color="gray", width=2),
            ),
        ],
        layout=go.Layout(
            title="Reliability diagram (test set)",
            xaxis_title="Mean predicted probability (in bin)",
            yaxis_title="Mean observed frequency",
            width=500,
            height=400,
            margin=dict(t=50, b=50, l=60, r=50),
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
        ),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _format_ydf_section(ydf_report_filename: str | None) -> str:
    if not ydf_report_filename:
        return ""
    return f"""
  <h2>YDF model analysis</h2>
  <p>Variable importances, partial dependence plots, and SHAP-based analysis. <a href="{ydf_report_filename}" target="_blank">Open in new tab</a> if not visible below.</p>
  <iframe src="{ydf_report_filename}" style="width: 100%; min-height: 800px; border: 1px solid #ccc; border-radius: 4px;" title="YDF model analysis"></iframe>
"""


def _assemble_html(
    *,
    summary: str,
    cm_html: str,
    roc_html: str,
    pr_html: str,
    calibration_html: str,
    ydf_section: str,
) -> str:
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Probability of Default – Evaluation Report</title>
</head>
<body style="font-family: sans-serif; max-width: 1000px; margin: 24px auto; padding: 0 16px;">
  <h1>Probability of Default – Evaluation Report</h1>
  <p>This report contains test-set metrics, confusion matrix, ROC curve, precision–recall curve, and calibration (reliability diagram). For variable importance and partial dependence, see the YDF section at the bottom.</p>
  {summary}
  <h2>Confusion Matrix, ROC Curve, and PR Curve</h2>
  <div style="display: flex; flex-wrap: wrap; gap: 24px;">
    <div><h3>Confusion Matrix</h3>{cm_html}</div>
    <div><h3>ROC Curve</h3>{roc_html}</div>
    <div><h3>Precision–Recall Curve</h3>{pr_html}</div>
  </div>
  <h2>Calibration (reliability diagram)</h2>
  <p>Bars show mean observed default rate in each probability bin; the diagonal line is perfect calibration. Closeness to the diagonal indicates well-calibrated probability estimates.</p>
  <div>{calibration_html}</div>
  {ydf_section}
</body>
</html>
"""


def run_ydf_analysis(
    model: object,
    dataset: object,
    output_path: Path,
    *,
    sampling: float = 0.2,
    maximum_duration_seconds: float = 120,
) -> str | None:
    """
    Run YDF model.analyze() and write HTML to output_path.

    Returns the output filename (for embedding in the main report) on success,
    None on failure. Caller should log and continue.
    """
    try:
        analysis = model.analyze(
            dataset,
            sampling=sampling,
            maximum_duration=maximum_duration_seconds,
        )
        analysis.to_file(str(output_path))
        return output_path.name
    except Exception:
        return None

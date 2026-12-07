"""Deterministic metric extractor for ML_workflows.

Metrics are "outputs". The callee name is  definitive, the vocabulary is small 
and closed, so a catalog IS the classifier. Same principle as the rest of the 
pipeline (deterministic code owns FACTS), taken to its conclusion: here the facts
fully determine the answer, so there is no meaning step and no API call. Metrics 
are extracted in a pure AST pass.

Output feeds ExtremeXP `define metric NAME { (semanticType T;)? kind K; type ID; }`
(task_grammar.tx). semanticType is OPTIONAL and has exactly 5 values; kind + type
are REQUIRED. See the ExtremeXP grammar reference.

Each metric record:
  name          an ID for `define metric` (the bound variable, else a derived name)
  metric_fn     the detected callee (accuracy_score, f1_score, evaluate, ...)
  semantic_type one of the 5 ExtremeXP types, or None when outside the vocabulary
  kind          "single-value" | "series"
  type          the metric's data type (always "float" for these scalars)
  lineno        1-based source line
  source_line   the stripped source text

Usage: python metric_extractor.py <script.py> [--json]
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import List, Optional, Set

# callee name -> (ExtremeXP semanticType or None, kind). None = a real metric we
# detect but ExtremeXP has no semanticType for (regression, AUC, log-loss, ...);
# it is still emitted as a `define metric` with kind + type, just no semanticType.
METRIC_CATALOG = {
    # --- classification scalars that MAP to the 5-value enum ---
    "accuracy_score":           ("ML_Accuracy", "single-value"),
    "balanced_accuracy_score":  ("ML_Accuracy", "single-value"),
    "top_k_accuracy_score":     ("ML_Accuracy", "single-value"),
    "f1_score":                 ("ML_F1Score", "single-value"),
    "precision_score":          ("ML_Precision", "single-value"),
    "recall_score":             ("ML_Recall", "single-value"),
    # --- real metrics with NO ExtremeXP semanticType (emit without one) ---
    "roc_auc_score":            (None, "single-value"),
    "average_precision_score":  (None, "single-value"),
    "log_loss":                 (None, "single-value"),
    "cohen_kappa_score":        (None, "single-value"),
    "matthews_corrcoef":        (None, "single-value"),
    "mean_squared_error":       (None, "single-value"),
    "root_mean_squared_error":  (None, "single-value"),
    "mean_absolute_error":      (None, "single-value"),
    "mean_absolute_percentage_error": (None, "single-value"),
    "mean_squared_log_error":   (None, "single-value"),
    "median_absolute_error":    (None, "single-value"),
    "r2_score":                 (None, "single-value"),
    "explained_variance_score": (None, "single-value"),
}

# detected for transparency but NOT emitted: not a scalar, so it cannot satisfy
# the grammar's kind = single-value | series.
NON_SCALAR = {"confusion_matrix", "classification_report", "multilabel_confusion_matrix"}

# framework methods whose returned metric depends on context (resolved below).
METHOD_METRICS = {"evaluate", "score"}

# friendly `define metric` names when the call result isn't assigned to a variable.
NAME_HINT = {
    "accuracy_score": "accuracy", "balanced_accuracy_score": "balanced_accuracy",
    "top_k_accuracy_score": "top_k_accuracy", "f1_score": "f1",
    "precision_score": "precision", "recall_score": "recall",
    "roc_auc_score": "roc_auc", "average_precision_score": "average_precision",
    "log_loss": "log_loss", "cohen_kappa_score": "cohen_kappa",
    "matthews_corrcoef": "matthews_corrcoef", "mean_squared_error": "mse",
    "root_mean_squared_error": "rmse", "mean_absolute_error": "mae",
    "mean_absolute_percentage_error": "mape", "mean_squared_log_error": "msle",
    "median_absolute_error": "median_ae", "r2_score": "r2",
    "explained_variance_score": "explained_variance",
    "evaluate": "eval_metric", "score": "score",
}


def _callee_name(func: ast.AST) -> Optional[str]:
    """The final identifier of a call target: `accuracy_score` for both
    `accuracy_score(...)` and `sklearn.metrics.accuracy_score(...)`; `evaluate`
    for `model.evaluate(...)`."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _assigned_names(tree: ast.AST) -> dict:
    """Map id(value_node) -> target name for single-Name assignments, so a metric
    call used as `acc = accuracy_score(...)` can recover the name `acc`."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            out[id(node.value)] = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.value is not None:
            out[id(node.value)] = node.target.id
    return out


def _classify(fn: str, is_method: bool, ml_problem: Optional[str]):
    """Return (semantic_type, kind) for a detected metric callee, or None if `fn`
    is not a metric. Method metrics (.evaluate/.score) are resolved from context."""
    if fn in METRIC_CATALOG:
        return METRIC_CATALOG[fn]
    if is_method and fn in METHOD_METRICS:
        if fn == "score":
            # sklearn: R^2 for regressors, accuracy for classifiers
            if ml_problem and ml_problem.startswith("regression"):
                return (None, "single-value")
            return ("ML_Accuracy", "single-value")
        # keras .evaluate returns loss + compiled metrics; no single semanticType
        return (None, "single-value")
    return None


def extract_metrics(source: str, ml_problem: Optional[str] = None,
                    eval_lines: Optional[Set[int]] = None) -> List[dict]:
    """Enumerate the reported metrics in `source` by matching call callees against
    the catalog. Deterministic — no LLM. `ml_problem` disambiguates `.score`;
    `eval_lines` (optional) restricts the scan to model_evaluation block lines."""
    tree = ast.parse(source)
    lines = source.splitlines()
    assigned = _assigned_names(tree)

    def src(lineno: int) -> str:
        return lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""

    found, seen = [], set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = _callee_name(node.func)
        if fn is None or fn in NON_SCALAR:
            continue
        if eval_lines is not None and node.lineno not in eval_lines:
            continue
        is_method = isinstance(node.func, ast.Attribute)
        verdict = _classify(fn, is_method, ml_problem)
        if verdict is None:
            continue
        semantic_type, kind = verdict
        name = assigned.get(id(node), NAME_HINT.get(fn, fn))
        key = (name, semantic_type)          # one `define metric` per distinct metric
        if key in seen:
            continue
        seen.add(key)
        found.append({
            "name": name, "metric_fn": fn, "semantic_type": semantic_type,
            "kind": kind, "type": "float",
            "lineno": node.lineno, "source_line": src(node.lineno),
        })

    found.sort(key=lambda m: m["lineno"])

    print(f"{len(found)} metric(s) found.")

    return found


def extract_from_file(path, ml_problem=None) -> List[dict]:
    return extract_metrics(Path(path).read_text(encoding="utf-8"), ml_problem)


def _format_table(metrics: List[dict]) -> str:
    if not metrics:
        return "(no metrics found)"
    header = f"{'name':<18} {'metric_fn':<22} {'semanticType':<14} {'kind':<12} {'line':>4}"
    rows = [header, "-" * len(header)]
    for m in metrics:
        rows.append(f"{m['name']:<18} {m['metric_fn']:<22} "
                    f"{str(m['semantic_type'] or '-'):<14} {m['kind']:<12} {m['lineno']:>4}")
    rows.append("-" * len(header))
    rows.append(f"{len(metrics)} metric(s). Callee names are FACTS from the AST; "
                f"the catalog maps them to ExtremeXP semantic types (deterministic, no LLM).")
    return "\n".join(rows)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("Usage: python metric_extractor.py <script.py> [--json]")
        sys.exit(1)
    metrics = extract_from_file(args[0])
    if "--json" in args:
        print(json.dumps(metrics, indent=2, default=str))
    else:
        print(_format_table(metrics))
